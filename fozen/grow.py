"""Plateau-triggered progressive Net2Wider + Net2Deeper growth trainer for Fozen-2."""

from __future__ import annotations

import json
import math
import shutil
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from fozen.config import FozenConfig, get_preset
from fozen.native import MODE_FINETUNE_FULL, MODE_PRETRAIN, FozenModel
from fozen.trainer import cosine_lr, evaluate_shard, sample_lm_batch

TIER_ORDER = ["fozen2-t1", "fozen2-t2", "fozen2-t3", "fozen2-t4"]


def estimate_tier_resources_mb(cfg: FozenConfig, batch_size: int = 8, seq_len: int = 128) -> dict[str, float]:
    """Estimate training RAM and FP16 checkpoint disk footprint for safety checks."""
    probe = FozenModel(cfg, seed=1)
    counts = probe.param_counts()
    total_p = counts["total_params"]
    # Slow + plastic + grads + AdamW (m, v) in FP32 (~16 bytes/param) + LPSS S_hist activation cache
    n_attn = sum(1 for l in range(cfg.n_layers) if cfg.attn_every > 0 and ((l + 1) % cfg.attn_every == 0))
    n_lpss = cfg.n_layers - n_attn
    dh = cfg.d_model // cfg.n_heads
    lpss_cache_mb = (n_lpss * batch_size * (seq_len + 1) * cfg.n_heads * dh * dh * 4) / (1024 * 1024)
    train_ram_mb = (total_p * 16) / (1024 * 1024) + lpss_cache_mb + 32.0
    ckpt_fp16_mb = (total_p * 2.2) / (1024 * 1024)
    return {
        "total_params": float(total_p),
        "slow_params": float(counts["slow_params"]),
        "plastic_params": float(counts["plastic_params"]),
        "est_train_ram_mb": round(train_ram_mb, 1),
        "est_fp16_ckpt_mb": round(ckpt_fp16_mb, 1),
    }


def check_growth_headroom(
    cfg: FozenConfig,
    out_dir: Path,
    batch_size: int,
    seq_len: int,
    max_ram_mb: float = 3500.0,
    min_free_disk_mb: float = 400.0,
) -> tuple[bool, str, dict[str, float]]:
    est = estimate_tier_resources_mb(cfg, batch_size=batch_size, seq_len=seq_len)
    free_mb = shutil.disk_usage(out_dir).free / (1024 * 1024)
    if est["est_train_ram_mb"] > max_ram_mb:
        return False, f"Estimated RAM {est['est_train_ram_mb']} MB > {max_ram_mb} MB cap", est
    if free_mb - (est["est_fp16_ckpt_mb"] * 2.5) < min_free_disk_mb:
        return False, f"Disk headroom too tight ({free_mb:.1f} MB free, need ~{est['est_fp16_ckpt_mb']*2.5:.1f} MB)", est
    return True, "ok", est


@dataclass
class ProgressiveConfig:
    data_dir: str = "data/english_shards"
    out_dir: str = "checkpoints/progressive"
    start_tier: str = "fozen2-t1"
    max_tier: str = "fozen2-t3"
    max_total_steps: int = 360
    min_steps_per_tier: int = 60
    batch_size: int = 16
    seq_len: int = 128
    lr: float = 2.5e-3
    min_lr: float = 3e-4
    eval_every: int = 20
    eval_batches: int = 6
    patience: int = 3
    min_delta: float = 0.015
    max_ram_mb: float = 3500.0
    min_free_disk_mb: float = 400.0
    resume: str = ""
    seed: int = 42


def _tier_batch_size(base_bs: int, tier_name: str) -> int:
    if tier_name == "fozen2-t1":
        return base_bs
    if tier_name == "fozen2-t2":
        return max(4, base_bs // 2)
    return max(4, base_bs // 4)


def _detect_tier_idx(cfg: FozenConfig, default_idx: int) -> int:
    for idx, name in enumerate(TIER_ORDER):
        p = get_preset(name)
        if cfg.d_model == p.d_model and cfg.n_layers == p.n_layers:
            return idx
    return default_idx


def run_progressive_training(pcfg: ProgressiveConfig, verbose: bool = True) -> dict[str, object]:
    """Train Fozen-2 progressively, upgrading parameters via Net2Wider/Net2Deeper only on plateau."""
    data_dir = Path(pcfg.data_dir)
    out_dir = Path(pcfg.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    train_bin = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_bin = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    vocab_size = 2048
    meta_path = data_dir / "dataset_meta.json"
    if meta_path.exists():
        vocab_size = int(json.loads(meta_path.read_text(encoding="utf-8")).get("vocab_size", 2048))

    start_idx = TIER_ORDER.index(pcfg.start_tier)
    max_idx = TIER_ORDER.index(pcfg.max_tier)

    if pcfg.resume:
        model = FozenModel.load(pcfg.resume)
        tier_idx = min(_detect_tier_idx(model.config, start_idx), max_idx)
        cur_cfg = model.config
    else:
        tier_idx = start_idx
        cur_cfg = get_preset(TIER_ORDER[tier_idx])
        cur_cfg.vocab_size = vocab_size
        model = FozenModel(cur_cfg, seed=pcfg.seed)

    tok_src = data_dir / "tokenizer.json"
    if tok_src.exists():
        (out_dir / "tokenizer.json").write_text(tok_src.read_text(encoding="utf-8"), encoding="utf-8")

    rng = np.random.default_rng(pcfg.seed)
    t_start = time.perf_counter()
    total_tokens = 0
    tier_events: list[dict[str, object]] = []
    history: list[dict[str, object]] = []

    best_global_val = float("inf")
    best_tier_val = float("inf")
    stagnant_evals = 0
    steps_in_tier = 0
    tier_start_step = 0

    best_ckpt = out_dir / "fozen2_best.fzn"
    latest_ckpt = out_dir / "fozen2_latest.fzn"

    init_val = evaluate_shard(model, val_bin, 4, pcfg.seq_len, pcfg.eval_batches)
    best_tier_val = init_val["val_lm_loss"]
    best_global_val = init_val["val_lm_loss"]
    model.save(best_ckpt, compact_fp16=True)

    if verbose:
        cnt = model.param_counts()
        tag = "Progressive Resume" if pcfg.resume else "Progressive Start"
        print(
            f"[{tag}] tier={TIER_ORDER[tier_idx]} total={cnt['total_params']:,} "
            f"(slow={cnt['slow_params']:,}, plastic={cnt['plastic_params']:,}) "
            f"| init_val_loss={init_val['val_lm_loss']:.4f} ppl={init_val['val_ppl']:.2f}",
            flush=True,
        )

    for step in range(1, pcfg.max_total_steps + 1):
        tier_name = TIER_ORDER[tier_idx]
        bs = _tier_batch_size(pcfg.batch_size, tier_name)
        tier_budget = max(20, pcfg.max_total_steps - tier_start_step)
        warmup = 12 if (tier_start_step > 0 or pcfg.resume) else 20
        peak_lr = pcfg.lr * (0.78 ** tier_idx)
        min_lr = pcfg.min_lr * (0.85 ** tier_idx)
        lr = cosine_lr(steps_in_tier, tier_budget, peak_lr, min_lr, warmup=min(warmup, tier_budget // 4))

        x, y = sample_lm_batch(train_bin, bs, pcfg.seq_len, rng)
        st = model.train_batch(
            x,
            y,
            lr=lr,
            mode=MODE_FINETUNE_FULL if tier_idx > start_idx else MODE_PRETRAIN,
            weight_decay=0.01,
            grad_clip=1.0,
            reset_state_per_seq=True,
            update_plastic_live=False,
            record_episodes=True,
        )
        total_tokens += int(st["valid_tokens"])
        steps_in_tier += 1

        if step % pcfg.eval_every == 0 or step == pcfg.max_total_steps:
            val = evaluate_shard(model, val_bin, 4, pcfg.seq_len, pcfg.eval_batches)
            tok_s = float(st["valid_tokens"]) / max(1e-3, st["elapsed_ms"] / 1000.0)
            rec = {
                "step": step,
                "tier": tier_name,
                "params": model.param_counts()["total_params"],
                "train_loss": round(st["lm_loss"], 4),
                "val_loss": round(val["val_lm_loss"], 4),
                "val_ppl": round(val["val_ppl"], 2),
                "val_acc": round(val["val_acc"], 4),
                "tok_s": round(tok_s, 1),
            }
            history.append(rec)

            if val["val_lm_loss"] < best_global_val:
                best_global_val = val["val_lm_loss"]
                model.save(best_ckpt, compact_fp16=True)
            model.save(latest_ckpt, compact_fp16=True)

            if val["val_lm_loss"] < best_tier_val - pcfg.min_delta:
                best_tier_val = val["val_lm_loss"]
                stagnant_evals = 0
            elif steps_in_tier >= pcfg.min_steps_per_tier:
                stagnant_evals += 1

            if verbose:
                print(
                    f"[step {step:4d}/{pcfg.max_total_steps} | {tier_name}] "
                    f"loss={st['lm_loss']:.4f} val_loss={val['val_lm_loss']:.4f} "
                    f"ppl={val['val_ppl']:.2f} acc={val['val_acc']*100:.1f}% "
                    f"stag={stagnant_evals}/{pcfg.patience} {tok_s:,.0f} tok/s",
                    flush=True,
                )

            # Check plateau-triggered parameter growth
            should_grow = (
                stagnant_evals >= pcfg.patience
                and steps_in_tier >= pcfg.min_steps_per_tier
                and tier_idx < max_idx
                and step < pcfg.max_total_steps - 20
            )
            if should_grow:
                next_tier = TIER_ORDER[tier_idx + 1]
                next_cfg = get_preset(next_tier)
                next_cfg.vocab_size = vocab_size
                next_bs = _tier_batch_size(pcfg.batch_size, next_tier)
                ok, reason, est = check_growth_headroom(
                    next_cfg,
                    out_dir,
                    batch_size=next_bs,
                    seq_len=pcfg.seq_len,
                    max_ram_mb=pcfg.max_ram_mb,
                    min_free_disk_mb=pcfg.min_free_disk_mb,
                )
                if not ok:
                    if verbose:
                        print(f"[Growth Halted] Cannot upgrade to {next_tier}: {reason}")
                    tier_idx = max_idx  # cap here cleanly
                else:
                    pre_val = val["val_lm_loss"]
                    grown = model.grow_to(next_cfg, seed=pcfg.seed + step)
                    post_val = evaluate_shard(grown, val_bin, 4, pcfg.seq_len, pcfg.eval_batches)
                    model = grown
                    tier_idx += 1
                    steps_in_tier = 0
                    tier_start_step = step
                    stagnant_evals = 0
                    best_tier_val = post_val["val_lm_loss"]
                    cnt = model.param_counts()
                    ev = {
                        "at_step": step,
                        "from_tier": tier_name,
                        "to_tier": next_tier,
                        "new_total_params": cnt["total_params"],
                        "new_slow_params": cnt["slow_params"],
                        "new_plastic_params": cnt["plastic_params"],
                        "val_loss_before_grow": round(pre_val, 4),
                        "val_loss_after_grow": round(post_val["val_lm_loss"], 4),
                        "est_train_ram_mb": est["est_train_ram_mb"],
                        "est_fp16_ckpt_mb": est["est_fp16_ckpt_mb"],
                    }
                    tier_events.append(ev)
                    if verbose:
                        print(
                            f"[GROWTH {tier_name} -> {next_tier}] params={cnt['total_params']:,} "
                            f"val_loss {pre_val:.4f} -> {post_val['val_lm_loss']:.4f} "
                            f"(est RAM={est['est_train_ram_mb']}MB, disk={est['est_fp16_ckpt_mb']}MB)",
                            flush=True,
                        )

    elapsed = time.perf_counter() - t_start
    summary = {
        "best_ckpt": str(best_ckpt),
        "latest_ckpt": str(latest_ckpt),
        "final_tier": TIER_ORDER[tier_idx],
        "final_params": model.param_counts(),
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 2),
        "best_val_loss": round(best_global_val, 4),
        "growth_events": tier_events,
        "history": history,
    }
    (out_dir / "progressive_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
