"""Anti-forgetting fine-tuner for Fozen-2 (SFT JSONL & domain adaptation)."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from fozen.data import load_sft_pairs
from fozen.native import (
    MODE_FINETUNE_FULL,
    MODE_FINETUNE_HYBRID,
    MODE_FINETUNE_PLASTIC,
    FozenModel,
)
from fozen.tokenizer import BOS_ID, EOS_ID, FozenTokenizer
from fozen.trainer import cosine_lr, evaluate_shard, sample_lm_batch

FINETUNE_MODES = {
    "plastic": MODE_FINETUNE_PLASTIC,
    "hybrid": MODE_FINETUNE_HYBRID,
    "full": MODE_FINETUNE_FULL,
}


@dataclass
class FinetuneConfig:
    ckpt_path: str
    data_path: str
    out_path: str = "checkpoints/fozen2_finetuned.fzn"
    tokenizer_path: Optional[str] = None
    replay_dir: Optional[str] = None
    mode: str = "plastic"  # "plastic" | "hybrid" | "full"
    steps: int = 120
    batch_size: int = 8
    seq_len: int = 128
    lr: float = 3e-3
    min_lr: float = 3e-4
    warmup_steps: int = 15
    replay_ratio: float = 0.25
    seed: int = 77


def _load_text_as_pairs(path: Path, tok: FozenTokenizer, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    text = path.read_text(encoding="utf-8", errors="ignore")
    ids = [BOS_ID] + tok.encode(text) + [EOS_ID]
    if len(ids) < seq_len + 1:
        pad = seq_len + 1 - len(ids)
        ids = ids + [0] * pad
    xs, ys = [], []
    stride = max(16, seq_len // 2)
    for s in range(0, len(ids) - seq_len, stride):
        chunk = ids[s : s + seq_len + 1]
        xs.append(chunk[:-1])
        ys.append([int(v) if v != 0 else -100 for v in chunk[1:]])
    return np.asarray(xs, dtype=np.uint16), np.asarray(ys, dtype=np.int32)


def finetune_model(fcfg: FinetuneConfig, verbose: bool = True) -> dict[str, object]:
    if fcfg.mode not in FINETUNE_MODES:
        raise ValueError(f"Unknown mode '{fcfg.mode}'. Choose from {list(FINETUNE_MODES)}")

    ckpt = Path(fcfg.ckpt_path)
    model = FozenModel.load(ckpt)

    tok_candidates = [
        Path(fcfg.tokenizer_path) if fcfg.tokenizer_path else None,
        ckpt.parent / "tokenizer.json",
        Path(fcfg.replay_dir) / "tokenizer.json" if fcfg.replay_dir else None,
    ]
    tok: Optional[FozenTokenizer] = None
    for cand in tok_candidates:
        if cand is not None and cand.exists():
            tok = FozenTokenizer.load(cand)
            break
    if tok is None:
        tok = FozenTokenizer.create_byte_fallback(model.config.vocab_size)

    src = Path(fcfg.data_path)
    if src.suffix == ".jsonl":
        sft_x, sft_y = load_sft_pairs(src, tok, seq_len=fcfg.seq_len)
    else:
        sft_x, sft_y = _load_text_as_pairs(src, tok, seq_len=fcfg.seq_len)

    replay_val: Optional[np.ndarray] = None
    replay_train: Optional[np.ndarray] = None
    if fcfg.replay_dir:
        rdir = Path(fcfg.replay_dir)
        if (rdir / "train.bin").exists():
            replay_train = np.memmap(rdir / "train.bin", dtype=np.uint16, mode="r")
        if (rdir / "val.bin").exists():
            replay_val = np.memmap(rdir / "val.bin", dtype=np.uint16, mode="r")

    rng = np.random.default_rng(fcfg.seed)
    n_examples = int(sft_x.shape[0])
    # Deterministic 10% holdout if >= 10 examples
    perm = rng.permutation(n_examples)
    if n_examples >= 10:
        n_val = max(1, n_examples // 10)
        val_idx, tr_idx = perm[:n_val], perm[n_val:]
    else:
        val_idx, tr_idx = perm, perm

    sft_val_before = model.eval_batch(sft_x[val_idx], sft_y[val_idx], update_plastic=False)
    anchor_before = (
        evaluate_shard(model, replay_val, min(8, fcfg.batch_size), fcfg.seq_len, 4)
        if replay_val is not None
        else None
    )

    if verbose:
        msg = f"[Fozen-2 Finetune] mode={fcfg.mode} examples={n_examples} sft_val_loss_before={sft_val_before['lm_loss']:.4f}"
        if anchor_before:
            msg += f" anchor_val_before={anchor_before['val_lm_loss']:.4f}"
        print(msg)

    t0 = time.perf_counter()
    mode_code = FINETUNE_MODES[fcfg.mode]
    bs = min(fcfg.batch_size, max(1, len(tr_idx)))

    eff_min_lr = min(fcfg.min_lr, fcfg.lr * 0.15)
    for step in range(1, fcfg.steps + 1):
        lr = cosine_lr(step - 1, fcfg.steps, fcfg.lr, eff_min_lr, fcfg.warmup_steps)
        pick = rng.choice(tr_idx, size=bs, replace=(len(tr_idx) < bs))
        bx = sft_x[pick]
        by = sft_y[pick]
        st = model.train_batch(
            bx,
            by,
            lr=lr,
            mode=mode_code,
            weight_decay=0.01,
            grad_clip=1.0,
            reset_state_per_seq=True,
            update_plastic_live=False,
            record_episodes=True,
        )

        # Interleave anchor replay step (preserves frozen W_slow in plastic mode)
        if replay_train is not None and fcfg.replay_ratio > 0 and rng.random() < fcfg.replay_ratio:
            rx, ry = sample_lm_batch(replay_train, min(8, fcfg.batch_size), fcfg.seq_len, rng)
            replay_mode = MODE_FINETUNE_PLASTIC if fcfg.mode == "plastic" else MODE_FINETUNE_HYBRID
            model.train_batch(
                rx,
                ry,
                lr=lr * 0.3,
                mode=replay_mode,
                weight_decay=0.01,
                grad_clip=1.0,
                reset_state_per_seq=True,
                update_plastic_live=False,
                record_episodes=False,
            )

        if verbose and (step == 1 or step % max(1, fcfg.steps // 6) == 0 or step == fcfg.steps):
            print(
                f"[ft {step:4d}/{fcfg.steps}] loss={st['lm_loss']:.4f} "
                f"acc={st['token_acc']*100:.1f}% lr={lr:.5f}",
                flush=True,
            )

    sft_val_after = model.eval_batch(sft_x[val_idx], sft_y[val_idx], update_plastic=False)
    anchor_after = (
        evaluate_shard(model, replay_val, min(8, fcfg.batch_size), fcfg.seq_len, 4)
        if replay_val is not None
        else None
    )

    out_path = Path(fcfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    model.save(out_path)
    tok.save(out_path.parent / "tokenizer.json")

    elapsed = time.perf_counter() - t0
    stats = model.layer_stats()
    report = {
        "out_path": str(out_path),
        "mode": fcfg.mode,
        "steps": fcfg.steps,
        "elapsed_s": round(elapsed, 2),
        "sft_loss_before": sft_val_before["lm_loss"],
        "sft_loss_after": sft_val_after["lm_loss"],
        "sft_acc_after": sft_val_after["token_acc"],
        "anchor_loss_before": anchor_before["val_lm_loss"] if anchor_before else None,
        "anchor_loss_after": anchor_after["val_lm_loss"] if anchor_after else None,
        "layer_stats": stats,
    }
    out_path.with_suffix(".finetune.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    return report
