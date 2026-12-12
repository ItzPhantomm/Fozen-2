"""High-speed phone-native pretraining loop for Fozen-2."""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np

from fozen.config import FozenConfig, get_preset
from fozen.native import MODE_PRETRAIN, FozenModel


@dataclass
class TrainConfig:
    data_dir: str = "data/shards"
    out_path: str = "checkpoints/fozen2_wiki.fzn"
    preset: str = "fozen2-1m1m"
    resume_ckpt: Optional[str] = None
    steps: int = 500
    batch_size: int = 16
    seq_len: int = 128
    lr: float = 2e-3
    min_lr: float = 2e-4
    warmup_steps: int = 40
    weight_decay: float = 0.01
    grad_clip: float = 1.0
    eval_every: int = 50
    eval_batches: int = 6
    save_every: int = 200
    seed: int = 42
    update_plastic_live: bool = False
    record_episodes: bool = True


def cosine_lr(step: int, total_steps: int, max_lr: float, min_lr: float, warmup: int) -> float:
    if step < warmup:
        return max_lr * float(step + 1) / float(max(1, warmup))
    progress = float(step - warmup) / float(max(1, total_steps - warmup))
    progress = min(1.0, max(0.0, progress))
    return min_lr + 0.5 * (max_lr - min_lr) * (1.0 + math.cos(math.pi * progress))


def sample_lm_batch(
    tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    rng: np.random.Generator,
) -> tuple[np.ndarray, np.ndarray]:
    max_start = int(tokens.size) - seq_len - 1
    if max_start <= 0:
        raise ValueError(f"Shard too small ({tokens.size} tokens) for seq_len={seq_len}")
    starts = rng.integers(0, max_start, size=batch_size, endpoint=True)
    x = np.empty((batch_size, seq_len), dtype=np.uint16)
    y = np.empty((batch_size, seq_len), dtype=np.int32)
    for b, s in enumerate(starts):
        chunk = tokens[s : s + seq_len + 1]
        x[b] = chunk[:-1]
        y[b] = chunk[1:].astype(np.int32)
    return x, y


def evaluate_shard(
    model: FozenModel,
    val_tokens: np.ndarray,
    batch_size: int,
    seq_len: int,
    n_batches: int,
    seed: int = 999,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    losses = []
    accs = []
    surps = []
    for _ in range(n_batches):
        x, y = sample_lm_batch(val_tokens, batch_size, seq_len, rng)
        st = model.eval_batch(x, y, update_plastic=False)
        losses.append(st["lm_loss"])
        accs.append(st["token_acc"])
        surps.append(st["avg_surprise"])
    mean_loss = float(np.mean(losses))
    return {
        "val_lm_loss": mean_loss,
        "val_ppl": float(math.exp(min(20.0, mean_loss))),
        "val_acc": float(np.mean(accs)),
        "val_surprise": float(np.mean(surps)),
    }


def train_model(tcfg: TrainConfig, verbose: bool = True) -> dict[str, object]:
    data_dir = Path(tcfg.data_dir)
    train_bin = np.memmap(data_dir / "train.bin", dtype=np.uint16, mode="r")
    val_bin = np.memmap(data_dir / "val.bin", dtype=np.uint16, mode="r")

    meta_path = data_dir / "dataset_meta.json"
    vocab_size = 512
    if meta_path.exists():
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        vocab_size = int(meta.get("vocab_size", 512))

    if tcfg.resume_ckpt:
        model = FozenModel.load(tcfg.resume_ckpt)
    else:
        mcfg: FozenConfig = get_preset(tcfg.preset)
        mcfg.vocab_size = vocab_size
        model = FozenModel(mcfg, seed=tcfg.seed)

    rng = np.random.default_rng(tcfg.seed)
    history: list[dict[str, float]] = []
    t_start = time.perf_counter()
    total_tokens = 0
    best_val_loss = float("inf")
    out_path = Path(tcfg.out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    # Initial validation check
    init_val = evaluate_shard(model, val_bin, min(tcfg.batch_size, 8), tcfg.seq_len, tcfg.eval_batches)
    if verbose:
        counts = model.param_counts()
        print(
            f"[Fozen-2 Train] slow={counts['slow_params']:,} plastic={counts['plastic_params']:,} "
            f"| train_toks={train_bin.size:,} val_toks={val_bin.size:,}"
        )
        print(
            f"[step    0] val_loss={init_val['val_lm_loss']:.4f} "
            f"val_ppl={init_val['val_ppl']:.2f} val_acc={init_val['val_acc']*100:.2f}%"
        )

    for step in range(1, tcfg.steps + 1):
        lr = cosine_lr(step - 1, tcfg.steps, tcfg.lr, tcfg.min_lr, tcfg.warmup_steps)
        x, y = sample_lm_batch(train_bin, tcfg.batch_size, tcfg.seq_len, rng)
        st = model.train_batch(
            x,
            y,
            lr=lr,
            mode=MODE_PRETRAIN,
            weight_decay=tcfg.weight_decay,
            grad_clip=tcfg.grad_clip,
            reset_state_per_seq=True,
            update_plastic_live=tcfg.update_plastic_live,
            record_episodes=tcfg.record_episodes,
        )
        total_tokens += int(st["valid_tokens"])

        if step == 1 or step % max(1, tcfg.eval_every // 2) == 0 or step == tcfg.steps:
            tok_s = float(st["valid_tokens"]) / max(1e-3, st["elapsed_ms"] / 1000.0)
            rec = {
                "step": step,
                "lr": lr,
                "lm_loss": st["lm_loss"],
                "mtp_loss": st["mtp_loss"],
                "pc_loss": st["pc_loss"],
                "token_acc": st["token_acc"],
                "surprise": st["avg_surprise"],
                "tok_s": tok_s,
            }
            if step % tcfg.eval_every == 0 or step == tcfg.steps:
                val = evaluate_shard(model, val_bin, min(tcfg.batch_size, 8), tcfg.seq_len, tcfg.eval_batches)
                rec.update(val)
                if val["val_lm_loss"] < best_val_loss:
                    best_val_loss = val["val_lm_loss"]
                    model.save(out_path.with_suffix(".best.fzn"))
                if verbose:
                    print(
                        f"[step {step:4d}/{tcfg.steps}] loss={st['lm_loss']:.4f} "
                        f"val_loss={val['val_lm_loss']:.4f} ppl={val['val_ppl']:.2f} "
                        f"acc={val['val_acc']*100:.1f}% surp={st['avg_surprise']:.3f} "
                        f"{tok_s:,.0f} tok/s"
                    )
            elif verbose:
                print(
                    f"[step {step:4d}/{tcfg.steps}] loss={st['lm_loss']:.4f} "
                    f"acc={st['token_acc']*100:.1f}% lr={lr:.5f} {tok_s:,.0f} tok/s"
                )
            history.append(rec)

        if tcfg.save_every > 0 and step % tcfg.save_every == 0:
            model.save(out_path)

    model.save(out_path)
    # Copy tokenizer next to checkpoint for zero-hassle loading in chat/finetune
    tok_src = data_dir / "tokenizer.json"
    if tok_src.exists():
        (out_path.parent / "tokenizer.json").write_text(tok_src.read_text(encoding="utf-8"), encoding="utf-8")

    elapsed = time.perf_counter() - t_start
    summary = {
        "checkpoint": str(out_path),
        "steps": tcfg.steps,
        "total_tokens": total_tokens,
        "elapsed_s": round(elapsed, 2),
        "avg_tok_s": round(total_tokens / max(1e-6, elapsed), 1),
        "init_val": init_val,
        "final_val": history[-1] if history else init_val,
        "best_val_loss": best_val_loss,
        "episodes_buffered": model.episodic_count(),
        "history": history,
    }
    (out_path.with_suffix(".train.json")).write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
