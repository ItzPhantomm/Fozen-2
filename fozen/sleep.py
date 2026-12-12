"""Slow biological sleep consolidation: transfers fast plastic memories into W_slow & strengthens Omega."""

from __future__ import annotations

from pathlib import Path
from typing import Optional

import numpy as np

from fozen.native import FozenModel
from fozen.trainer import sample_lm_batch


def run_sleep(
    ckpt_path: str | Path,
    out_path: Optional[str | Path] = None,
    anchor_dir: Optional[str | Path] = None,
    alpha_transfer: float = 0.08,
    omega_gain: float = 0.5,
    plastic_decay: float = 0.90,
    replay_lr: float = 1e-4,
    anchor_batch: int = 8,
    anchor_seq_len: int = 128,
) -> dict[str, float | int | str]:
    ckpt = Path(ckpt_path)
    dst = Path(out_path) if out_path else ckpt
    model = FozenModel.load(ckpt)

    anchor_x = None
    anchor_y = None
    if anchor_dir:
        train_bin_path = Path(anchor_dir) / "train.bin"
        if train_bin_path.exists():
            arr = np.memmap(train_bin_path, dtype=np.uint16, mode="r")
            if arr.size > anchor_seq_len + 2:
                rng = np.random.default_rng(101)
                anchor_x, anchor_y = sample_lm_batch(arr, anchor_batch, anchor_seq_len, rng)

    stats = model.sleep_consolidate(
        alpha_transfer=alpha_transfer,
        omega_gain=omega_gain,
        plastic_decay=plastic_decay,
        anchor_inputs=anchor_x,
        anchor_targets=anchor_y,
        replay_lr=replay_lr,
    )
    model.save(dst)
    return {**stats, "out_path": str(dst), "episodes": model.episodic_count()}
