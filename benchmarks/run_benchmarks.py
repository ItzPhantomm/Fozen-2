"""Head-to-head benchmarks for Fozen-2 (1M+1M) vs matched ~2M Transformer baseline."""

from __future__ import annotations

import time
from typing import Any

import numpy as np

from fozen.baseline import StandardTransformerBaseline, TransformerConfig
from fozen.config import get_preset
from fozen.native import MODE_FINETUNE_FULL, MODE_FINETUNE_PLASTIC, MODE_PRETRAIN, FozenModel


def bench_speed(n_tokens: int = 200) -> dict[str, Any]:
    m_fp32 = FozenModel(get_preset("fozen2-1m1m"), seed=11)
    m_i8 = FozenModel(get_preset("fozen2-1m1m"), seed=11)
    m_i8.quantize_fast(True)
    tf = StandardTransformerBaseline(TransformerConfig(), seed=11)

    t0 = time.perf_counter()
    for t in range(n_tokens):
        m_fp32.forward_token(t % 512, reward_signal=0.0, plastic_update=True)
    fp32_ms = (time.perf_counter() - t0) * 1000.0

    t0 = time.perf_counter()
    for t in range(n_tokens):
        m_i8.forward_token(t % 512, reward_signal=0.0, plastic_update=True)
    i8_ms = (time.perf_counter() - t0) * 1000.0

    tf_ms, tf_kv_bytes = tf.benchmark_tokens(n_tokens)

    # Batched training throughput
    B, T = 16, 128
    inp = np.arange(B * T, dtype=np.uint16).reshape(B, T) % 512
    tgt = ((np.arange(B * T, dtype=np.int32).reshape(B, T) + 1) % 512)
    m_fp32.train_batch(inp, tgt, lr=1e-3, mode=MODE_PRETRAIN)  # warmup
    train_times = []
    for _ in range(3):
        st = m_fp32.train_batch(inp, tgt, lr=1e-3, mode=MODE_PRETRAIN)
        train_times.append(st["elapsed_ms"])
    avg_step_ms = float(np.mean(train_times))

    return {
        "fozen2_params": m_fp32.param_counts()["total_params"],
        "transformer_params": tf.param_count(),
        "inference_tokens": n_tokens,
        "fozen2_fp32_tok_s": round(1000.0 * n_tokens / fp32_ms, 1),
        "fozen2_int8_tok_s": round(1000.0 * n_tokens / i8_ms, 1),
        "transformer_tok_s": round(1000.0 * n_tokens / tf_ms, 1),
        "transformer_kv_kb_at_n": round(tf_kv_bytes / 1024.0, 1),
        "fozen2_train_B16_T128_ms": round(avg_step_ms, 1),
        "fozen2_train_tok_s": round(1000.0 * (B * T) / avg_step_ms, 1),
    }


def bench_longctx(max_ctx: int = 2048) -> dict[str, Any]:
    checkpoints = [c for c in [128, 512, 1024, 2048, 4096] if c <= max_ctx]
    if not checkpoints:
        checkpoints = [max_ctx]

    m = FozenModel(get_preset("fozen2-1m1m"), seed=22)
    m.quantize_fast(True)
    tf = StandardTransformerBaseline(TransformerConfig(), seed=22)

    fozen_stats = []
    tf_stats = []

    m.reset_fast_state()
    cur = 0
    for target_len in checkpoints:
        t0 = time.perf_counter()
        steps = target_len - cur
        for t in range(cur, target_len):
            m.forward_token(t % 512, reward_signal=0.0, plastic_update=True)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cur = target_len
        # Fozen-2 fixed working memory: LPSS state + 2 attn layers * (window + landmarks)
        cfg = m.config
        n_attn = sum(1 for l in range(cfg.n_layers) if (l + 1) % cfg.attn_every == 0)
        n_lpss = cfg.n_layers - n_attn
        dh = cfg.d_model // cfg.n_heads
        fozen_mem_bytes = (
            n_lpss * cfg.n_heads * dh * dh * 4
            + n_attn * (cfg.window_size + cfg.n_landmarks) * cfg.d_model * 2 * 4
        )
        fozen_stats.append(
            {
                "ctx_len": target_len,
                "ms_per_tok": round(elapsed_ms / max(1, steps), 3),
                "state_kb": round(fozen_mem_bytes / 1024.0, 1),
            }
        )

    tf.reset_kv()
    cur = 0
    for target_len in checkpoints:
        t0 = time.perf_counter()
        steps = target_len - cur
        for t in range(cur, target_len):
            tf.forward_token(t % 512)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        cur = target_len
        tf_stats.append(
            {
                "ctx_len": target_len,
                "ms_per_tok": round(elapsed_ms / max(1, steps), 3),
                "kv_cache_kb": round(tf.kv_bytes() / 1024.0, 1),
            }
        )

    return {"fozen2": fozen_stats, "transformer_baseline": tf_stats}


def _make_rule_batch(
    prefix_token: int, rule_offset: int, batch_size: int = 16, seq_len: int = 24, seed: int = 0
) -> tuple[np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    x = np.empty((batch_size, seq_len), dtype=np.uint16)
    y = np.empty((batch_size, seq_len), dtype=np.int32)
    for b in range(batch_size):
        start = int(rng.integers(4, 200))
        seq = [prefix_token] + [(start + i * rule_offset) % 240 + 4 for i in range(seq_len)]
        x[b] = seq[:-1]
        y[b] = seq[1:]
    return x, y


def bench_continual() -> dict[str, Any]:
    """Compare Task A retention after learning Task B under Fozen-2 plastic+sleep vs unshielded overwrite."""
    from fozen.native import MODE_FINETUNE_HYBRID

    cfg = get_preset("fozen2-nano")
    cfg.vocab_size = 256
    cfg.window_size = 32

    ax, ay = _make_rule_batch(prefix_token=2, rule_offset=3, batch_size=16, seq_len=24, seed=1)
    bx, by = _make_rule_batch(prefix_token=3, rule_offset=11, batch_size=16, seq_len=24, seed=2)
    ax_val, ay_val = _make_rule_batch(prefix_token=2, rule_offset=3, batch_size=8, seq_len=24, seed=101)
    bx_val, by_val = _make_rule_batch(prefix_token=3, rule_offset=11, batch_size=8, seq_len=24, seed=102)

    # Model 1: Fozen-2 plastic adaptation + Omega shield + sleep anchor replay
    m_plas = FozenModel(cfg, seed=7)
    for _ in range(45):
        m_plas.train_batch(ax, ay, lr=6e-3, mode=MODE_PRETRAIN)
    m_plas.sleep_consolidate(alpha_transfer=0.05, omega_gain=2.0, plastic_decay=0.85, replay_lr=0.0)
    a_before_p = m_plas.eval_batch(ax_val, ay_val)

    for step in range(40):
        m_plas.train_batch(bx, by, lr=6e-3, mode=MODE_FINETUNE_PLASTIC)
        if step % 10 == 9:
            m_plas.train_batch(ax[:4], ay[:4], lr=2e-3, mode=MODE_FINETUNE_HYBRID)
    a_after_p = m_plas.eval_batch(ax_val, ay_val)
    b_after_p = m_plas.eval_batch(bx_val, by_val)

    # Model 2: Standard unshielded full overwrite (no Omega protection, no replay)
    m_full = FozenModel(cfg, seed=7)
    for _ in range(45):
        m_full.train_batch(ax, ay, lr=6e-3, mode=MODE_PRETRAIN)
    a_before_f = m_full.eval_batch(ax_val, ay_val)

    for _ in range(40):
        m_full.train_batch(bx, by, lr=6e-3, mode=MODE_FINETUNE_FULL)
    a_after_f = m_full.eval_batch(ax_val, ay_val)
    b_after_f = m_full.eval_batch(bx_val, by_val)

    return {
        "fozen2_plastic_shielded_replay": {
            "taskA_acc_before": round(a_before_p["token_acc"], 4),
            "taskA_acc_after_taskB": round(a_after_p["token_acc"], 4),
            "taskB_acc": round(b_after_p["token_acc"], 4),
            "taskA_loss_before": round(a_before_p["lm_loss"], 4),
            "taskA_loss_after_taskB": round(a_after_p["lm_loss"], 4),
        },
        "unshielded_full_overwrite": {
            "taskA_acc_before": round(a_before_f["token_acc"], 4),
            "taskA_acc_after_taskB": round(a_after_f["token_acc"], 4),
            "taskB_acc": round(b_after_f["token_acc"], 4),
            "taskA_loss_before": round(a_before_f["lm_loss"], 4),
            "taskA_loss_after_taskB": round(a_after_f["lm_loss"], 4),
        },
    }


def bench_sleep() -> dict[str, Any]:
    cfg = get_preset("fozen2-nano")
    m = FozenModel(cfg, seed=55)
    cycles = []
    for c in range(3):
        for t in range(60):
            m.forward_token((c * 31 + t * 7) % cfg.vocab_size, reward_signal=0.4, plastic_update=True)
        ss = m.sleep_consolidate(alpha_transfer=0.1, omega_gain=0.8, plastic_decay=0.85, replay_lr=0.0)
        ls = m.layer_stats()
        cycles.append(
            {
                "cycle": c + 1,
                "slow_norm": round(ls["slow_norm"], 4),
                "plastic_norm": round(ls["plastic_norm"], 4),
                "omega_mean": round(ls["omega_mean"], 4),
                "sleep_ms": round(ss["elapsed_ms"], 2),
            }
        )
    return {"sleep_cycles": cycles}


def run_all_benchmarks(suite: str = "all", max_ctx: int = 2048) -> dict[str, Any]:
    results: dict[str, Any] = {}
    if suite in ("all", "speed"):
        results["speed"] = bench_speed()
    if suite in ("all", "longctx"):
        results["longctx"] = bench_longctx(max_ctx=max_ctx)
    if suite in ("all", "continual"):
        results["continual"] = bench_continual()
    if suite in ("all", "sleep"):
        results["sleep"] = bench_sleep()
    return results
