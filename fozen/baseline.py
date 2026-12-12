"""Matched ~2M-parameter standard dense Transformer baseline for honest A/B benchmarks."""

from __future__ import annotations

import math
import time
from dataclasses import dataclass

import numpy as np


def _rms_norm(x: np.ndarray, scale: np.ndarray, eps: float = 1e-5) -> np.ndarray:
    inv = 1.0 / np.sqrt(np.mean(x * x, axis=-1, keepdims=True) + eps)
    return x * inv * scale


def _silu(x: np.ndarray) -> np.ndarray:
    x_clip = np.clip(x, -30.0, 30.0)
    return x / (1.0 + np.exp(-x_clip))


def _rope(x: np.ndarray, pos_start: int, n_heads: int, d_head: int) -> np.ndarray:
    # x: [T, d_model] -> reshape [T, n_heads, d_head]
    T = x.shape[0]
    out = x.reshape(T, n_heads, d_head).copy()
    freqs = 10000.0 ** (-np.arange(0, d_head, 2, dtype=np.float32) / float(d_head))
    positions = np.arange(pos_start, pos_start + T, dtype=np.float32)[:, None]
    angles = positions * freqs[None, :]
    c = np.cos(angles)[:, None, :]
    s = np.sin(angles)[:, None, :]
    x0 = out[..., 0::2]
    x1 = out[..., 1::2]
    out[..., 0::2] = x0 * c - x1 * s
    out[..., 1::2] = x0 * s + x1 * c
    return out.reshape(T, n_heads * d_head)


@dataclass
class TransformerConfig:
    vocab_size: int = 512
    d_model: int = 128
    n_layers: int = 10
    n_heads: int = 4
    d_ff: int = 512  # ~2.03M params total (matched to Fozen-2 1M+1M = 2.05M)


class TransformerLayer:
    def __init__(self, cfg: TransformerConfig, rng: np.random.Generator) -> None:
        d = cfg.d_model
        ff = cfg.d_ff
        s = 1.0 / math.sqrt(d)
        self.norm1 = np.ones(d, dtype=np.float32)
        self.norm2 = np.ones(d, dtype=np.float32)
        self.wq = (rng.standard_normal((d, d), dtype=np.float32) * s)
        self.wk = (rng.standard_normal((d, d), dtype=np.float32) * s)
        self.wv = (rng.standard_normal((d, d), dtype=np.float32) * s)
        self.wo = (rng.standard_normal((d, d), dtype=np.float32) * (s / math.sqrt(2 * cfg.n_layers)))
        self.w_up = (rng.standard_normal((ff, d), dtype=np.float32) * s)
        self.w_down = (rng.standard_normal((d, ff), dtype=np.float32) * (1.0 / math.sqrt(ff)))


class StandardTransformerBaseline:
    """Standard dense Transformer with O(N^2) causal attention and growing KV cache."""

    def __init__(self, cfg: TransformerConfig | None = None, seed: int = 42) -> None:
        self.cfg = cfg or TransformerConfig()
        rng = np.random.default_rng(seed)
        self.emb = rng.standard_normal((self.cfg.vocab_size, self.cfg.d_model), dtype=np.float32) * 0.02
        self.final_norm = np.ones(self.cfg.d_model, dtype=np.float32)
        self.layers = [TransformerLayer(self.cfg, rng) for _ in range(self.cfg.n_layers)]
        self.kv_k: list[list[np.ndarray]] = [[] for _ in range(self.cfg.n_layers)]
        self.kv_v: list[list[np.ndarray]] = [[] for _ in range(self.cfg.n_layers)]
        self.pos = 0

    def param_count(self) -> int:
        total = self.emb.size + self.final_norm.size
        for ly in self.layers:
            total += ly.norm1.size + ly.norm2.size
            total += ly.wq.size + ly.wk.size + ly.wv.size + ly.wo.size
            total += ly.w_up.size + ly.w_down.size
        return int(total)

    def reset_kv(self) -> None:
        self.kv_k = [[] for _ in range(self.cfg.n_layers)]
        self.kv_v = [[] for _ in range(self.cfg.n_layers)]
        self.pos = 0

    def kv_bytes(self) -> int:
        total = 0
        for lk, lv in zip(self.kv_k, self.kv_v):
            for arr in lk:
                total += arr.nbytes
            for arr in lv:
                total += arr.nbytes
        return total

    def forward_token(self, token_id: int) -> np.ndarray:
        d = self.cfg.d_model
        nh = self.cfg.n_heads
        dh = d // nh
        inv_sqrt_dh = 1.0 / math.sqrt(dh)

        h = self.emb[token_id % self.cfg.vocab_size].copy()
        for l_idx, ly in enumerate(self.layers):
            n1 = _rms_norm(h, ly.norm1)
            q = _rope((ly.wq @ n1)[None, :], self.pos, nh, dh)[0]
            k = _rope((ly.wk @ n1)[None, :], self.pos, nh, dh)[0]
            v = ly.wv @ n1

            self.kv_k[l_idx].append(k)
            self.kv_v[l_idx].append(v)

            k_mat = np.stack(self.kv_k[l_idx], axis=0).reshape(-1, nh, dh)  # [T_ctx, nh, dh]
            v_mat = np.stack(self.kv_v[l_idx], axis=0).reshape(-1, nh, dh)
            q_heads = q.reshape(nh, dh)

            # [nh, T_ctx]
            scores = np.einsum("hd,thd->ht", q_heads, k_mat) * inv_sqrt_dh
            scores -= np.max(scores, axis=-1, keepdims=True)
            probs = np.exp(scores)
            probs /= np.sum(probs, axis=-1, keepdims=True)
            ctx = np.einsum("ht,thd->hd", probs, v_mat).reshape(d)

            h = h + (ly.wo @ ctx)
            n2 = _rms_norm(h, ly.norm2)
            ff = ly.w_down @ _silu(ly.w_up @ n2)
            h = h + ff

        self.pos += 1
        fn = _rms_norm(h, self.final_norm)
        return self.emb @ fn

    def benchmark_tokens(self, n_tokens: int) -> tuple[float, int]:
        self.reset_kv()
        t0 = time.perf_counter()
        for t in range(n_tokens):
            _ = self.forward_token(t % self.cfg.vocab_size)
        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        return elapsed_ms, self.kv_bytes()
