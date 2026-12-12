"""Configuration presets and C ABI ctypes definitions for Fozen-2."""

from __future__ import annotations

import ctypes
from dataclasses import dataclass


class CFozenConfig(ctypes.Structure):
    _fields_ = [
        ("vocab_size", ctypes.c_int32),
        ("emb_rank", ctypes.c_int32),
        ("d_model", ctypes.c_int32),
        ("n_layers", ctypes.c_int32),
        ("n_heads", ctypes.c_int32),
        ("d_ff", ctypes.c_int32),
        ("n_columns", ctypes.c_int32),
        ("kwta_k", ctypes.c_int32),
        ("attn_every", ctypes.c_int32),
        ("window_size", ctypes.c_int32),
        ("n_landmarks", ctypes.c_int32),
        ("pc_rank", ctypes.c_int32),
        ("mtp_rank", ctypes.c_int32),
        ("omega_block", ctypes.c_int32),
        ("max_ponder", ctypes.c_int32),
        ("use_swiglu", ctypes.c_int32),
        ("use_qk_norm", ctypes.c_int32),
        ("use_value_res", ctypes.c_int32),
        ("plastic_alpha", ctypes.c_float),
        ("plastic_lr", ctypes.c_float),
        ("plastic_decay", ctypes.c_float),
        ("oja_decay", ctypes.c_float),
        ("omega_beta", ctypes.c_float),
        ("ponder_threshold", ctypes.c_float),
        ("landmark_threshold", ctypes.c_float),
        ("pc_loss_weight", ctypes.c_float),
        ("mtp_loss_weight", ctypes.c_float),
        ("value_res_scale", ctypes.c_float),
    ]


class CParamStats(ctypes.Structure):
    _fields_ = [
        ("slow_params", ctypes.c_int64),
        ("plastic_params", ctypes.c_int64),
        ("total_params", ctypes.c_int64),
        ("plastic_synapses", ctypes.c_int64),
        ("omega_params", ctypes.c_int64),
        ("working_state_params", ctypes.c_int64),
        ("landmark_params", ctypes.c_int64),
        ("homeostatic_params", ctypes.c_int64),
    ]


class CTelemetry(ctypes.Structure):
    _fields_ = [
        ("surprise", ctypes.c_float),
        ("ponder_steps", ctypes.c_float),
        ("active_sparsity", ctypes.c_float),
        ("plastic_delta_norm", ctypes.c_float),
        ("landmark_writes", ctypes.c_float),
        ("elapsed_ms", ctypes.c_float),
    ]


class CTrainOpts(ctypes.Structure):
    _fields_ = [
        ("mode", ctypes.c_int32),
        ("reset_state_per_seq", ctypes.c_int32),
        ("update_plastic_live", ctypes.c_int32),
        ("record_episodes", ctypes.c_int32),
        ("lr", ctypes.c_float),
        ("weight_decay", ctypes.c_float),
        ("grad_clip", ctypes.c_float),
        ("beta1", ctypes.c_float),
        ("beta2", ctypes.c_float),
        ("eps", ctypes.c_float),
    ]


class CTrainStats(ctypes.Structure):
    _fields_ = [
        ("lm_loss", ctypes.c_float),
        ("mtp_loss", ctypes.c_float),
        ("pc_loss", ctypes.c_float),
        ("total_loss", ctypes.c_float),
        ("token_acc", ctypes.c_float),
        ("avg_surprise", ctypes.c_float),
        ("grad_norm", ctypes.c_float),
        ("elapsed_ms", ctypes.c_double),
        ("valid_tokens", ctypes.c_int64),
    ]


class CSleepStats(ctypes.Structure):
    _fields_ = [
        ("replayed_episodes", ctypes.c_int32),
        ("avg_plastic_norm_before", ctypes.c_float),
        ("avg_plastic_norm_after", ctypes.c_float),
        ("avg_omega", ctypes.c_float),
        ("elapsed_ms", ctypes.c_double),
    ]


@dataclass
class FozenConfig:
    vocab_size: int = 2048
    emb_rank: int = 64
    d_model: int = 128
    n_layers: int = 8
    n_heads: int = 4
    d_ff: int = 128
    n_columns: int = 4
    kwta_k: int = 2
    attn_every: int = 4
    window_size: int = 128
    n_landmarks: int = 32
    pc_rank: int = 8
    mtp_rank: int = 64
    omega_block: int = 16
    max_ponder: int = 1
    use_swiglu: int = 1
    use_qk_norm: int = 1
    use_value_res: int = 1
    plastic_alpha: float = 0.35
    plastic_lr: float = 0.015
    plastic_decay: float = 0.96
    oja_decay: float = 0.001
    omega_beta: float = 4.0
    ponder_threshold: float = 0.45
    landmark_threshold: float = 0.35
    pc_loss_weight: float = 0.05
    mtp_loss_weight: float = 0.20
    value_res_scale: float = 0.25

    def to_c(self) -> CFozenConfig:
        return CFozenConfig(
            vocab_size=self.vocab_size,
            emb_rank=self.emb_rank,
            d_model=self.d_model,
            n_layers=self.n_layers,
            n_heads=self.n_heads,
            d_ff=self.d_ff,
            n_columns=self.n_columns,
            kwta_k=self.kwta_k,
            attn_every=self.attn_every,
            window_size=self.window_size,
            n_landmarks=self.n_landmarks,
            pc_rank=self.pc_rank,
            mtp_rank=self.mtp_rank,
            omega_block=self.omega_block,
            max_ponder=self.max_ponder,
            use_swiglu=self.use_swiglu,
            use_qk_norm=self.use_qk_norm,
            use_value_res=self.use_value_res,
            plastic_alpha=self.plastic_alpha,
            plastic_lr=self.plastic_lr,
            plastic_decay=self.plastic_decay,
            oja_decay=self.oja_decay,
            omega_beta=self.omega_beta,
            ponder_threshold=self.ponder_threshold,
            landmark_threshold=self.landmark_threshold,
            pc_loss_weight=self.pc_loss_weight,
            mtp_loss_weight=self.mtp_loss_weight,
            value_res_scale=self.value_res_scale,
        )

    @classmethod
    def from_c(cls, c: CFozenConfig) -> "FozenConfig":
        return cls(
            vocab_size=c.vocab_size,
            emb_rank=c.emb_rank,
            d_model=c.d_model,
            n_layers=c.n_layers,
            n_heads=c.n_heads,
            d_ff=c.d_ff,
            n_columns=c.n_columns,
            kwta_k=c.kwta_k,
            attn_every=c.attn_every,
            window_size=c.window_size,
            n_landmarks=c.n_landmarks,
            pc_rank=c.pc_rank,
            mtp_rank=c.mtp_rank,
            omega_block=c.omega_block,
            max_ponder=c.max_ponder,
            use_swiglu=c.use_swiglu,
            use_qk_norm=c.use_qk_norm,
            use_value_res=c.use_value_res,
            plastic_alpha=c.plastic_alpha,
            plastic_lr=c.plastic_lr,
            plastic_decay=c.plastic_decay,
            oja_decay=c.oja_decay,
            omega_beta=c.omega_beta,
            ponder_threshold=c.ponder_threshold,
            landmark_threshold=c.landmark_threshold,
            pc_loss_weight=c.pc_loss_weight,
            mtp_loss_weight=c.mtp_loss_weight,
            value_res_scale=c.value_res_scale,
        )


PRESETS: dict[str, FozenConfig] = {
    "fozen2-1m1m": FozenConfig(),
    "fozen2-t1": FozenConfig(),
    "fozen2-t2": FozenConfig(
        vocab_size=2048,
        emb_rank=64,
        d_model=192,
        n_layers=12,
        n_heads=6,
        d_ff=192,
        n_columns=4,
        kwta_k=2,
        window_size=128,
        n_landmarks=32,
        pc_rank=8,
        mtp_rank=64,
    ),
    "fozen2-t3": FozenConfig(
        vocab_size=2048,
        emb_rank=64,
        d_model=256,
        n_layers=16,
        n_heads=8,
        d_ff=256,
        n_columns=4,
        kwta_k=2,
        window_size=128,
        n_landmarks=32,
        pc_rank=8,
        mtp_rank=64,
    ),
    "fozen2-t4": FozenConfig(
        vocab_size=2048,
        emb_rank=64,
        d_model=320,
        n_layers=20,
        n_heads=10,
        d_ff=320,
        n_columns=4,
        kwta_k=2,
        window_size=128,
        n_landmarks=32,
        pc_rank=8,
        mtp_rank=64,
    ),
    "fozen2-nano": FozenConfig(
        vocab_size=512,
        emb_rank=0,
        d_model=64,
        n_layers=4,
        n_heads=2,
        d_ff=96,
        n_columns=4,
        kwta_k=2,
        window_size=64,
        n_landmarks=16,
        pc_rank=4,
        mtp_rank=32,
        use_swiglu=0,
    ),
}


def get_preset(name: str) -> FozenConfig:
    if name not in PRESETS:
        raise ValueError(f"Unknown preset '{name}'. Available: {list(PRESETS)}")
    return FozenConfig(**PRESETS[name].__dict__)
