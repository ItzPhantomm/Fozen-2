"""Python ctypes wrapper around the native C++20 ARMv8 NEON Fozen-2 engine."""

from __future__ import annotations

import ctypes
from pathlib import Path
from typing import Optional, Sequence

import numpy as np

from fozen.config import (
    CFozenConfig,
    CParamStats,
    CSleepStats,
    CTelemetry,
    CTrainOpts,
    CTrainStats,
    FozenConfig,
)

MODE_PRETRAIN = 0
MODE_FINETUNE_FULL = 1
MODE_FINETUNE_PLASTIC = 2
MODE_FINETUNE_HYBRID = 3


def _load_lib() -> ctypes.CDLL:
    root = Path(__file__).resolve().parent.parent
    candidates = [
        root / "engine" / "build" / "libfozen.so",
        root / "libfozen.so",
    ]
    for cand in candidates:
        if cand.exists():
            lib = ctypes.CDLL(str(cand))
            _configure_abi(lib)
            return lib
    raise RuntimeError(
        f"Native library libfozen.so not found in {[str(c) for c in candidates]}. "
        "Build it with: ./engine/build.sh"
    )


def _configure_abi(lib: ctypes.CDLL) -> None:
    vp = ctypes.c_void_p
    u16p = ctypes.POINTER(ctypes.c_uint16)
    i32p = ctypes.POINTER(ctypes.c_int32)
    fp = ctypes.POINTER(ctypes.c_float)

    lib.fozen_default_config.restype = CFozenConfig
    lib.fozen_nano_config.restype = CFozenConfig
    lib.fozen_count_params_cfg.argtypes = [ctypes.POINTER(CFozenConfig), ctypes.POINTER(CParamStats)]
    lib.fozen_count_params_cfg.restype = None

    lib.fozen_create.argtypes = [ctypes.POINTER(CFozenConfig), ctypes.c_uint64]
    lib.fozen_create.restype = vp
    lib.fozen_free.argtypes = [vp]
    lib.fozen_free.restype = None

    lib.fozen_save.argtypes = [vp, ctypes.c_char_p]
    lib.fozen_save.restype = ctypes.c_int
    lib.fozen_save_compact.argtypes = [vp, ctypes.c_char_p, ctypes.c_int]
    lib.fozen_save_compact.restype = ctypes.c_int
    lib.fozen_load.argtypes = [ctypes.c_char_p]
    lib.fozen_load.restype = vp
    lib.fozen_grow_model.argtypes = [vp, ctypes.POINTER(CFozenConfig), ctypes.c_uint64]
    lib.fozen_grow_model.restype = vp

    lib.fozen_get_config.argtypes = [vp, ctypes.POINTER(CFozenConfig)]
    lib.fozen_param_counts.argtypes = [vp, ctypes.POINTER(CParamStats)]
    lib.fozen_reset_fast_state.argtypes = [vp]
    lib.fozen_reset_all_plastic.argtypes = [vp]
    lib.fozen_episodic_count.argtypes = [vp]
    lib.fozen_episodic_count.restype = ctypes.c_int32
    lib.fozen_quantize_fast.argtypes = [vp, ctypes.c_int]

    lib.fozen_forward_token.argtypes = [
        vp, ctypes.c_uint16, ctypes.c_float, ctypes.c_int, fp, fp, ctypes.POINTER(CTelemetry)
    ]
    lib.fozen_forward_token.restype = ctypes.c_int

    lib.fozen_apply_reward.argtypes = [vp, ctypes.c_float]
    lib.fozen_apply_reward.restype = ctypes.c_int

    lib.fozen_generate.argtypes = [
        vp, u16p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_int, ctypes.c_uint16, u16p, i32p, ctypes.POINTER(CTelemetry),
    ]
    lib.fozen_generate.restype = ctypes.c_int

    lib.fozen_generate_ex.argtypes = [
        vp, u16p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.c_int,
        ctypes.c_float, ctypes.c_float, ctypes.c_int, ctypes.c_int,
        u16p, ctypes.c_int, u16p, i32p, ctypes.POINTER(CTelemetry),
    ]
    lib.fozen_generate_ex.restype = ctypes.c_int

    lib.fozen_train_batch.argtypes = [
        vp, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.POINTER(CTrainOpts), ctypes.POINTER(CTrainStats)
    ]
    lib.fozen_train_batch.restype = ctypes.c_int

    lib.fozen_eval_batch.argtypes = [
        vp, u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.POINTER(CTrainStats)
    ]
    lib.fozen_eval_batch.restype = ctypes.c_int

    lib.fozen_score_sequence.argtypes = [vp, u16p, ctypes.c_int, fp, fp]
    lib.fozen_score_sequence.restype = ctypes.c_int

    lib.fozen_sleep_consolidate.argtypes = [
        vp, ctypes.c_float, ctypes.c_float, ctypes.c_float,
        u16p, i32p, ctypes.c_int, ctypes.c_int, ctypes.c_float, ctypes.POINTER(CSleepStats),
    ]
    lib.fozen_sleep_consolidate.restype = ctypes.c_int

    lib.fozen_debug_layer_stats.argtypes = [vp, fp, fp, fp, fp]
    lib.fozen_debug_layer_stats.restype = ctypes.c_int


_LIB: Optional[ctypes.CDLL] = None


def get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        _LIB = _load_lib()
    return _LIB


class FozenModel:
    """High-level wrapper over native C++ Fozen-2 model handle."""

    def __init__(self, config: Optional[FozenConfig] = None, seed: int = 42, _ptr: Optional[int] = None) -> None:
        self._lib = get_lib()
        if _ptr is not None:
            self._ptr = _ptr
            ccfg = CFozenConfig()
            self._lib.fozen_get_config(self._ptr, ctypes.byref(ccfg))
            self.config = FozenConfig.from_c(ccfg)
        else:
            self.config = config or FozenConfig()
            ccfg = self.config.to_c()
            self._ptr = self._lib.fozen_create(ctypes.byref(ccfg), ctypes.c_uint64(seed))
            if not self._ptr:
                raise MemoryError("Failed to allocate native FozenModel")

    def __del__(self) -> None:
        ptr = getattr(self, "_ptr", None)
        if ptr:
            self._lib.fozen_free(ptr)
            self._ptr = None

    @classmethod
    def load(cls, path: str | Path) -> "FozenModel":
        lib = get_lib()
        ptr = lib.fozen_load(str(path).encode("utf-8"))
        if not ptr:
            raise IOError(f"Failed to load Fozen-2 checkpoint from '{path}'")
        return cls(_ptr=ptr)

    def save(self, path: str | Path, compact_fp16: bool = True) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        rc = self._lib.fozen_save_compact(self._ptr, str(p).encode("utf-8"), 1 if compact_fp16 else 0)
        if rc != 0:
            raise IOError(f"Failed to save Fozen-2 checkpoint to '{p}' (rc={rc})")

    def grow_to(self, new_config: FozenConfig, seed: int = 42) -> "FozenModel":
        ccfg = new_config.to_c()
        ptr = self._lib.fozen_grow_model(self._ptr, ctypes.byref(ccfg), ctypes.c_uint64(seed))
        if not ptr:
            raise ValueError("Incompatible growth config (must expand dims/layers without changing vocab/emb_rank/swiglu)")
        return FozenModel(_ptr=ptr)

    def param_counts(self) -> dict[str, int]:
        st = CParamStats()
        self._lib.fozen_param_counts(self._ptr, ctypes.byref(st))
        return {
            "slow_params": int(st.slow_params),
            "plastic_params": int(st.plastic_params),
            "total_params": int(st.total_params),
            "plastic_synapses": int(st.plastic_synapses),
            "omega_params": int(st.omega_params),
            "working_state_params": int(st.working_state_params),
            "landmark_params": int(st.landmark_params),
            "homeostatic_params": int(st.homeostatic_params),
        }

    def reset_fast_state(self) -> None:
        self._lib.fozen_reset_fast_state(self._ptr)

    def reset_all_plastic(self) -> None:
        self._lib.fozen_reset_all_plastic(self._ptr)

    def episodic_count(self) -> int:
        return int(self._lib.fozen_episodic_count(self._ptr))

    def quantize_fast(self, enable: bool = True) -> None:
        self._lib.fozen_quantize_fast(self._ptr, 1 if enable else 0)

    def forward_token(
        self,
        token: int,
        reward_signal: float = 0.0,
        plastic_update: bool = True,
        return_mtp: bool = False,
    ) -> tuple[np.ndarray, Optional[np.ndarray], dict[str, float]]:
        logits = np.empty(self.config.vocab_size, dtype=np.float32)
        mtp_logits = np.empty(self.config.vocab_size, dtype=np.float32) if return_mtp else None
        tel = CTelemetry()
        rc = self._lib.fozen_forward_token(
            self._ptr,
            ctypes.c_uint16(token),
            ctypes.c_float(reward_signal),
            1 if plastic_update else 0,
            logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)),
            mtp_logits.ctypes.data_as(ctypes.POINTER(ctypes.c_float)) if mtp_logits is not None else None,
            ctypes.byref(tel),
        )
        if rc != 0:
            raise RuntimeError(f"fozen_forward_token failed (rc={rc})")
        return logits, mtp_logits, {
            "surprise": float(tel.surprise),
            "ponder_steps": float(tel.ponder_steps),
            "active_sparsity": float(tel.active_sparsity),
            "plastic_delta_norm": float(tel.plastic_delta_norm),
            "landmark_writes": float(tel.landmark_writes),
            "elapsed_ms": float(tel.elapsed_ms),
        }

    def apply_reward(self, reward: float) -> None:
        self._lib.fozen_apply_reward(self._ptr, ctypes.c_float(reward))

    def generate(
        self,
        prompt_ids: Sequence[int] | np.ndarray,
        max_new: int = 64,
        temperature: float = 0.7,
        top_k: int = 40,
        min_p: float = 0.06,
        rep_penalty: float = 1.15,
        rep_window: int = 32,
        plastic_online: bool = True,
        eos_id: int = 2,
        stop_tokens: Optional[Sequence[int]] = None,
    ) -> tuple[list[int], dict[str, float]]:
        prompt_arr = np.ascontiguousarray(prompt_ids, dtype=np.uint16)
        stops = np.ascontiguousarray(stop_tokens if stop_tokens is not None else [eos_id], dtype=np.uint16)
        out_arr = np.empty(max_new, dtype=np.uint16)
        out_len = ctypes.c_int32(0)
        tel = CTelemetry()
        rc = self._lib.fozen_generate_ex(
            self._ptr,
            prompt_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(prompt_arr.size),
            int(max_new),
            float(temperature),
            int(top_k),
            float(min_p),
            float(rep_penalty),
            int(rep_window),
            1 if plastic_online else 0,
            stops.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(stops.size),
            out_arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            ctypes.byref(out_len),
            ctypes.byref(tel),
        )
        if rc != 0:
            raise RuntimeError(f"fozen_generate_ex failed (rc={rc})")
        tokens = out_arr[: out_len.value].tolist()
        return tokens, {
            "surprise": float(tel.surprise),
            "ponder_steps": float(tel.ponder_steps),
            "active_sparsity": float(tel.active_sparsity),
            "plastic_delta_norm": float(tel.plastic_delta_norm),
            "landmark_writes": float(tel.landmark_writes),
            "elapsed_ms": float(tel.elapsed_ms),
        }

    def score_sequence(self, tokens: Sequence[int] | np.ndarray) -> tuple[float, float]:
        arr = np.ascontiguousarray(tokens, dtype=np.uint16)
        avg_nll = ctypes.c_float(0.0)
        tot_lp = ctypes.c_float(0.0)
        rc = self._lib.fozen_score_sequence(
            self._ptr,
            arr.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            int(arr.size),
            ctypes.byref(avg_nll),
            ctypes.byref(tot_lp),
        )
        if rc != 0:
            raise RuntimeError(f"fozen_score_sequence failed (rc={rc})")
        return float(avg_nll.value), float(tot_lp.value)

    def train_batch(
        self,
        input_ids: np.ndarray,
        target_ids: np.ndarray,
        lr: float = 1e-3,
        mode: int = MODE_PRETRAIN,
        weight_decay: float = 0.01,
        grad_clip: float = 1.0,
        reset_state_per_seq: bool = True,
        update_plastic_live: bool = False,
        record_episodes: bool = True,
    ) -> dict[str, float]:
        inp = np.ascontiguousarray(input_ids, dtype=np.uint16)
        tgt = np.ascontiguousarray(target_ids, dtype=np.int32)
        if inp.ndim != 2 or tgt.shape != inp.shape:
            raise ValueError(f"Expected 2D matching arrays, got {inp.shape} vs {tgt.shape}")
        B, T = inp.shape
        opts = CTrainOpts(
            mode=mode,
            reset_state_per_seq=1 if reset_state_per_seq else 0,
            update_plastic_live=1 if update_plastic_live else 0,
            record_episodes=1 if record_episodes else 0,
            lr=lr,
            weight_decay=weight_decay,
            grad_clip=grad_clip,
            beta1=0.9,
            beta2=0.95,
            eps=1e-8,
        )
        st = CTrainStats()
        rc = self._lib.fozen_train_batch(
            self._ptr,
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            B,
            T,
            ctypes.byref(opts),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"fozen_train_batch failed (rc={rc})")
        return {
            "lm_loss": float(st.lm_loss),
            "mtp_loss": float(st.mtp_loss),
            "pc_loss": float(st.pc_loss),
            "total_loss": float(st.total_loss),
            "token_acc": float(st.token_acc),
            "avg_surprise": float(st.avg_surprise),
            "grad_norm": float(st.grad_norm),
            "elapsed_ms": float(st.elapsed_ms),
            "valid_tokens": int(st.valid_tokens),
        }

    def eval_batch(
        self,
        input_ids: np.ndarray,
        target_ids: np.ndarray,
        update_plastic: bool = False,
    ) -> dict[str, float]:
        inp = np.ascontiguousarray(input_ids, dtype=np.uint16)
        tgt = np.ascontiguousarray(target_ids, dtype=np.int32)
        B, T = inp.shape
        st = CTrainStats()
        rc = self._lib.fozen_eval_batch(
            self._ptr,
            inp.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16)),
            tgt.ctypes.data_as(ctypes.POINTER(ctypes.c_int32)),
            B,
            T,
            1 if update_plastic else 0,
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"fozen_eval_batch failed (rc={rc})")
        return {
            "lm_loss": float(st.lm_loss),
            "mtp_loss": float(st.mtp_loss),
            "pc_loss": float(st.pc_loss),
            "total_loss": float(st.total_loss),
            "token_acc": float(st.token_acc),
            "avg_surprise": float(st.avg_surprise),
            "elapsed_ms": float(st.elapsed_ms),
            "valid_tokens": int(st.valid_tokens),
        }

    def sleep_consolidate(
        self,
        alpha_transfer: float = 0.08,
        omega_gain: float = 0.5,
        plastic_decay: float = 0.90,
        anchor_inputs: Optional[np.ndarray] = None,
        anchor_targets: Optional[np.ndarray] = None,
        replay_lr: float = 1e-4,
    ) -> dict[str, float]:
        st = CSleepStats()
        if anchor_inputs is not None and anchor_targets is not None:
            ai = np.ascontiguousarray(anchor_inputs, dtype=np.uint16)
            at = np.ascontiguousarray(anchor_targets, dtype=np.int32)
            ab, as_len = ai.shape
            ai_ptr = ai.ctypes.data_as(ctypes.POINTER(ctypes.c_uint16))
            at_ptr = at.ctypes.data_as(ctypes.POINTER(ctypes.c_int32))
        else:
            ab, as_len = 0, 0
            ai_ptr = None
            at_ptr = None

        rc = self._lib.fozen_sleep_consolidate(
            self._ptr,
            float(alpha_transfer),
            float(omega_gain),
            float(plastic_decay),
            ai_ptr,
            at_ptr,
            ab,
            as_len,
            float(replay_lr),
            ctypes.byref(st),
        )
        if rc != 0:
            raise RuntimeError(f"fozen_sleep_consolidate failed (rc={rc})")
        return {
            "replayed_episodes": int(st.replayed_episodes),
            "avg_plastic_norm_before": float(st.avg_plastic_norm_before),
            "avg_plastic_norm_after": float(st.avg_plastic_norm_after),
            "avg_omega": float(st.avg_omega),
            "elapsed_ms": float(st.elapsed_ms),
        }

    def layer_stats(self) -> dict[str, float]:
        sn, pn, om, st = ctypes.c_float(), ctypes.c_float(), ctypes.c_float(), ctypes.c_float()
        self._lib.fozen_debug_layer_stats(
            self._ptr, ctypes.byref(sn), ctypes.byref(pn), ctypes.byref(om), ctypes.byref(st)
        )
        return {
            "slow_norm": float(sn.value),
            "plastic_norm": float(pn.value),
            "omega_mean": float(om.value),
            "state_norm": float(st.value),
        }
