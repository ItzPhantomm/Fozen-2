# `Fozen-2` Architecture Specification

## Design Philosophy: Fixing Modern Bottlenecks Without Reinventing Everything

Modern Transformer LLMs excel at parallel training, pre-norm residual stability, and crisp token lookup, but suffer from four structural weaknesses—especially on edge/phone hardware:

1. **Frozen Inference Weights**: After pretraining, weights never adapt unless you stuff every fact into an expanding prompt.
2. **$O(N^2)$ Attention & KV-Cache Growth**: Attention cost and KV memory grow unboundedly with context length.
3. **100% Dense Activation**: Trivial tokens trigger the entire FFN, saturating mobile memory bandwidth.
4. **No Internal Surprise / Verification**: Models do not distinguish predictable syntax from high-novelty facts.

`Fozen-2` keeps RMSNorm, causal pre-norm residuals, RoPE, QK-Norm, Value Residuals (`ResFormer`-style), SwiGLU gating, and byte-level BPE (`V = 2048` with `64`-rank factorized embeddings), while replacing those bottlenecks with brain-inspired dual-timescale plasticity and plateau-triggered progressive scaling (`Net2Wider + Net2Deeper`).

---

## 1. Exact Parameter Budget (`fozen2-1m1m` / `fozen2-t1`)

Configuration: `V = 2048`, `emb_rank = 64`, `d_model = 128`, `n_layers = 8` (`6 LPSS + 2 Bounded Attention`), `n_heads = 4` (`d_head = 32`), `d_ff = 128` (`4` cortical columns × `32` neurons, `k-WTA top-2` active with SwiGLU), `window = 128`, `landmarks = 32`, `pc_rank = 8`, `mtp_rank = 64`.

- **Slow Structural Parameters (`1,098,033`)**:
  - Factorized tied byte-level BPE embedding (`2048 × 64` + `128 × 64`) + 2-token MTP lookahead (`128→64→128`) + final RMSNorm + ponder gate
  - 8× slow layer projections (`W_q, W_k, W_v, W_o`, SwiGLU `W_up, W_gate, W_down`), RMSNorm scales, predictive-coding predictors, and 6× liquid time-constant gates (`W_tau, W_beta`)
- **Living Plastic Parameters (`1,023,072`)**:
  - **Paired Plastic Synapses (`W_plastic`, `917,504`)**: Parallel plastic matrices on every mixer & FFN projection:
    $$y = \left(W_{\text{slow}} + \alpha \cdot g_{\text{plastic}} \odot W_{\text{plastic}}(t)\right) x$$
  - **16-Element Block Metaplasticity Shield ($\Omega$, `57,344`)**: Stores accumulated synaptic importance per block so well-consolidated knowledge stiffens against overwrite.
  - **LPSS Working Synaptic State ($S_t$, `24,576`)**: 6 layers × 4 heads × `32×32` recurrent associative memory matrix.
  - **Hippocampal Landmark Bank (`16,448`)**: 2 attention layers × 32 salient `(key, value, salience)` slots.
  - **Homeostatic Excitability & Plasticity Gains (`7,200`)**: Per-column firing thresholds $\theta$ + output neuron plasticity gains.

Progressive tiers (`fozen2-t1` `2.12M` → `fozen2-t2` `6.73M` → `fozen2-t3` `15.64M` → `fozen2-t4` `30.27M`) preserve `W_slow`, `W_plastic`, `Omega`, landmarks, and episodes via function-preserving `Net2Wider + Net2Deeper` (`fozen_grow_model`).

---

## 2. Three-Factor Neuromodulated Delta-Oja Plasticity

During inference, fine-tuning, and live chat, each cortical layer computes a local **Predictive Coding Surprise Signal** $M_t \in [0, 1]$ from latent prediction error $\|h_t - \hat{h}_t\|_2$ (optionally modulated by user feedback `reward`).

1. **LPSS Working-Memory Delta Rule**: Inside each LPSS layer, $S_t$ performs exact error-correcting associative recall ($v_t - S_{t-1} k_t$).
2. **Oja-Normalized Synaptic Trace**: On `W_plastic`, pre-synaptic $x_t$ and post-synaptic $y_t$ drive a self-normalizing Oja update ($y_n (x_n - y_n W_{\text{plastic}})$) with bounded `[-2, 2]` clamping so synaptic norms never blow up.
3. **Metaplasticity Damping**:
   $$\Delta W_{\text{plastic}, b} = \frac{1}{1 + \beta \cdot \Omega_b} \left(\eta_{\text{live}} \cdot M_t \cdot y_n (x_n - y_n W_{\text{plastic}, b}) - \gamma_{\text{oja}} W_{\text{plastic}, b}\right)$$

---

## 3. 3:1 Liquid Plastic State-Space (LPSS) + Landmark Attention

- **Layers `0, 1, 2, 4, 5, 6` (LPSS)**: Input-dependent decay $\lambda_t = \sigma(W_\tau x_t)$ and write rate $\beta_t = \sigma(W_\beta x_t)$ drive an L2-normalized Delta-Rule scan over `4 × (32 × 32)` per-head state matrices (`O(1)` memory for arbitrarily long contexts).
- **Layers `3, 7` (Sliding-Window + Hippocampal Landmarks)**: Attend over the most recent `W = 128` tokens with QK-Norm, Value Residuals (`v += 0.25 * v0`), and RoPE **plus** `32` persistent Hippocampal Landmark slots written whenever $M_t$ exceeds salience threshold.

---

## 4. Sparse k-WTA Cortical FFN & System-1 / System-2 Pondering

- **k-WTA SwiGLU Cortical Columns**: `d_ff` FFN units are grouped into `4` columns. Only the top `k = 2` columns (energy minus homeostatic threshold $\theta_c$) fire per token, skipping `50%` of downstream `W_down` compute while balancing column utilization.
- **Adaptive Ponder Loop**: At midpoint (`layer_mid`), if surprise exceeds `ponder_threshold`, `Fozen-2` runs an extra recurrent refinement pass before decoding.

---

## 5. Slow Lifelong Improvement (`fozen sleep`) & `FZN3` Storage

High-surprise token windows enter a compact episodic ring buffer inside `FZN3` checkpoints (storing `W_slow` and `W_plastic` in compact IEEE FP16 while preserving `Omega`, norms, and episodes in FP32). `fozen sleep` replays buffered episodes alongside pretraining anchor samples, gently folding consistent `W_plastic` adaptations into `W_slow`, increasing `Omega` on reinforced circuits, and decaying transient plastic noise.
