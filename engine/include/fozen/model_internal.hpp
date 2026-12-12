#ifndef FOZEN_MODEL_INTERNAL_HPP
#define FOZEN_MODEL_INTERNAL_HPP

#include "fozen/fozen.h"
#include <cstdint>
#include <vector>

namespace fozen {

struct DualLinear {
    int out_dim = 0;
    int in_dim = 0;
    int omega_block = 16;

    std::vector<float> w_slow;
    std::vector<float> w_plastic;
    std::vector<float> omega;
    std::vector<float> plastic_gain;

    // Optional quantized shadow of w_slow for ultra-fast inference
    std::vector<int8_t> w_slow_i8;
    std::vector<float> w_slow_scales;
    bool quant_valid = false;

    // Eligibility trace buffer for live three-factor reward updates
    std::vector<float> last_x;
    std::vector<float> last_y;
    bool has_last_io = false;

    // Lazy AdamW optimizer state
    std::vector<float> g_slow, m_slow, v_slow;
    std::vector<float> g_plastic, m_plastic, v_plastic;
    std::vector<float> g_pgain, m_pgain, v_pgain;

    void init(int out_d, int in_d, int om_blk, uint64_t& rng_state, float scale);
    void ensure_optim();
    void zero_grads();
    void build_w_eff(float alpha, std::vector<float>& w_eff) const;
    void forward_batch(int N, const float* X, float alpha, float* Y, std::vector<float>& w_eff_buf) const;
    void forward_token(const float* x, float alpha, float* y, bool record_io);
    void backward_batch(
        int N,
        const float* X,
        const float* dY,
        const std::vector<float>& w_eff,
        float alpha,
        float* dX,
        std::vector<float>& dw_buf,
        bool grad_slow,
        bool grad_plastic
    );
    float live_plastic_update(float neuromod, float plastic_lr, float oja_decay, float omega_beta, float alpha);
    void quantize_slow();
};

struct PlainLinear {
    int out_dim = 0;
    int in_dim = 0;
    bool has_bias = false;

    std::vector<float> w;
    std::vector<float> b;
    std::vector<float> gw, mw, vw;
    std::vector<float> gb, mb, vb;

    void init(int out_d, int in_d, bool bias, uint64_t& rng_state, float scale);
    void ensure_optim();
    void zero_grads();
    void forward_batch(int N, const float* X, float* Y) const;
    void forward_token(const float* x, float* y) const;
    void backward_batch(int N, const float* X, const float* dY, float* dX);
};

struct FozenLayer {
    bool is_attn = false;
    bool use_swiglu = false;
    int d_model = 0;
    int n_heads = 0;
    int d_head = 0;
    int d_ff = 0;
    int n_columns = 0;
    int kwta_k = 0;
    int window_size = 0;
    int n_landmarks = 0;
    int pc_rank = 0;

    // Pre-norms
    std::vector<float> norm1, g_norm1, m_norm1, v_norm1;
    std::vector<float> norm2, g_norm2, m_norm2, v_norm2;

    // DualLinear mixer + k-WTA FFN (optional w_gate for SwiGLU)
    DualLinear wq, wk, wv, wo;
    DualLinear w_up, w_gate, w_down;

    // LPSS liquid gates
    PlainLinear w_tau, w_beta;

    // Predictive coding next-state predictor (d_model -> pc_rank -> d_model)
    PlainLinear pc_down, pc_up;

    // Homeostatic cortical column thresholds (size n_columns)
    std::vector<float> theta;

    // Live LPSS working synaptic state: [n_heads, d_head, d_head]
    std::vector<float> lpss_state;

    // Live attention sliding window + hippocampal landmark memory
    std::vector<float> kv_k; // [window_size, d_model]
    std::vector<float> kv_v; // [window_size, d_model]
    int kv_pos = 0;
    int kv_len = 0;
    int tok_step = 0;

    std::vector<float> lm_k;        // [n_landmarks, d_model]
    std::vector<float> lm_v;        // [n_landmarks, d_model]
    std::vector<float> lm_salience; // [n_landmarks]
    int lm_count = 0;

    // Predictive coding carry-over prediction from previous token in streaming mode
    std::vector<float> prev_pc_pred;
    bool has_prev_pc = false;

    void init(const FozenConfig& cfg, bool attn, uint64_t& rng_state);
    void ensure_optim();
    void zero_grads();
    void reset_fast_state();
    void reset_plastic_all();
};

struct Episode {
    std::vector<uint16_t> tokens;
    float avg_surprise = 0.0f;
};

struct FozenModelImpl {
    FozenConfig cfg{};
    uint64_t step_count = 0;
    bool fast_quant_enabled = false;

    // Token embedding: [vocab_size, emb_dim] where emb_dim = (emb_rank > 0 ? emb_rank : d_model)
    std::vector<float> emb_table;
    std::vector<float> g_emb, m_emb, v_emb;

    // Optional projection [d_model, emb_rank] when emb_rank > 0
    std::vector<float> emb_proj;
    std::vector<float> g_eproj, m_eproj, v_eproj;

    std::vector<float> final_norm; // [d_model]
    std::vector<float> g_fnorm, m_fnorm, v_fnorm;

    PlainLinear mtp_down, mtp_up;
    PlainLinear ponder_gate; // d_model -> 1

    std::vector<FozenLayer> layers;

    // Episodic ring buffer of high-surprise token windows for sleep consolidation
    std::vector<Episode> episodes;
    size_t max_episodes = 64;
    size_t ep_write_idx = 0;

    // Reusable single-token scratch buffers (zero-malloc inference)
    std::vector<float> tok_h, tok_h_saved, tok_n1, tok_n2, tok_q, tok_k, tok_v, tok_v0;
    std::vector<float> tok_mix, tok_ff_mid, tok_ff_gate, tok_ff_out;
    std::vector<float> tok_pc_mid, tok_pc_pred, tok_ponder_logits, tok_mtp_h, tok_mtp_mid, tok_emb_tmp;
    std::vector<float> tok_attn_scores;
    std::vector<uint8_t> tok_active_cols;

    int eff_emb_dim() const { return cfg.emb_rank > 0 ? cfg.emb_rank : cfg.d_model; }
    void init(const FozenConfig& c, uint64_t seed);
    void ensure_optim();
    void zero_grads();
    void record_episode(const uint16_t* toks, int len, float surprise);
};

} // namespace fozen

struct FozenModel {
    fozen::FozenModelImpl impl;
};

#endif // FOZEN_MODEL_INTERNAL_HPP
