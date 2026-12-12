#include "fozen/fozen.h"
#include "fozen/model_internal.hpp"
#include "fozen/neon_kernels.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <numeric>
#include <vector>

#if defined(__aarch64__) || defined(_M_ARM64)
#include <arm_neon.h>
#endif

namespace {

static inline uint64_t splitmix64(uint64_t& x) {
    x += 0x9e3779b97f4a7c15ULL;
    uint64_t z = x;
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
    return z ^ (z >> 31);
}

static inline float rand_uniform(uint64_t& rng) {
    return static_cast<float>((splitmix64(rng) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

static inline float rand_normal(uint64_t& rng) {
    float u1 = std::max(1e-7f, rand_uniform(rng));
    float u2 = rand_uniform(rng);
    return std::sqrt(-2.0f * std::log(u1)) * std::cos(6.28318530718f * u2);
}

static inline float sigmoid_f(float x) {
    if (x >= 0.0f) {
        float e = std::exp(-x);
        return 1.0f / (1.0f + e);
    }
    float e = std::exp(x);
    return e / (1.0f + e);
}

static inline float silu_f(float x) {
    return x * sigmoid_f(x);
}

static void apply_rope_vec(int n_heads, int d_head, int pos, float* vec) {
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + h * d_head;
        for (int i = 0; i + 1 < d_head; i += 2) {
            const float freq = std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(d_head));
            const float angle = static_cast<float>(pos) * freq;
            const float c = std::cos(angle);
            const float s = std::sin(angle);
            const float v0 = vh[i];
            const float v1 = vh[i + 1];
            vh[i] = v0 * c - v1 * s;
            vh[i + 1] = v0 * s + v1 * c;
        }
    }
}

static void normalize_head_vec(int d_head, float* v) {
    const float nsq = fozen::vec_norm_sq(d_head, v);
    const float inv = 1.0f / std::sqrt(nsq + 1e-6f);
    for (int i = 0; i < d_head; ++i) v[i] *= inv;
}

static void qk_rms_norm_vec(int n_heads, int d_head, float* vec) {
    for (int h = 0; h < n_heads; ++h) {
        float* vh = vec + h * d_head;
        const float nsq = fozen::vec_norm_sq(d_head, vh);
        const float inv = 1.0f / std::sqrt(nsq / static_cast<float>(d_head) + 1e-5f);
        for (int i = 0; i < d_head; ++i) vh[i] *= inv;
    }
}

static void embed_lookup_token(const fozen::FozenModelImpl& impl, int tid, float* out) {
    const int d = impl.cfg.d_model;
    const int ed = impl.eff_emb_dim();
    const float* erow = impl.emb_table.data() + tid * ed;
    if (impl.cfg.emb_rank > 0) {
        fozen::gemv_nt_f32(d, ed, impl.emb_proj.data(), erow, out);
    } else {
        std::memcpy(out, erow, static_cast<size_t>(d) * sizeof(float));
    }
}

static void project_logits_token(fozen::FozenModelImpl& impl, const float* h_vec, float* out_logits) {
    const int V = impl.cfg.vocab_size;
    const int d = impl.cfg.d_model;
    const int ed = impl.eff_emb_dim();
    if (impl.cfg.emb_rank > 0) {
        // out = emb_table[V, ed] @ (emb_proj[d, ed]^T @ h_vec[d])
        for (int r = 0; r < ed; ++r) {
            float s = 0.0f;
            for (int i = 0; i < d; ++i) {
                s += impl.emb_proj[static_cast<size_t>(i * ed + r)] * h_vec[i];
            }
            impl.tok_emb_tmp[static_cast<size_t>(r)] = s;
        }
        fozen::gemv_nt_f32(V, ed, impl.emb_table.data(), impl.tok_emb_tmp.data(), out_logits);
    } else {
        fozen::gemv_nt_f32(V, d, impl.emb_table.data(), h_vec, out_logits);
    }
}

static int sample_token_ex(
    const float* raw_logits,
    int vocab_size,
    float temperature,
    int top_k,
    float min_p,
    float rep_penalty,
    const std::vector<uint16_t>& recent_tokens,
    uint64_t& rng
) {
    std::vector<float> logits(raw_logits, raw_logits + vocab_size);
    if (rep_penalty > 1.0f && !recent_tokens.empty()) {
        std::vector<uint8_t> seen(static_cast<size_t>(vocab_size), 0);
        for (uint16_t tok : recent_tokens) {
            const int tid = static_cast<int>(tok) % vocab_size;
            if (seen[static_cast<size_t>(tid)]) continue;
            seen[static_cast<size_t>(tid)] = 1;
            logits[static_cast<size_t>(tid)] =
                logits[static_cast<size_t>(tid)] > 0.0f
                    ? logits[static_cast<size_t>(tid)] / rep_penalty
                    : logits[static_cast<size_t>(tid)] * rep_penalty;
        }
    }

    if (temperature <= 1e-4f) {
        return static_cast<int>(std::max_element(logits.begin(), logits.end()) - logits.begin());
    }

    int k = (top_k > 0 && top_k < vocab_size) ? top_k : vocab_size;
    std::vector<std::pair<float, int>> items(static_cast<size_t>(vocab_size));
    for (int i = 0; i < vocab_size; ++i) {
        items[static_cast<size_t>(i)] = {logits[static_cast<size_t>(i)] / temperature, i};
    }
    if (k < vocab_size) {
        std::partial_sort(
            items.begin(),
            items.begin() + k,
            items.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; }
        );
    } else {
        std::sort(
            items.begin(),
            items.end(),
            [](const auto& a, const auto& b) { return a.first > b.first; }
        );
    }

    const float max_v = items[0].first;
    double sum = 0.0;
    std::vector<double> probs(static_cast<size_t>(k));
    for (int i = 0; i < k; ++i) {
        double p = std::exp(static_cast<double>(items[static_cast<size_t>(i)].first - max_v));
        probs[static_cast<size_t>(i)] = p;
        sum += p;
    }

    // Min-P truncation relative to highest probability token
    if (min_p > 0.0f && sum > 0.0) {
        const double threshold = (probs[0] / sum) * static_cast<double>(min_p);
        double kept_sum = 0.0;
        int kept = 0;
        for (int i = 0; i < k; ++i) {
            if (i == 0 || (probs[static_cast<size_t>(i)] / sum) >= threshold) {
                kept_sum += probs[static_cast<size_t>(i)];
                kept++;
            } else {
                break;
            }
        }
        k = std::max(1, kept);
        sum = kept_sum;
    }

    double r = static_cast<double>(rand_uniform(rng)) * sum;
    double cdf = 0.0;
    for (int i = 0; i < k; ++i) {
        cdf += probs[static_cast<size_t>(i)];
        if (r <= cdf) return items[static_cast<size_t>(i)].second;
    }
    return items[static_cast<size_t>(k - 1)].second;
}

} // namespace

namespace fozen {

void DualLinear::init(int out_d, int in_d, int om_blk, uint64_t& rng_state, float scale) {
    out_dim = out_d;
    in_dim = in_d;
    omega_block = std::max(1, om_blk);
    const size_t n = static_cast<size_t>(out_d) * static_cast<size_t>(in_d);

    w_slow.resize(n);
    for (size_t i = 0; i < n; ++i) {
        w_slow[i] = rand_normal(rng_state) * scale;
    }

    w_plastic.assign(n, 0.0f);
    const size_t n_om = (n + static_cast<size_t>(omega_block) - 1) / static_cast<size_t>(omega_block);
    omega.assign(n_om, 0.0f);
    plastic_gain.assign(static_cast<size_t>(out_d), 1.0f);

    last_x.assign(static_cast<size_t>(in_d), 0.0f);
    last_y.assign(static_cast<size_t>(out_d), 0.0f);
    has_last_io = false;
    quant_valid = false;
}

void DualLinear::ensure_optim() {
    if (!g_slow.empty()) return;
    const size_t n = w_slow.size();
    g_slow.assign(n, 0.0f);
    m_slow.assign(n, 0.0f);
    v_slow.assign(n, 0.0f);

    g_plastic.assign(n, 0.0f);
    m_plastic.assign(n, 0.0f);
    v_plastic.assign(n, 0.0f);

    g_pgain.assign(plastic_gain.size(), 0.0f);
    m_pgain.assign(plastic_gain.size(), 0.0f);
    v_pgain.assign(plastic_gain.size(), 0.0f);
}

void DualLinear::zero_grads() {
    if (g_slow.empty()) return;
    std::fill(g_slow.begin(), g_slow.end(), 0.0f);
    std::fill(g_plastic.begin(), g_plastic.end(), 0.0f);
    std::fill(g_pgain.begin(), g_pgain.end(), 0.0f);
}

void DualLinear::build_w_eff(float alpha, std::vector<float>& w_eff) const {
    w_eff.resize(w_slow.size());
    for (int o = 0; o < out_dim; ++o) {
        const float ag = alpha * plastic_gain[static_cast<size_t>(o)];
        const float* ws = w_slow.data() + o * in_dim;
        const float* wp = w_plastic.data() + o * in_dim;
        float* we = w_eff.data() + o * in_dim;
        int i = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
        const float32x4_t vag = vdupq_n_f32(ag);
        for (; i + 4 <= in_dim; i += 4) {
            vst1q_f32(we + i, vfmaq_f32(vld1q_f32(ws + i), vag, vld1q_f32(wp + i)));
        }
#endif
        for (; i < in_dim; ++i) {
            we[i] = ws[i] + ag * wp[i];
        }
    }
}

void DualLinear::forward_batch(int N, const float* X, float alpha, float* Y, std::vector<float>& w_eff_buf) const {
    build_w_eff(alpha, w_eff_buf);
    gemm_nt(N, out_dim, in_dim, 1.0f, X, in_dim, w_eff_buf.data(), in_dim, 0.0f, Y, out_dim);
}

void DualLinear::forward_token(const float* x, float alpha, float* y, bool record_io) {
    if (quant_valid && static_cast<int>(w_slow_i8.size()) == out_dim * in_dim) {
        gemv_nt_i8(out_dim, in_dim, w_slow_i8.data(), w_slow_scales.data(), x, y);
        for (int o = 0; o < out_dim; ++o) {
            const float ag = alpha * plastic_gain[static_cast<size_t>(o)];
            y[o] += ag * vec_dot(in_dim, w_plastic.data() + o * in_dim, x);
        }
    } else {
        for (int o = 0; o < out_dim; ++o) {
            const float ag = alpha * plastic_gain[static_cast<size_t>(o)];
            const float s_slow = vec_dot(in_dim, w_slow.data() + o * in_dim, x);
            const float s_plas = vec_dot(in_dim, w_plastic.data() + o * in_dim, x);
            y[o] = s_slow + ag * s_plas;
        }
    }
    if (record_io) {
        std::memcpy(last_x.data(), x, static_cast<size_t>(in_dim) * sizeof(float));
        std::memcpy(last_y.data(), y, static_cast<size_t>(out_dim) * sizeof(float));
        has_last_io = true;
    }
}

void DualLinear::backward_batch(
    int N,
    const float* X,
    const float* dY,
    const std::vector<float>& w_eff,
    float alpha,
    float* dX,
    std::vector<float>& dw_buf,
    bool grad_slow,
    bool grad_plastic
) {
    ensure_optim();
    if (dX) {
        gemm_nn(N, in_dim, out_dim, 1.0f, dY, out_dim, w_eff.data(), in_dim, 1.0f, dX, in_dim);
    }
    dw_buf.resize(w_slow.size());
    gemm_tn(out_dim, in_dim, N, 1.0f, dY, out_dim, X, in_dim, 0.0f, dw_buf.data(), in_dim);

    if (grad_slow) {
        for (size_t i = 0; i < w_slow.size(); ++i) {
            g_slow[i] += dw_buf[i];
        }
    }
    if (grad_plastic) {
        for (int o = 0; o < out_dim; ++o) {
            const float pg = plastic_gain[static_cast<size_t>(o)];
            const float ag = alpha * pg;
            const float* dw_row = dw_buf.data() + o * in_dim;
            const float* wp_row = w_plastic.data() + o * in_dim;
            float* gp_row = g_plastic.data() + o * in_dim;
            float pg_acc = 0.0f;
            for (int i = 0; i < in_dim; ++i) {
                gp_row[i] += ag * dw_row[i];
                pg_acc += alpha * wp_row[i] * dw_row[i];
            }
            g_pgain[static_cast<size_t>(o)] += pg_acc;
        }
    }
}

float DualLinear::live_plastic_update(
    float neuromod,
    float plastic_lr,
    float oja_decay,
    float omega_beta,
    float alpha
) {
    if (!has_last_io || std::fabs(neuromod) < 1e-4f) return 0.0f;

    const float x_inv = 1.0f / std::sqrt(vec_norm_sq(in_dim, last_x.data()) + 1e-6f);
    const float y_inv = 1.0f / std::sqrt(vec_norm_sq(out_dim, last_y.data()) + 1e-6f);
    const float step = plastic_lr * neuromod;
    float delta_sq = 0.0f;

    float stack_xn[1024];
    std::vector<float> heap_xn;
    float* xn_buf = stack_xn;
    if (in_dim > 1024) {
        heap_xn.resize(static_cast<size_t>(in_dim));
        xn_buf = heap_xn.data();
    }
    for (int i = 0; i < in_dim; ++i) xn_buf[i] = last_x[static_cast<size_t>(i)] * x_inv;

    for (int o = 0; o < out_dim; ++o) {
        const float yn = last_y[static_cast<size_t>(o)] * y_inv;
        const float ag_eff = step * (0.25f + 0.75f * std::fabs(plastic_gain[static_cast<size_t>(o)])) / (1.0f + 0.1f * alpha);
        const float eta_yn = ag_eff * yn;
        const float decay_eff = ag_eff * yn * yn + oja_decay;
        float* wp = w_plastic.data() + o * in_dim;
        const int base_idx = o * in_dim;

        int i = 0;
        if (omega_block == 16 && (base_idx % 16 == 0)) {
#if defined(__aarch64__) || defined(_M_ARM64)
            const float32x4_t vmin = vdupq_n_f32(-2.0f);
            const float32x4_t vmax = vdupq_n_f32(2.0f);
            float32x4_t vdsq = vdupq_n_f32(0.0f);
            for (; i + 16 <= in_dim; i += 16) {
                const float om = omega[static_cast<size_t>((base_idx + i) >> 4)];
                const float damp = 1.0f / (1.0f + omega_beta * om);
                const float32x4_t v_eta = vdupq_n_f32(damp * eta_yn);
                const float32x4_t v_dec = vdupq_n_f32(1.0f - damp * decay_eff);
                for (int sub = 0; sub < 16; sub += 4) {
                    const float32x4_t vw = vld1q_f32(wp + i + sub);
                    const float32x4_t vx = vld1q_f32(xn_buf + i + sub);
                    float32x4_t wn = vfmaq_f32(vmulq_f32(vw, v_dec), v_eta, vx);
                    wn = vminq_f32(vmaxq_f32(wn, vmin), vmax);
                    vst1q_f32(wp + i + sub, wn);
                    const float32x4_t diff = vsubq_f32(wn, vw);
                    vdsq = vfmaq_f32(vdsq, diff, diff);
                }
            }
            delta_sq += vaddvq_f32(vdsq);
#endif
        }
        for (; i < in_dim; ++i) {
            const float w_old = wp[i];
            const float om = omega[static_cast<size_t>((base_idx + i) / omega_block)];
            const float damp = 1.0f / (1.0f + omega_beta * om);
            const float dw = damp * (eta_yn * xn_buf[i] - decay_eff * w_old);
            const float w_new = std::clamp(w_old + dw, -2.0f, 2.0f);
            wp[i] = w_new;
            delta_sq += (w_new - w_old) * (w_new - w_old);
        }
    }
    return std::sqrt(delta_sq);
}

void DualLinear::quantize_slow() {
    w_slow_i8.resize(w_slow.size());
    w_slow_scales.resize(static_cast<size_t>(out_dim));
    quantize_rows_i8(out_dim, in_dim, w_slow.data(), w_slow_i8.data(), w_slow_scales.data());
    quant_valid = true;
}

void PlainLinear::init(int out_d, int in_d, bool bias, uint64_t& rng_state, float scale) {
    out_dim = out_d;
    in_dim = in_d;
    has_bias = bias;
    w.resize(static_cast<size_t>(out_d) * static_cast<size_t>(in_d));
    for (size_t i = 0; i < w.size(); ++i) {
        w[i] = rand_normal(rng_state) * scale;
    }
    if (has_bias) b.assign(static_cast<size_t>(out_d), 0.0f);
}

void PlainLinear::ensure_optim() {
    if (!gw.empty()) return;
    gw.assign(w.size(), 0.0f);
    mw.assign(w.size(), 0.0f);
    vw.assign(w.size(), 0.0f);
    if (has_bias) {
        gb.assign(b.size(), 0.0f);
        mb.assign(b.size(), 0.0f);
        vb.assign(b.size(), 0.0f);
    }
}

void PlainLinear::zero_grads() {
    if (gw.empty()) return;
    std::fill(gw.begin(), gw.end(), 0.0f);
    if (has_bias) std::fill(gb.begin(), gb.end(), 0.0f);
}

void PlainLinear::forward_batch(int N, const float* X, float* Y) const {
    gemm_nt(N, out_dim, in_dim, 1.0f, X, in_dim, w.data(), in_dim, 0.0f, Y, out_dim);
    if (has_bias) {
        for (int n = 0; n < N; ++n) {
            float* yr = Y + n * out_dim;
            for (int o = 0; o < out_dim; ++o) yr[o] += b[static_cast<size_t>(o)];
        }
    }
}

void PlainLinear::forward_token(const float* x, float* y) const {
    gemv_nt_f32(out_dim, in_dim, w.data(), x, y);
    if (has_bias) {
        for (int o = 0; o < out_dim; ++o) y[o] += b[static_cast<size_t>(o)];
    }
}

void PlainLinear::backward_batch(int N, const float* X, const float* dY, float* dX) {
    ensure_optim();
    if (dX) {
        gemm_nn(N, in_dim, out_dim, 1.0f, dY, out_dim, w.data(), in_dim, 1.0f, dX, in_dim);
    }
    gemm_tn(out_dim, in_dim, N, 1.0f, dY, out_dim, X, in_dim, 1.0f, gw.data(), in_dim);
    if (has_bias) {
        for (int n = 0; n < N; ++n) {
            const float* dyr = dY + n * out_dim;
            for (int o = 0; o < out_dim; ++o) gb[static_cast<size_t>(o)] += dyr[o];
        }
    }
}

void FozenLayer::init(const FozenConfig& cfg, bool attn, uint64_t& rng_state) {
    is_attn = attn;
    use_swiglu = (cfg.use_swiglu != 0);
    d_model = cfg.d_model;
    n_heads = cfg.n_heads;
    d_head = cfg.d_model / cfg.n_heads;
    d_ff = cfg.d_ff;
    n_columns = cfg.n_columns;
    kwta_k = std::min(cfg.kwta_k, cfg.n_columns);
    window_size = cfg.window_size;
    n_landmarks = cfg.n_landmarks;
    pc_rank = cfg.pc_rank;

    norm1.assign(static_cast<size_t>(d_model), 1.0f);
    norm2.assign(static_cast<size_t>(d_model), 1.0f);

    const float s_in = 1.0f / std::sqrt(static_cast<float>(d_model));
    const float s_res = s_in / std::sqrt(2.0f * static_cast<float>(cfg.n_layers));
    const float s_ff = 1.0f / std::sqrt(static_cast<float>(d_ff));

    wq.init(d_model, d_model, cfg.omega_block, rng_state, s_in);
    wk.init(d_model, d_model, cfg.omega_block, rng_state, s_in);
    wv.init(d_model, d_model, cfg.omega_block, rng_state, s_in);
    wo.init(d_model, d_model, cfg.omega_block, rng_state, s_res);

    w_up.init(d_ff, d_model, cfg.omega_block, rng_state, s_in);
    if (use_swiglu) {
        w_gate.init(d_ff, d_model, cfg.omega_block, rng_state, s_in);
    }
    w_down.init(d_model, d_ff, cfg.omega_block, rng_state, s_ff / std::sqrt(2.0f * static_cast<float>(cfg.n_layers)));

    pc_down.init(pc_rank, d_model, false, rng_state, s_in);
    pc_up.init(d_model, pc_rank, false, rng_state, 0.02f);

    theta.assign(static_cast<size_t>(n_columns), 0.0f);
    prev_pc_pred.assign(static_cast<size_t>(d_model), 0.0f);
    has_prev_pc = false;

    if (!is_attn) {
        w_tau.init(n_heads, d_model, true, rng_state, s_in * 0.5f);
        for (float& b : w_tau.b) b = 1.5f;
        w_beta.init(n_heads, d_model, true, rng_state, s_in * 0.5f);
        for (float& b : w_beta.b) b = -0.5f;
        lpss_state.assign(static_cast<size_t>(n_heads * d_head * d_head), 0.0f);
    } else {
        kv_k.assign(static_cast<size_t>(window_size * d_model), 0.0f);
        kv_v.assign(static_cast<size_t>(window_size * d_model), 0.0f);
        kv_pos = 0;
        kv_len = 0;
        tok_step = 0;
        lm_k.assign(static_cast<size_t>(n_landmarks * d_model), 0.0f);
        lm_v.assign(static_cast<size_t>(n_landmarks * d_model), 0.0f);
        lm_salience.assign(static_cast<size_t>(n_landmarks), 0.0f);
        lm_count = 0;
    }
}

void FozenLayer::ensure_optim() {
    if (g_norm1.empty()) {
        g_norm1.assign(norm1.size(), 0.0f);
        m_norm1.assign(norm1.size(), 0.0f);
        v_norm1.assign(norm1.size(), 0.0f);
        g_norm2.assign(norm2.size(), 0.0f);
        m_norm2.assign(norm2.size(), 0.0f);
        v_norm2.assign(norm2.size(), 0.0f);
    }
    wq.ensure_optim();
    wk.ensure_optim();
    wv.ensure_optim();
    wo.ensure_optim();
    w_up.ensure_optim();
    if (use_swiglu) w_gate.ensure_optim();
    w_down.ensure_optim();
    pc_down.ensure_optim();
    pc_up.ensure_optim();
    if (!is_attn) {
        w_tau.ensure_optim();
        w_beta.ensure_optim();
    }
}

void FozenLayer::zero_grads() {
    if (!g_norm1.empty()) {
        std::fill(g_norm1.begin(), g_norm1.end(), 0.0f);
        std::fill(g_norm2.begin(), g_norm2.end(), 0.0f);
    }
    wq.zero_grads();
    wk.zero_grads();
    wv.zero_grads();
    wo.zero_grads();
    w_up.zero_grads();
    if (use_swiglu) w_gate.zero_grads();
    w_down.zero_grads();
    pc_down.zero_grads();
    pc_up.zero_grads();
    if (!is_attn) {
        w_tau.zero_grads();
        w_beta.zero_grads();
    }
}

void FozenLayer::reset_fast_state() {
    std::fill(lpss_state.begin(), lpss_state.end(), 0.0f);
    std::fill(kv_k.begin(), kv_k.end(), 0.0f);
    std::fill(kv_v.begin(), kv_v.end(), 0.0f);
    kv_pos = 0;
    kv_len = 0;
    tok_step = 0;
    std::fill(prev_pc_pred.begin(), prev_pc_pred.end(), 0.0f);
    has_prev_pc = false;
}

void FozenLayer::reset_plastic_all() {
    reset_fast_state();
    std::fill(lm_k.begin(), lm_k.end(), 0.0f);
    std::fill(lm_v.begin(), lm_v.end(), 0.0f);
    std::fill(lm_salience.begin(), lm_salience.end(), 0.0f);
    lm_count = 0;
    std::fill(theta.begin(), theta.end(), 0.0f);

    std::vector<DualLinear*> dls = {&wq, &wk, &wv, &wo, &w_up, &w_down};
    if (use_swiglu) dls.push_back(&w_gate);
    for (DualLinear* dl : dls) {
        std::fill(dl->w_plastic.begin(), dl->w_plastic.end(), 0.0f);
        std::fill(dl->omega.begin(), dl->omega.end(), 0.0f);
        std::fill(dl->plastic_gain.begin(), dl->plastic_gain.end(), 1.0f);
    }
}

void FozenModelImpl::init(const FozenConfig& c, uint64_t seed) {
    cfg = c;
    step_count = 0;
    fast_quant_enabled = false;
    uint64_t rng = seed ? seed : 0x464F5A454E32ULL;

    const int ed = eff_emb_dim();
    emb_table.resize(static_cast<size_t>(cfg.vocab_size) * static_cast<size_t>(ed));
    for (float& v : emb_table) v = rand_normal(rng) * 0.02f;

    if (cfg.emb_rank > 0) {
        const float ps = 1.0f / std::sqrt(static_cast<float>(cfg.emb_rank));
        emb_proj.resize(static_cast<size_t>(cfg.d_model) * static_cast<size_t>(cfg.emb_rank));
        for (float& v : emb_proj) v = rand_normal(rng) * ps;
    } else {
        emb_proj.clear();
    }

    final_norm.assign(static_cast<size_t>(cfg.d_model), 1.0f);
    const float s_in = 1.0f / std::sqrt(static_cast<float>(cfg.d_model));
    mtp_down.init(cfg.mtp_rank, cfg.d_model, false, rng, s_in);
    mtp_up.init(cfg.d_model, cfg.mtp_rank, false, rng, 0.02f);
    ponder_gate.init(1, cfg.d_model, true, rng, s_in * 0.25f);
    ponder_gate.b[0] = -0.5f;

    layers.resize(static_cast<size_t>(cfg.n_layers));
    for (int l = 0; l < cfg.n_layers; ++l) {
        const bool is_attn = (cfg.attn_every > 0) && (((l + 1) % cfg.attn_every) == 0);
        layers[static_cast<size_t>(l)].init(cfg, is_attn, rng);
    }

    episodes.clear();
    ep_write_idx = 0;

    tok_h.resize(static_cast<size_t>(cfg.d_model));
    tok_h_saved.resize(static_cast<size_t>(cfg.d_model));
    tok_n1.resize(static_cast<size_t>(cfg.d_model));
    tok_n2.resize(static_cast<size_t>(cfg.d_model));
    tok_q.resize(static_cast<size_t>(cfg.d_model));
    tok_k.resize(static_cast<size_t>(cfg.d_model));
    tok_v.resize(static_cast<size_t>(cfg.d_model));
    tok_v0.resize(static_cast<size_t>(cfg.d_model));
    tok_mix.resize(static_cast<size_t>(cfg.d_model));
    tok_ff_mid.resize(static_cast<size_t>(cfg.d_ff));
    tok_ff_gate.resize(static_cast<size_t>(cfg.d_ff));
    tok_ff_out.resize(static_cast<size_t>(cfg.d_model));
    tok_pc_mid.resize(static_cast<size_t>(cfg.pc_rank));
    tok_pc_pred.resize(static_cast<size_t>(cfg.d_model));
    tok_ponder_logits.resize(1);
    tok_mtp_h.resize(static_cast<size_t>(cfg.d_model));
    tok_mtp_mid.resize(static_cast<size_t>(cfg.mtp_rank));
    tok_emb_tmp.resize(static_cast<size_t>(ed));
    tok_attn_scores.resize(static_cast<size_t>(cfg.window_size + cfg.n_landmarks));
    tok_active_cols.resize(static_cast<size_t>(cfg.n_columns));
}

void FozenModelImpl::ensure_optim() {
    if (g_emb.empty()) {
        g_emb.assign(emb_table.size(), 0.0f);
        m_emb.assign(emb_table.size(), 0.0f);
        v_emb.assign(emb_table.size(), 0.0f);
        if (cfg.emb_rank > 0) {
            g_eproj.assign(emb_proj.size(), 0.0f);
            m_eproj.assign(emb_proj.size(), 0.0f);
            v_eproj.assign(emb_proj.size(), 0.0f);
        }
        g_fnorm.assign(final_norm.size(), 0.0f);
        m_fnorm.assign(final_norm.size(), 0.0f);
        v_fnorm.assign(final_norm.size(), 0.0f);
    }
    mtp_down.ensure_optim();
    mtp_up.ensure_optim();
    ponder_gate.ensure_optim();
    for (auto& ly : layers) ly.ensure_optim();
}

void FozenModelImpl::zero_grads() {
    if (!g_emb.empty()) {
        std::fill(g_emb.begin(), g_emb.end(), 0.0f);
        std::fill(g_eproj.begin(), g_eproj.end(), 0.0f);
        std::fill(g_fnorm.begin(), g_fnorm.end(), 0.0f);
    }
    mtp_down.zero_grads();
    mtp_up.zero_grads();
    ponder_gate.zero_grads();
    for (auto& ly : layers) ly.zero_grads();
}

void FozenModelImpl::record_episode(const uint16_t* toks, int len, float surprise) {
    if (!toks || len <= 1) return;
    Episode ep;
    ep.tokens.assign(toks, toks + len);
    ep.avg_surprise = surprise;

    if (episodes.size() < max_episodes) {
        episodes.push_back(std::move(ep));
    } else {
        size_t replace_idx = ep_write_idx % max_episodes;
        float min_s = episodes[replace_idx].avg_surprise;
        for (size_t i = 0; i < episodes.size(); ++i) {
            if (episodes[i].avg_surprise < min_s) {
                min_s = episodes[i].avg_surprise;
                replace_idx = i;
            }
        }
        episodes[replace_idx] = std::move(ep);
        ep_write_idx++;
    }
}

} // namespace fozen

extern "C" {

FozenConfig fozen_default_config(void) {
    FozenConfig c{};
    c.vocab_size = 2048;
    c.emb_rank = 64;
    c.d_model = 128;
    c.n_layers = 8;
    c.n_heads = 4;
    c.d_ff = 128;
    c.n_columns = 4;
    c.kwta_k = 2;
    c.attn_every = 4;
    c.window_size = 128;
    c.n_landmarks = 32;
    c.pc_rank = 8;
    c.mtp_rank = 64;
    c.omega_block = 16;
    c.max_ponder = 1;
    c.use_swiglu = 1;
    c.use_qk_norm = 1;
    c.use_value_res = 1;
    c.plastic_alpha = 0.35f;
    c.plastic_lr = 0.015f;
    c.plastic_decay = 0.96f;
    c.oja_decay = 0.001f;
    c.omega_beta = 4.0f;
    c.ponder_threshold = 0.45f;
    c.landmark_threshold = 0.35f;
    c.pc_loss_weight = 0.05f;
    c.mtp_loss_weight = 0.20f;
    c.value_res_scale = 0.25f;
    return c;
}

FozenConfig fozen_nano_config(void) {
    FozenConfig c = fozen_default_config();
    c.vocab_size = 512;
    c.emb_rank = 0;
    c.d_model = 64;
    c.n_layers = 4;
    c.n_heads = 2;
    c.d_ff = 96;
    c.n_columns = 4;
    c.kwta_k = 2;
    c.window_size = 64;
    c.n_landmarks = 16;
    c.pc_rank = 4;
    c.mtp_rank = 32;
    c.use_swiglu = 0;
    c.use_qk_norm = 1;
    c.use_value_res = 1;
    return c;
}

void fozen_count_params_cfg(const FozenConfig* cfg, FozenParamStats* out) {
    if (!cfg || !out) return;
    const int64_t d = cfg->d_model;
    const int64_t ff = cfg->d_ff;
    const int64_t L = cfg->n_layers;
    const int64_t h = cfg->n_heads;
    const int64_t dh = d / h;
    const int64_t om_blk = std::max<int64_t>(1, cfg->omega_block);
    const int64_t ff_mats = cfg->use_swiglu ? 3 : 2;

    int64_t n_attn = 0;
    for (int l = 0; l < L; ++l) {
        if (cfg->attn_every > 0 && ((l + 1) % cfg->attn_every == 0)) n_attn++;
    }
    const int64_t n_lpss = L - n_attn;

    int64_t slow = 0;
    if (cfg->emb_rank > 0) {
        slow += static_cast<int64_t>(cfg->vocab_size) * cfg->emb_rank + d * cfg->emb_rank;
    } else {
        slow += static_cast<int64_t>(cfg->vocab_size) * d;
    }
    slow += 2 * d * cfg->mtp_rank;
    slow += d + d + 1;
    slow += L * (2 * d + 4 * d * d + ff_mats * d * ff + 2 * d * cfg->pc_rank);
    slow += n_lpss * 2 * (d * h + h);

    const int64_t synapses = L * (4 * d * d + ff_mats * d * ff);
    const int64_t ffn_om = (cfg->use_swiglu ? 2 : 1) * ((d * ff + om_blk - 1) / om_blk) + ((d * ff + om_blk - 1) / om_blk);
    const int64_t omega = L * (4 * ((d * d + om_blk - 1) / om_blk) + ffn_om);
    const int64_t working = n_lpss * h * dh * dh;
    const int64_t landmarks = n_attn * cfg->n_landmarks * (2 * d + 1);
    const int64_t homeo = L * (cfg->n_columns + 4 * d + (cfg->use_swiglu ? 2 * ff : ff) + d);

    out->slow_params = slow;
    out->plastic_synapses = synapses;
    out->omega_params = omega;
    out->working_state_params = working;
    out->landmark_params = landmarks;
    out->homeostatic_params = homeo;
    out->plastic_params = synapses + omega + working + landmarks + homeo;
    out->total_params = out->slow_params + out->plastic_params;
}

FozenModel* fozen_create(const FozenConfig* cfg, uint64_t seed) {
    FozenConfig c = cfg ? *cfg : fozen_default_config();
    auto* m = new FozenModel();
    m->impl.init(c, seed);
    return m;
}

void fozen_free(FozenModel* m) {
    delete m;
}

void fozen_get_config(const FozenModel* m, FozenConfig* out) {
    if (m && out) *out = m->impl.cfg;
}

void fozen_param_counts(const FozenModel* m, FozenParamStats* out) {
    if (m && out) fozen_count_params_cfg(&m->impl.cfg, out);
}

void fozen_reset_fast_state(FozenModel* m) {
    if (!m) return;
    for (auto& ly : m->impl.layers) ly.reset_fast_state();
}

void fozen_reset_all_plastic(FozenModel* m) {
    if (!m) return;
    for (auto& ly : m->impl.layers) ly.reset_plastic_all();
    m->impl.episodes.clear();
    m->impl.ep_write_idx = 0;
}

int32_t fozen_episodic_count(const FozenModel* m) {
    return m ? static_cast<int32_t>(m->impl.episodes.size()) : 0;
}

void fozen_quantize_fast(FozenModel* m, int enable) {
    if (!m) return;
    m->impl.fast_quant_enabled = (enable != 0);
    for (auto& ly : m->impl.layers) {
        if (enable) {
            ly.wq.quantize_slow();
            ly.wk.quantize_slow();
            ly.wv.quantize_slow();
            ly.wo.quantize_slow();
            ly.w_up.quantize_slow();
            if (ly.use_swiglu) ly.w_gate.quantize_slow();
            ly.w_down.quantize_slow();
        } else {
            std::vector<fozen::DualLinear*> dls = {&ly.wq, &ly.wk, &ly.wv, &ly.wo, &ly.w_up, &ly.w_down};
            if (ly.use_swiglu) dls.push_back(&ly.w_gate);
            for (fozen::DualLinear* dl : dls) dl->quant_valid = false;
        }
    }
}

static void run_layer_token(
    fozen::FozenModelImpl& impl,
    fozen::FozenLayer& ly,
    int layer_idx,
    bool read_only_ponder,
    bool plastic_update,
    float reward_signal,
    float& out_surprise,
    float& out_sparsity,
    float& out_delta_norm,
    float& out_landmark_writes
) {
    const auto& cfg = impl.cfg;
    const int d = cfg.d_model;
    const int nh = cfg.n_heads;
    const int dh = d / nh;

    float surprise = 0.0f;
    if (!read_only_ponder && ly.has_prev_pc) {
        float err_sq = 0.0f;
        for (int i = 0; i < d; ++i) {
            const float diff = impl.tok_h[static_cast<size_t>(i)] - ly.prev_pc_pred[static_cast<size_t>(i)];
            err_sq += diff * diff;
        }
        surprise = std::tanh(std::sqrt(err_sq / static_cast<float>(d)) * 0.5f);
    }
    if (!read_only_ponder) {
        ly.pc_down.forward_token(impl.tok_h.data(), impl.tok_pc_mid.data());
        for (int r = 0; r < cfg.pc_rank; ++r) {
            impl.tok_pc_mid[static_cast<size_t>(r)] = silu_f(impl.tok_pc_mid[static_cast<size_t>(r)]);
        }
        ly.pc_up.forward_token(impl.tok_pc_mid.data(), impl.tok_pc_pred.data());
        for (int i = 0; i < d; ++i) {
            ly.prev_pc_pred[static_cast<size_t>(i)] = impl.tok_h[static_cast<size_t>(i)] + impl.tok_pc_pred[static_cast<size_t>(i)];
        }
        ly.has_prev_pc = true;
    }

    fozen::rms_norm_fwd(1, d, impl.tok_h.data(), ly.norm1.data(), 1e-5f, impl.tok_n1.data(), nullptr);
    ly.wq.forward_token(impl.tok_n1.data(), cfg.plastic_alpha, impl.tok_q.data(), !read_only_ponder);

    if (!ly.is_attn) {
        ly.wk.forward_token(impl.tok_n1.data(), cfg.plastic_alpha, impl.tok_k.data(), !read_only_ponder);
        ly.wv.forward_token(impl.tok_n1.data(), cfg.plastic_alpha, impl.tok_v.data(), !read_only_ponder);

        if (cfg.use_value_res) {
            if (layer_idx == 0 && !read_only_ponder) {
                std::memcpy(impl.tok_v0.data(), impl.tok_v.data(), static_cast<size_t>(d) * sizeof(float));
            } else if (layer_idx > 0) {
                for (int i = 0; i < d; ++i) impl.tok_v[static_cast<size_t>(i)] += cfg.value_res_scale * impl.tok_v0[static_cast<size_t>(i)];
            }
        }

        float z_tau[32]{};
        float z_beta[32]{};
        ly.w_tau.forward_token(impl.tok_n1.data(), z_tau);
        ly.w_beta.forward_token(impl.tok_n1.data(), z_beta);

        for (int h = 0; h < nh; ++h) {
            float* qh = impl.tok_q.data() + h * dh;
            float* kh = impl.tok_k.data() + h * dh;
            float* vh = impl.tok_v.data() + h * dh;
            float* mh = impl.tok_mix.data() + h * dh;
            normalize_head_vec(dh, qh);
            normalize_head_vec(dh, kh);

            float* S = ly.lpss_state.data() + h * dh * dh;
            if (!read_only_ponder) {
                const float lam = sigmoid_f(z_tau[h]);
                const float beta = sigmoid_f(z_beta[h]);
                for (int r = 0; r < dh; ++r) {
                    float* srow = S + r * dh;
                    const float pred = fozen::vec_dot(dh, srow, kh);
                    const float delta = vh[r] - pred;
                    const float b_delta = beta * delta;
                    for (int c = 0; c < dh; ++c) {
                        srow[c] = lam * srow[c] + b_delta * kh[c];
                    }
                }
            }
            for (int r = 0; r < dh; ++r) {
                mh[r] = fozen::vec_dot(dh, S + r * dh, qh);
            }
        }
    } else {
        if (!read_only_ponder) {
            ly.wk.forward_token(impl.tok_n1.data(), cfg.plastic_alpha, impl.tok_k.data(), true);
            ly.wv.forward_token(impl.tok_n1.data(), cfg.plastic_alpha, impl.tok_v.data(), true);
            if (cfg.use_value_res && layer_idx > 0) {
                for (int i = 0; i < d; ++i) impl.tok_v[static_cast<size_t>(i)] += cfg.value_res_scale * impl.tok_v0[static_cast<size_t>(i)];
            }
            if (cfg.use_qk_norm) {
                qk_rms_norm_vec(nh, dh, impl.tok_q.data());
                qk_rms_norm_vec(nh, dh, impl.tok_k.data());
            }
            apply_rope_vec(nh, dh, ly.tok_step, impl.tok_k.data());
            apply_rope_vec(nh, dh, ly.tok_step, impl.tok_q.data());

            float* dst_k = ly.kv_k.data() + ly.kv_pos * d;
            float* dst_v = ly.kv_v.data() + ly.kv_pos * d;
            std::memcpy(dst_k, impl.tok_k.data(), static_cast<size_t>(d) * sizeof(float));
            std::memcpy(dst_v, impl.tok_v.data(), static_cast<size_t>(d) * sizeof(float));
            ly.kv_pos = (ly.kv_pos + 1) % ly.window_size;
            ly.kv_len = std::min(ly.kv_len + 1, ly.window_size);
            ly.tok_step++;

            if (surprise > cfg.landmark_threshold || reward_signal > 0.4f) {
                const float sal = std::max(surprise, reward_signal);
                int slot = -1;
                if (ly.lm_count < ly.n_landmarks) {
                    slot = ly.lm_count++;
                } else {
                    float min_sal = ly.lm_salience[0];
                    slot = 0;
                    for (int s = 1; s < ly.n_landmarks; ++s) {
                        if (ly.lm_salience[static_cast<size_t>(s)] < min_sal) {
                            min_sal = ly.lm_salience[static_cast<size_t>(s)];
                            slot = s;
                        }
                    }
                    if (sal < min_sal) slot = -1;
                }
                if (slot >= 0) {
                    std::memcpy(ly.lm_k.data() + slot * d, impl.tok_k.data(), static_cast<size_t>(d) * sizeof(float));
                    std::memcpy(ly.lm_v.data() + slot * d, impl.tok_v.data(), static_cast<size_t>(d) * sizeof(float));
                    ly.lm_salience[static_cast<size_t>(slot)] = sal;
                    out_landmark_writes += 1.0f;
                }
            }
        } else {
            if (cfg.use_qk_norm) {
                qk_rms_norm_vec(nh, dh, impl.tok_q.data());
            }
            apply_rope_vec(nh, dh, std::max(0, ly.tok_step - 1), impl.tok_q.data());
        }

        const int total_keys = ly.kv_len + ly.lm_count;
        const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));
        if (static_cast<int>(impl.tok_attn_scores.size()) < total_keys) {
            impl.tok_attn_scores.resize(static_cast<size_t>(total_keys));
        }
        float* scores = impl.tok_attn_scores.data();

        for (int h = 0; h < nh; ++h) {
            const float* qh = impl.tok_q.data() + h * dh;
            float* mh = impl.tok_mix.data() + h * dh;
            float max_s = -1e30f;

            for (int t = 0; t < ly.kv_len; ++t) {
                const int ring_idx = (ly.kv_pos - ly.kv_len + t + ly.window_size) % ly.window_size;
                const float* kh = ly.kv_k.data() + ring_idx * d + h * dh;
                const float s = fozen::vec_dot(dh, qh, kh) * inv_sqrt_dh;
                scores[t] = s;
                max_s = std::max(max_s, s);
            }
            for (int m_idx = 0; m_idx < ly.lm_count; ++m_idx) {
                const float* kh = ly.lm_k.data() + m_idx * d + h * dh;
                const float s = fozen::vec_dot(dh, qh, kh) * inv_sqrt_dh;
                scores[ly.kv_len + m_idx] = s;
                max_s = std::max(max_s, s);
            }

            float sum_exp = 0.0f;
            for (int t = 0; t < total_keys; ++t) {
                const float e = std::exp(scores[t] - max_s);
                scores[t] = e;
                sum_exp += e;
            }
            const float inv_sum = 1.0f / std::max(sum_exp, 1e-8f);
            std::memset(mh, 0, static_cast<size_t>(dh) * sizeof(float));

            for (int t = 0; t < ly.kv_len; ++t) {
                const float p = scores[t] * inv_sum;
                const int ring_idx = (ly.kv_pos - ly.kv_len + t + ly.window_size) % ly.window_size;
                const float* vh = ly.kv_v.data() + ring_idx * d + h * dh;
                for (int i = 0; i < dh; ++i) mh[i] += p * vh[i];
            }
            for (int m_idx = 0; m_idx < ly.lm_count; ++m_idx) {
                const float p = scores[ly.kv_len + m_idx] * inv_sum;
                const float* vh = ly.lm_v.data() + m_idx * d + h * dh;
                for (int i = 0; i < dh; ++i) mh[i] += p * vh[i];
            }
        }
    }

    ly.wo.forward_token(impl.tok_mix.data(), cfg.plastic_alpha, impl.tok_ff_out.data(), !read_only_ponder);
    const float res_scale = read_only_ponder ? 0.5f : 1.0f;
    for (int i = 0; i < d; ++i) impl.tok_h[static_cast<size_t>(i)] += res_scale * impl.tok_ff_out[static_cast<size_t>(i)];

    // k-WTA Sparse Cortical Column FFN (SwiGLU or legacy single-up)
    fozen::rms_norm_fwd(1, d, impl.tok_h.data(), ly.norm2.data(), 1e-5f, impl.tok_n2.data(), nullptr);
    ly.w_up.forward_token(impl.tok_n2.data(), cfg.plastic_alpha, impl.tok_ff_mid.data(), !read_only_ponder);
    if (ly.use_swiglu) {
        ly.w_gate.forward_token(impl.tok_n2.data(), cfg.plastic_alpha, impl.tok_ff_gate.data(), !read_only_ponder);
    }

    const int col_dim = cfg.d_ff / cfg.n_columns;
    std::pair<float, int> col_scores[64];
    for (int c = 0; c < cfg.n_columns; ++c) {
        float energy = 0.0f;
        const int off = c * col_dim;
        for (int j = 0; j < col_dim; ++j) {
            const float a = ly.use_swiglu
                ? (silu_f(impl.tok_ff_gate[static_cast<size_t>(off + j)]) * impl.tok_ff_mid[static_cast<size_t>(off + j)])
                : silu_f(impl.tok_ff_mid[static_cast<size_t>(off + j)]);
            impl.tok_ff_mid[static_cast<size_t>(off + j)] = a;
            energy += std::fabs(a);
        }
        energy = (energy / static_cast<float>(col_dim)) - ly.theta[static_cast<size_t>(c)];
        col_scores[c] = {energy, c};
        impl.tok_active_cols[static_cast<size_t>(c)] = 0;
    }
    std::sort(col_scores, col_scores + cfg.n_columns, [](const auto& a, const auto& b) { return a.first > b.first; });
    for (int r = 0; r < ly.kwta_k; ++r) {
        const int cid = col_scores[r].second;
        impl.tok_active_cols[static_cast<size_t>(cid)] = 1;
        if (!read_only_ponder && plastic_update) {
            ly.theta[static_cast<size_t>(cid)] += 0.002f;
        }
    }
    if (!read_only_ponder && plastic_update) {
        const float target_rate = static_cast<float>(ly.kwta_k) / static_cast<float>(cfg.n_columns);
        for (int c = 0; c < cfg.n_columns; ++c) {
            ly.theta[static_cast<size_t>(c)] -= 0.002f * target_rate;
            ly.theta[static_cast<size_t>(c)] = std::clamp(ly.theta[static_cast<size_t>(c)], -0.5f, 1.5f);
        }
    }

    for (int o = 0; o < d; ++o) {
        const float ag = cfg.plastic_alpha * ly.w_down.plastic_gain[static_cast<size_t>(o)];
        const float* ws_row = ly.w_down.w_slow.data() + o * cfg.d_ff;
        const float* wp_row = ly.w_down.w_plastic.data() + o * cfg.d_ff;
        float acc_s = 0.0f;
        float acc_p = 0.0f;
        for (int c = 0; c < cfg.n_columns; ++c) {
            if (!impl.tok_active_cols[static_cast<size_t>(c)]) continue;
            const int off = c * col_dim;
            acc_s += fozen::vec_dot(col_dim, ws_row + off, impl.tok_ff_mid.data() + off);
            acc_p += fozen::vec_dot(col_dim, wp_row + off, impl.tok_ff_mid.data() + off);
        }
        impl.tok_ff_out[static_cast<size_t>(o)] = acc_s + ag * acc_p;
    }

    if (!read_only_ponder) {
        for (int c = 0; c < cfg.n_columns; ++c) {
            if (!impl.tok_active_cols[static_cast<size_t>(c)]) {
                std::memset(impl.tok_ff_mid.data() + c * col_dim, 0, static_cast<size_t>(col_dim) * sizeof(float));
            }
        }
        std::memcpy(ly.w_down.last_x.data(), impl.tok_ff_mid.data(), static_cast<size_t>(cfg.d_ff) * sizeof(float));
        std::memcpy(ly.w_down.last_y.data(), impl.tok_ff_out.data(), static_cast<size_t>(d) * sizeof(float));
        ly.w_down.has_last_io = true;
    }

    for (int i = 0; i < d; ++i) impl.tok_h[static_cast<size_t>(i)] += res_scale * impl.tok_ff_out[static_cast<size_t>(i)];

    if (!read_only_ponder && plastic_update) {
        const float neuromod = std::clamp(surprise + 0.5f * reward_signal, -1.0f, 1.0f);
        if (std::fabs(neuromod) > 0.05f) {
            float dnorm = 0.0f;
            dnorm += ly.wq.live_plastic_update(neuromod, cfg.plastic_lr, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
            dnorm += ly.wv.live_plastic_update(neuromod, cfg.plastic_lr, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
            dnorm += ly.wo.live_plastic_update(neuromod, cfg.plastic_lr, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
            dnorm += ly.w_down.live_plastic_update(neuromod, cfg.plastic_lr, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
            out_delta_norm += dnorm;
        }
    }

    out_surprise += surprise;
    out_sparsity += 1.0f - (static_cast<float>(ly.kwta_k) / static_cast<float>(cfg.n_columns));
}

int fozen_forward_token(
    FozenModel* m,
    uint16_t token,
    float reward_signal,
    int plastic_update,
    float* out_logits,
    float* out_mtp_logits,
    FozenTelemetry* out_tel
) {
    if (!m || !out_logits) return -1;
    auto t0 = std::chrono::steady_clock::now();
    auto& impl = m->impl;
    const auto& cfg = impl.cfg;
    const int d = cfg.d_model;
    const int tid = static_cast<int>(token) % cfg.vocab_size;

    embed_lookup_token(impl, tid, impl.tok_h.data());

    float total_surprise = 0.0f;
    float total_sparsity = 0.0f;
    float total_delta = 0.0f;
    float total_lm_writes = 0.0f;
    float mid_surprise = 0.0f;
    float ponder_score = 0.0f;
    const int mid = cfg.n_layers / 2;

    for (int l = 0; l < cfg.n_layers; ++l) {
        run_layer_token(
            impl, impl.layers[static_cast<size_t>(l)], l,
            false, plastic_update != 0, reward_signal,
            total_surprise, total_sparsity, total_delta, total_lm_writes
        );
        if (l + 1 == mid) {
            mid_surprise = total_surprise / static_cast<float>(mid);
            impl.ponder_gate.forward_token(impl.tok_h.data(), impl.tok_ponder_logits.data());
            ponder_score = 0.5f * sigmoid_f(impl.tok_ponder_logits[0]) + 0.5f * mid_surprise;
        }
    }

    float ponder_passes = 0.0f;
    if (cfg.max_ponder > 0 && ponder_score > cfg.ponder_threshold) {
        for (int p = 0; p < cfg.max_ponder; ++p) {
            ponder_passes += 1.0f;
            for (int l = mid; l < cfg.n_layers; ++l) {
                float dummy_s = 0.0f, dummy_sp = 0.0f, dummy_d = 0.0f, dummy_lm = 0.0f;
                run_layer_token(
                    impl, impl.layers[static_cast<size_t>(l)], l,
                    true, false, 0.0f,
                    dummy_s, dummy_sp, dummy_d, dummy_lm
                );
            }
        }
    }

    fozen::rms_norm_fwd(1, d, impl.tok_h.data(), impl.final_norm.data(), 1e-5f, impl.tok_n1.data(), nullptr);
    project_logits_token(impl, impl.tok_n1.data(), out_logits);

    if (out_mtp_logits) {
        impl.mtp_down.forward_token(impl.tok_n1.data(), impl.tok_mtp_mid.data());
        for (int r = 0; r < cfg.mtp_rank; ++r) {
            impl.tok_mtp_mid[static_cast<size_t>(r)] = silu_f(impl.tok_mtp_mid[static_cast<size_t>(r)]);
        }
        impl.mtp_up.forward_token(impl.tok_mtp_mid.data(), impl.tok_mtp_h.data());
        for (int i = 0; i < d; ++i) impl.tok_mtp_h[static_cast<size_t>(i)] += impl.tok_n1[static_cast<size_t>(i)];
        project_logits_token(impl, impl.tok_mtp_h.data(), out_mtp_logits);
    }

    if (out_tel) {
        auto t1 = std::chrono::steady_clock::now();
        out_tel->surprise = total_surprise / static_cast<float>(cfg.n_layers);
        out_tel->ponder_steps = ponder_passes;
        out_tel->active_sparsity = total_sparsity / static_cast<float>(cfg.n_layers);
        out_tel->plastic_delta_norm = total_delta;
        out_tel->landmark_writes = total_lm_writes;
        out_tel->elapsed_ms = std::chrono::duration<float, std::milli>(t1 - t0).count();
    }
    return 0;
}

int fozen_apply_reward(FozenModel* m, float reward) {
    if (!m) return -1;
    const auto& cfg = m->impl.cfg;
    for (auto& ly : m->impl.layers) {
        ly.wq.live_plastic_update(reward, cfg.plastic_lr * 2.0f, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
        ly.wv.live_plastic_update(reward, cfg.plastic_lr * 2.0f, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
        ly.wo.live_plastic_update(reward, cfg.plastic_lr * 2.0f, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
        ly.w_down.live_plastic_update(reward, cfg.plastic_lr * 2.0f, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
    }
    return 0;
}

int fozen_generate_ex(
    FozenModel* m,
    const uint16_t* prompt,
    int prompt_len,
    int max_new,
    float temperature,
    int top_k,
    float min_p,
    float rep_penalty,
    int rep_window,
    int plastic_online,
    const uint16_t* stop_tokens,
    int n_stop_tokens,
    uint16_t* out_tokens,
    int* out_len,
    FozenTelemetry* out_avg_tel
) {
    if (!m || !prompt || prompt_len <= 0 || !out_tokens || !out_len) return -1;
    const int V = m->impl.cfg.vocab_size;
    std::vector<float> logits(static_cast<size_t>(V));
    std::vector<uint16_t> recent;
    const int rw = std::max(0, rep_window);

    FozenTelemetry tel_sum{};
    int steps = 0;

    for (int i = 0; i < prompt_len; ++i) {
        FozenTelemetry tel{};
        fozen_forward_token(m, prompt[i], 0.0f, plastic_online, logits.data(), nullptr, &tel);
        if (rw > 0) {
            recent.push_back(prompt[i]);
            if (static_cast<int>(recent.size()) > rw) recent.erase(recent.begin());
        }
        tel_sum.surprise += tel.surprise;
        tel_sum.ponder_steps += tel.ponder_steps;
        tel_sum.active_sparsity += tel.active_sparsity;
        tel_sum.plastic_delta_norm += tel.plastic_delta_norm;
        tel_sum.landmark_writes += tel.landmark_writes;
        tel_sum.elapsed_ms += tel.elapsed_ms;
        steps++;
    }

    if (plastic_online && tel_sum.surprise / std::max(1, steps) > m->impl.cfg.landmark_threshold * 0.8f) {
        m->impl.record_episode(prompt, prompt_len, tel_sum.surprise / std::max(1, steps));
    }

    uint64_t rng = 0x123456789ABCDEFULL ^ (m->impl.step_count + static_cast<uint64_t>(prompt_len));
    int gen_count = 0;
    for (int g = 0; g < max_new; ++g) {
        const int next_tok = sample_token_ex(logits.data(), V, temperature, top_k, min_p, rep_penalty, recent, rng);
        const uint16_t tok_u16 = static_cast<uint16_t>(next_tok);
        out_tokens[gen_count++] = tok_u16;

        bool hit_stop = false;
        for (int s = 0; s < n_stop_tokens; ++s) {
            if (stop_tokens && stop_tokens[s] == tok_u16) { hit_stop = true; break; }
        }
        if (hit_stop) break;

        if (rw > 0) {
            recent.push_back(tok_u16);
            if (static_cast<int>(recent.size()) > rw) recent.erase(recent.begin());
        }

        FozenTelemetry tel{};
        fozen_forward_token(m, tok_u16, 0.0f, plastic_online, logits.data(), nullptr, &tel);
        tel_sum.surprise += tel.surprise;
        tel_sum.ponder_steps += tel.ponder_steps;
        tel_sum.active_sparsity += tel.active_sparsity;
        tel_sum.plastic_delta_norm += tel.plastic_delta_norm;
        tel_sum.landmark_writes += tel.landmark_writes;
        tel_sum.elapsed_ms += tel.elapsed_ms;
        steps++;
    }
    *out_len = gen_count;
    if (out_avg_tel && steps > 0) {
        out_avg_tel->surprise = tel_sum.surprise / static_cast<float>(steps);
        out_avg_tel->ponder_steps = tel_sum.ponder_steps / static_cast<float>(steps);
        out_avg_tel->active_sparsity = tel_sum.active_sparsity / static_cast<float>(steps);
        out_avg_tel->plastic_delta_norm = tel_sum.plastic_delta_norm;
        out_avg_tel->landmark_writes = tel_sum.landmark_writes;
        out_avg_tel->elapsed_ms = tel_sum.elapsed_ms;
    }
    return 0;
}

int fozen_generate(
    FozenModel* m,
    const uint16_t* prompt,
    int prompt_len,
    int max_new,
    float temperature,
    int top_k,
    int plastic_online,
    uint16_t eos_id,
    uint16_t* out_tokens,
    int* out_len,
    FozenTelemetry* out_avg_tel
) {
    return fozen_generate_ex(
        m, prompt, prompt_len, max_new, temperature, top_k,
        0.06f, 1.12f, 32, plastic_online, &eos_id, 1,
        out_tokens, out_len, out_avg_tel
    );
}

int fozen_score_sequence(
    FozenModel* m,
    const uint16_t* tokens,
    int seq_len,
    float* out_avg_nll,
    float* out_total_logprob
) {
    if (!m || !tokens || seq_len < 2) return -1;
    std::vector<int32_t> tgt(static_cast<size_t>(seq_len - 1));
    for (int i = 0; i < seq_len - 1; ++i) {
        tgt[static_cast<size_t>(i)] = static_cast<int32_t>(tokens[i + 1]);
    }
    FozenTrainStats st{};
    int rc = fozen_eval_batch(m, tokens, tgt.data(), 1, seq_len - 1, 0, &st);
    if (rc != 0) return rc;
    if (out_avg_nll) *out_avg_nll = st.lm_loss;
    if (out_total_logprob) *out_total_logprob = -st.lm_loss * static_cast<float>(seq_len - 1);
    return 0;
}

int fozen_debug_layer_stats(
    const FozenModel* m,
    float* out_slow_norm,
    float* out_plastic_norm,
    float* out_omega_mean,
    float* out_state_norm
) {
    if (!m) return -1;
    double sn = 0.0, pn = 0.0, om = 0.0, st = 0.0;
    size_t om_cnt = 0;
    for (const auto& ly : m->impl.layers) {
        std::vector<const fozen::DualLinear*> dls = {&ly.wq, &ly.wk, &ly.wv, &ly.wo, &ly.w_up, &ly.w_down};
        if (ly.use_swiglu) dls.push_back(&ly.w_gate);
        for (const fozen::DualLinear* dl : dls) {
            for (float v : dl->w_slow) sn += static_cast<double>(v) * v;
            for (float v : dl->w_plastic) pn += static_cast<double>(v) * v;
            for (float v : dl->omega) { om += static_cast<double>(v); om_cnt++; }
        }
        for (float v : ly.lpss_state) st += static_cast<double>(v) * v;
    }
    if (out_slow_norm) *out_slow_norm = static_cast<float>(std::sqrt(sn));
    if (out_plastic_norm) *out_plastic_norm = static_cast<float>(std::sqrt(pn));
    if (out_omega_mean) *out_omega_mean = om_cnt ? static_cast<float>(om / static_cast<double>(om_cnt)) : 0.0f;
    if (out_state_norm) *out_state_norm = static_cast<float>(std::sqrt(st));
    return 0;
}

} // extern "C"
