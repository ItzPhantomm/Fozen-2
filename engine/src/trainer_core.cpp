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

static inline float silu_grad_f(float x) {
    const float s = sigmoid_f(x);
    return s * (1.0f + x * (1.0f - s));
}

struct LayerCache {
    std::vector<float> h_in;
    std::vector<float> n1, inv_rms1;
    std::vector<float> q, k, v, mix, h_mid;
    std::vector<float> n2, inv_rms2;
    std::vector<float> ff_pre, ff_gate_pre, ff_gate_silu, ff_act;
    std::vector<uint8_t> ff_mask; // [N, n_columns]

    // LPSS caches
    std::vector<float> q_norm, k_norm, q_inv, k_inv;
    std::vector<float> z_tau, z_beta, lam, beta;
    std::vector<float> S_hist;     // [B, T+1, nh, dh, dh]
    std::vector<float> delta_hist; // [B, T, nh, dh]

    // Attention caches
    std::vector<float> q_qk, k_qk, q_qk_inv, k_qk_inv;
    std::vector<float> q_rope, k_rope;
    std::vector<float> attn_probs; // [B, nh, T, T]

    // Predictive coding caches
    std::vector<float> pc_mid_pre, pc_mid_act, pc_pred;

    // Effective weights materialized for this batch
    std::vector<float> w_q, w_k, w_v, w_o, w_up, w_gate, w_down;
};

static void apply_rope_seq(int B, int T, int nh, int dh, float* tensor) {
    const int d = nh * dh;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            float* row = tensor + (b * T + t) * d;
            for (int h = 0; h < nh; ++h) {
                float* vh = row + h * dh;
                for (int i = 0; i + 1 < dh; i += 2) {
                    const float freq = std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(dh));
                    const float ang = static_cast<float>(t) * freq;
                    const float c = std::cos(ang);
                    const float s = std::sin(ang);
                    const float x0 = vh[i], x1 = vh[i + 1];
                    vh[i] = x0 * c - x1 * s;
                    vh[i + 1] = x0 * s + x1 * c;
                }
            }
        }
    }
}

static void apply_rope_bwd_seq(int B, int T, int nh, int dh, float* d_tensor) {
    const int d = nh * dh;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t < T; ++t) {
            float* row = d_tensor + (b * T + t) * d;
            for (int h = 0; h < nh; ++h) {
                float* vh = row + h * dh;
                for (int i = 0; i + 1 < dh; i += 2) {
                    const float freq = std::pow(10000.0f, -static_cast<float>(i) / static_cast<float>(dh));
                    const float ang = static_cast<float>(t) * freq;
                    const float c = std::cos(ang);
                    const float s = std::sin(ang);
                    const float g0 = vh[i], g1 = vh[i + 1];
                    vh[i] = g0 * c + g1 * s;
                    vh[i + 1] = -g0 * s + g1 * c;
                }
            }
        }
    }
}

static void qk_norm_seq_fwd(int N, int nh, int dh, const float* in, float* out, float* inv_out) {
    const int d = nh * dh;
    const float inv_dh = 1.0f / static_cast<float>(dh);
    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < nh; ++h) {
            const float* src = in + n * d + h * dh;
            float* dst = out + n * d + h * dh;
            const float inv = 1.0f / std::sqrt(fozen::vec_norm_sq(dh, src) * inv_dh + 1e-5f);
            inv_out[static_cast<size_t>(n * nh + h)] = inv;
            for (int i = 0; i < dh; ++i) dst[i] = src[i] * inv;
        }
    }
}

static void qk_norm_seq_bwd(int N, int nh, int dh, const float* x, const float* inv_rms, float* dy_inout) {
    const int d = nh * dh;
    const float inv_dh = 1.0f / static_cast<float>(dh);
    for (int n = 0; n < N; ++n) {
        for (int h = 0; h < nh; ++h) {
            const float* xr = x + n * d + h * dh;
            float* dyr = dy_inout + n * d + h * dh;
            const float inv = inv_rms[static_cast<size_t>(n * nh + h)];
            const float coeff = fozen::vec_dot(dh, dyr, xr) * inv * inv * inv * inv_dh;
            for (int i = 0; i < dh; ++i) {
                dyr[i] = dyr[i] * inv - xr[i] * coeff;
            }
        }
    }
}

static double accumulate_grad_sq(const std::vector<float>& g) {
    double s = 0.0;
    for (float v : g) s += static_cast<double>(v) * v;
    return s;
}

static void scale_grad_vec(std::vector<float>& g, float scale) {
    for (float& v : g) v *= scale;
}

static void update_plain_adamw(
    fozen::PlainLinear& pl,
    float lr, float b1, float b2, float eps, float wd, float bc1, float bc2
) {
    fozen::adamw_step(
        static_cast<int64_t>(pl.w.size()),
        pl.w.data(), pl.gw.data(), pl.mw.data(), pl.vw.data(),
        lr, b1, b2, eps, wd, bc1, bc2, nullptr, 0, 0.0f
    );
    if (pl.has_bias) {
        fozen::adamw_step(
            static_cast<int64_t>(pl.b.size()),
            pl.b.data(), pl.gb.data(), pl.mb.data(), pl.vb.data(),
            lr, b1, b2, eps, 0.0f, bc1, bc2, nullptr, 0, 0.0f
        );
    }
}

static void update_dual_adamw(
    fozen::DualLinear& dl,
    bool update_slow,
    bool update_plastic,
    float lr_slow,
    float lr_plastic,
    float b1, float b2, float eps, float wd, float bc1, float bc2,
    float omega_beta,
    bool shield_slow
) {
    if (update_slow) {
        fozen::adamw_step(
            static_cast<int64_t>(dl.w_slow.size()),
            dl.w_slow.data(), dl.g_slow.data(), dl.m_slow.data(), dl.v_slow.data(),
            lr_slow, b1, b2, eps, wd, bc1, bc2,
            shield_slow ? dl.omega.data() : nullptr,
            dl.omega_block,
            shield_slow ? omega_beta : 0.0f
        );
        dl.quant_valid = false;
    }
    if (update_plastic) {
        fozen::adamw_step(
            static_cast<int64_t>(dl.w_plastic.size()),
            dl.w_plastic.data(), dl.g_plastic.data(), dl.m_plastic.data(), dl.v_plastic.data(),
            lr_plastic, b1, b2, eps, wd * 0.5f, bc1, bc2,
            dl.omega.data(),
            dl.omega_block,
            omega_beta
        );
        fozen::adamw_step(
            static_cast<int64_t>(dl.plastic_gain.size()),
            dl.plastic_gain.data(), dl.g_pgain.data(), dl.m_pgain.data(), dl.v_pgain.data(),
            lr_plastic * 0.5f, b1, b2, eps, 0.0f, bc1, bc2,
            nullptr, 0, 0.0f
        );
    }
}

static int run_batch_fwd_bwd(
    fozen::FozenModelImpl& impl,
    const uint16_t* input_ids,
    const int32_t* target_ids,
    int B,
    int T,
    bool compute_grads,
    int mode,
    int reset_state_per_seq,
    int update_plastic_live,
    int record_episodes,
    FozenTrainStats* out_stats
) {
    const auto& cfg = impl.cfg;
    const int N = B * T;
    const int d = cfg.d_model;
    const int ed = impl.eff_emb_dim();
    const int nh = cfg.n_heads;
    const int dh = d / nh;
    const int ff = cfg.d_ff;
    const int V = cfg.vocab_size;
    const int col_dim = ff / cfg.n_columns;

    const bool grad_slow = compute_grads && (mode != FOZEN_MODE_FINETUNE_PLASTIC);
    const bool grad_plastic = compute_grads && (mode != FOZEN_MODE_PRETRAIN);

    if (compute_grads) {
        impl.ensure_optim();
        impl.zero_grads();
    }

    int64_t valid_lm = 0;
    for (int i = 0; i < N; ++i) {
        if (target_ids[i] >= 0 && target_ids[i] < V) valid_lm++;
    }
    if (valid_lm == 0) return -2;

    int64_t valid_mtp = 0;
    for (int b = 0; b < B; ++b) {
        for (int t = 0; t + 1 < T; ++t) {
            const int32_t tgt2 = target_ids[b * T + t + 1];
            if (tgt2 >= 0 && tgt2 < V) valid_mtp++;
        }
    }

    int64_t valid_pc = 0;
    for (int b = 0; b < B; ++b) {
        for (int t = 1; t < T; ++t) {
            if (target_ids[b * T + t - 1] >= 0) valid_pc++;
        }
    }

    static thread_local std::vector<LayerCache> tl_caches;
    if (tl_caches.size() != static_cast<size_t>(cfg.n_layers)) {
        tl_caches.resize(static_cast<size_t>(cfg.n_layers));
    }
    auto& caches = tl_caches;

    std::vector<float> h(static_cast<size_t>(N * d));
    std::vector<float> emb_gathered;
    if (cfg.emb_rank > 0) {
        emb_gathered.resize(static_cast<size_t>(N * ed));
        for (int i = 0; i < N; ++i) {
            const int tid = static_cast<int>(input_ids[i]) % V;
            std::memcpy(emb_gathered.data() + i * ed, impl.emb_table.data() + tid * ed, static_cast<size_t>(ed) * sizeof(float));
        }
        fozen::gemm_nt(N, d, ed, 1.0f, emb_gathered.data(), ed, impl.emb_proj.data(), ed, 0.0f, h.data(), d);
    } else {
        for (int i = 0; i < N; ++i) {
            const int tid = static_cast<int>(input_ids[i]) % V;
            std::memcpy(h.data() + i * d, impl.emb_table.data() + tid * d, static_cast<size_t>(d) * sizeof(float));
        }
    }

    double sum_pc_loss = 0.0;
    double sum_surprise = 0.0;
    std::vector<float> seq_surprise(static_cast<size_t>(B), 0.0f);
    std::vector<float> v0;
    if (cfg.use_value_res) v0.resize(static_cast<size_t>(N * d));

    // ================= FORWARD PASS =================
    for (int l = 0; l < cfg.n_layers; ++l) {
        auto& ly = impl.layers[static_cast<size_t>(l)];
        auto& lc = caches[static_cast<size_t>(l)];

        lc.h_in = h;
        lc.n1.resize(static_cast<size_t>(N * d));
        lc.inv_rms1.resize(static_cast<size_t>(N));
        lc.q.resize(static_cast<size_t>(N * d));
        lc.k.resize(static_cast<size_t>(N * d));
        lc.v.resize(static_cast<size_t>(N * d));
        lc.mix.resize(static_cast<size_t>(N * d));

        lc.pc_mid_pre.resize(static_cast<size_t>(N * cfg.pc_rank));
        lc.pc_mid_act.resize(static_cast<size_t>(N * cfg.pc_rank));
        lc.pc_pred.resize(static_cast<size_t>(N * d));
        ly.pc_down.forward_batch(N, lc.h_in.data(), lc.pc_mid_pre.data());
        for (size_t i = 0; i < lc.pc_mid_pre.size(); ++i) lc.pc_mid_act[i] = silu_f(lc.pc_mid_pre[i]);
        ly.pc_up.forward_batch(N, lc.pc_mid_act.data(), lc.pc_pred.data());
        for (size_t i = 0; i < lc.pc_pred.size(); ++i) lc.pc_pred[i] += lc.h_in[i];

        if (valid_pc > 0) {
            for (int b = 0; b < B; ++b) {
                for (int t = 1; t < T; ++t) {
                    if (target_ids[b * T + t - 1] < 0) continue;
                    const float* target_h = lc.h_in.data() + (b * T + t) * d;
                    const float* pred_h = lc.pc_pred.data() + (b * T + t - 1) * d;
                    double err_sq = 0.0;
                    for (int i = 0; i < d; ++i) {
                        const double diff = static_cast<double>(target_h[i] - pred_h[i]);
                        err_sq += diff * diff;
                    }
                    const double mse = err_sq / static_cast<double>(d);
                    sum_pc_loss += 0.5 * mse;
                    const float s_val = std::tanh(std::sqrt(static_cast<float>(mse)) * 0.5f);
                    sum_surprise += s_val;
                    seq_surprise[static_cast<size_t>(b)] += s_val;
                }
            }
        }

        fozen::rms_norm_fwd(N, d, lc.h_in.data(), ly.norm1.data(), 1e-5f, lc.n1.data(), lc.inv_rms1.data());
        ly.wq.forward_batch(N, lc.n1.data(), cfg.plastic_alpha, lc.q.data(), lc.w_q);
        ly.wk.forward_batch(N, lc.n1.data(), cfg.plastic_alpha, lc.k.data(), lc.w_k);
        ly.wv.forward_batch(N, lc.n1.data(), cfg.plastic_alpha, lc.v.data(), lc.w_v);

        if (cfg.use_value_res) {
            if (l == 0) {
                std::memcpy(v0.data(), lc.v.data(), static_cast<size_t>(N * d) * sizeof(float));
            } else {
                for (size_t i = 0; i < lc.v.size(); ++i) lc.v[i] += cfg.value_res_scale * v0[i];
            }
        }

        if (!ly.is_attn) {
            lc.q_norm.resize(static_cast<size_t>(N * d));
            lc.k_norm.resize(static_cast<size_t>(N * d));
            lc.q_inv.resize(static_cast<size_t>(N * nh));
            lc.k_inv.resize(static_cast<size_t>(N * nh));
            lc.z_tau.resize(static_cast<size_t>(N * nh));
            lc.z_beta.resize(static_cast<size_t>(N * nh));
            lc.lam.resize(static_cast<size_t>(N * nh));
            lc.beta.resize(static_cast<size_t>(N * nh));

            ly.w_tau.forward_batch(N, lc.n1.data(), lc.z_tau.data());
            ly.w_beta.forward_batch(N, lc.n1.data(), lc.z_beta.data());

            for (int n = 0; n < N; ++n) {
                for (int head = 0; head < nh; ++head) {
                    const int idx = n * nh + head;
                    lc.lam[static_cast<size_t>(idx)] = sigmoid_f(lc.z_tau[static_cast<size_t>(idx)]);
                    lc.beta[static_cast<size_t>(idx)] = sigmoid_f(lc.z_beta[static_cast<size_t>(idx)]);

                    const float* qin = lc.q.data() + n * d + head * dh;
                    const float* kin = lc.k.data() + n * d + head * dh;
                    float* qout = lc.q_norm.data() + n * d + head * dh;
                    float* kout = lc.k_norm.data() + n * d + head * dh;

                    const float qinv = 1.0f / std::sqrt(fozen::vec_norm_sq(dh, qin) + 1e-6f);
                    const float kinv = 1.0f / std::sqrt(fozen::vec_norm_sq(dh, kin) + 1e-6f);
                    lc.q_inv[static_cast<size_t>(idx)] = qinv;
                    lc.k_inv[static_cast<size_t>(idx)] = kinv;
                    for (int i = 0; i < dh; ++i) {
                        qout[i] = qin[i] * qinv;
                        kout[i] = kin[i] * kinv;
                    }
                }
            }

            const size_t s_stride = static_cast<size_t>(nh * dh * dh);
            const size_t s_hist_need = static_cast<size_t>(B * (T + 1)) * s_stride;
            if (lc.S_hist.size() < s_hist_need) lc.S_hist.resize(s_hist_need);
            lc.delta_hist.resize(static_cast<size_t>(B * T * nh * dh));

            for (int b = 0; b < B; ++b) {
                float* s0 = lc.S_hist.data() + static_cast<size_t>(b * (T + 1)) * s_stride;
                if (!reset_state_per_seq && B == 1) {
                    std::memcpy(s0, ly.lpss_state.data(), s_stride * sizeof(float));
                } else {
                    std::memset(s0, 0, s_stride * sizeof(float));
                }
            }

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (B * nh >= 8)
#endif
            for (int b = 0; b < B; ++b) {
                for (int head = 0; head < nh; ++head) {
                    for (int t = 0; t < T; ++t) {
                        const int tok_idx = b * T + t;
                        const float* S_prev = lc.S_hist.data() + (b * (T + 1) + t) * s_stride + head * dh * dh;
                        float* S_curr = lc.S_hist.data() + (b * (T + 1) + t + 1) * s_stride + head * dh * dh;

                        const float* kh = lc.k_norm.data() + tok_idx * d + head * dh;
                        const float* qh = lc.q_norm.data() + tok_idx * d + head * dh;
                        const float* vh = lc.v.data() + tok_idx * d + head * dh;
                        float* deltah = lc.delta_hist.data() + (tok_idx * nh + head) * dh;
                        float* mh = lc.mix.data() + tok_idx * d + head * dh;

                        const float lam_v = lc.lam[static_cast<size_t>(tok_idx * nh + head)];
                        const float beta_v = lc.beta[static_cast<size_t>(tok_idx * nh + head)];

                        for (int r = 0; r < dh; ++r) {
                            const float* sp_row = S_prev + r * dh;
                            float* sc_row = S_curr + r * dh;
                            const float pred = fozen::vec_dot(dh, sp_row, kh);
                            const float dv = vh[r] - pred;
                            deltah[r] = dv;
                            const float b_dv = beta_v * dv;
                            int c = 0;
                            float sum_q = 0.0f;
#if defined(__aarch64__) || defined(_M_ARM64)
                            const float32x4_t vlam = vdupq_n_f32(lam_v);
                            const float32x4_t vbdv = vdupq_n_f32(b_dv);
                            float32x4_t vqacc = vdupq_n_f32(0.0f);
                            for (; c + 4 <= dh; c += 4) {
                                const float32x4_t vsp = vld1q_f32(sp_row + c);
                                const float32x4_t vkh = vld1q_f32(kh + c);
                                const float32x4_t vqh = vld1q_f32(qh + c);
                                const float32x4_t vsc = vfmaq_f32(vmulq_f32(vlam, vsp), vbdv, vkh);
                                vst1q_f32(sc_row + c, vsc);
                                vqacc = vfmaq_f32(vqacc, vsc, vqh);
                            }
                            sum_q = vaddvq_f32(vqacc);
#endif
                            for (; c < dh; ++c) {
                                const float vsc = lam_v * sp_row[c] + b_dv * kh[c];
                                sc_row[c] = vsc;
                                sum_q += vsc * qh[c];
                            }
                            mh[r] = sum_q;
                        }
                    }
                }
            }

            if (!reset_state_per_seq && B == 1) {
                std::memcpy(
                    ly.lpss_state.data(),
                    lc.S_hist.data() + static_cast<size_t>(T) * s_stride,
                    s_stride * sizeof(float)
                );
            }
        } else {
            if (cfg.use_qk_norm) {
                lc.q_qk.resize(static_cast<size_t>(N * d));
                lc.k_qk.resize(static_cast<size_t>(N * d));
                lc.q_qk_inv.resize(static_cast<size_t>(N * nh));
                lc.k_qk_inv.resize(static_cast<size_t>(N * nh));
                qk_norm_seq_fwd(N, nh, dh, lc.q.data(), lc.q_qk.data(), lc.q_qk_inv.data());
                qk_norm_seq_fwd(N, nh, dh, lc.k.data(), lc.k_qk.data(), lc.k_qk_inv.data());
                lc.q_rope = lc.q_qk;
                lc.k_rope = lc.k_qk;
            } else {
                lc.q_rope = lc.q;
                lc.k_rope = lc.k;
            }
            apply_rope_seq(B, T, nh, dh, lc.q_rope.data());
            apply_rope_seq(B, T, nh, dh, lc.k_rope.data());
            lc.attn_probs.assign(static_cast<size_t>(B * nh * T * T), 0.0f);
            const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));
            const int win = cfg.window_size;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (B * nh >= 8)
#endif
            for (int b = 0; b < B; ++b) {
                for (int head = 0; head < nh; ++head) {
                    std::vector<float> scores(static_cast<size_t>(T));
                    for (int t = 0; t < T; ++t) {
                        const float* qh = lc.q_rope.data() + (b * T + t) * d + head * dh;
                        const int s_start = std::max(0, t - win + 1);
                        float max_s = -1e30f;
                        for (int s = s_start; s <= t; ++s) {
                            const float* kh = lc.k_rope.data() + (b * T + s) * d + head * dh;
                            const float sc = fozen::vec_dot(dh, qh, kh) * inv_sqrt_dh;
                            scores[static_cast<size_t>(s)] = sc;
                            max_s = std::max(max_s, sc);
                        }
                        float sum_e = 0.0f;
                        float* p_row = lc.attn_probs.data() + ((b * nh + head) * T + t) * T;
                        for (int s = s_start; s <= t; ++s) {
                            const float e = std::exp(scores[static_cast<size_t>(s)] - max_s);
                            p_row[s] = e;
                            sum_e += e;
                        }
                        const float inv_e = 1.0f / std::max(sum_e, 1e-8f);
                        float* mh = lc.mix.data() + (b * T + t) * d + head * dh;
                        std::memset(mh, 0, static_cast<size_t>(dh) * sizeof(float));
                        for (int s = s_start; s <= t; ++s) {
                            const float p = p_row[s] * inv_e;
                            p_row[s] = p;
                            const float* vh = lc.v.data() + (b * T + s) * d + head * dh;
                            for (int i = 0; i < dh; ++i) mh[i] += p * vh[i];
                        }
                    }
                }
            }
        }

        std::vector<float> o_out(static_cast<size_t>(N * d));
        ly.wo.forward_batch(N, lc.mix.data(), cfg.plastic_alpha, o_out.data(), lc.w_o);
        lc.h_mid.resize(static_cast<size_t>(N * d));
        for (size_t i = 0; i < h.size(); ++i) lc.h_mid[i] = lc.h_in[i] + o_out[i];

        // k-WTA Sparse Cortical FFN (SwiGLU or legacy single-up)
        lc.n2.resize(static_cast<size_t>(N * d));
        lc.inv_rms2.resize(static_cast<size_t>(N));
        fozen::rms_norm_fwd(N, d, lc.h_mid.data(), ly.norm2.data(), 1e-5f, lc.n2.data(), lc.inv_rms2.data());

        lc.ff_pre.resize(static_cast<size_t>(N * ff));
        lc.ff_act.resize(static_cast<size_t>(N * ff));
        lc.ff_mask.assign(static_cast<size_t>(N * cfg.n_columns), 0);
        ly.w_up.forward_batch(N, lc.n2.data(), cfg.plastic_alpha, lc.ff_pre.data(), lc.w_up);
        if (ly.use_swiglu) {
            lc.ff_gate_pre.resize(static_cast<size_t>(N * ff));
            lc.ff_gate_silu.resize(static_cast<size_t>(N * ff));
            ly.w_gate.forward_batch(N, lc.n2.data(), cfg.plastic_alpha, lc.ff_gate_pre.data(), lc.w_gate);
        }

        for (int n = 0; n < N; ++n) {
            float* pre = lc.ff_pre.data() + n * ff;
            float* act = lc.ff_act.data() + n * ff;
            float* gpre = ly.use_swiglu ? (lc.ff_gate_pre.data() + n * ff) : nullptr;
            float* gsilu = ly.use_swiglu ? (lc.ff_gate_silu.data() + n * ff) : nullptr;
            uint8_t* mask = lc.ff_mask.data() + n * cfg.n_columns;
            std::pair<float, int> cscores[64];

            for (int c = 0; c < cfg.n_columns; ++c) {
                float energy = 0.0f;
                const int off = c * col_dim;
                for (int j = 0; j < col_dim; ++j) {
                    float a = 0.0f;
                    if (ly.use_swiglu) {
                        const float gs = silu_f(gpre[off + j]);
                        gsilu[off + j] = gs;
                        a = gs * pre[off + j];
                    } else {
                        a = silu_f(pre[off + j]);
                    }
                    act[off + j] = a;
                    energy += std::fabs(a);
                }
                cscores[c] = {(energy / static_cast<float>(col_dim)) - ly.theta[static_cast<size_t>(c)], c};
            }
            std::sort(cscores, cscores + cfg.n_columns, [](const auto& a, const auto& b) { return a.first > b.first; });
            for (int r = 0; r < ly.kwta_k; ++r) mask[cscores[r].second] = 1;
            for (int c = 0; c < cfg.n_columns; ++c) {
                if (!mask[c]) std::memset(act + c * col_dim, 0, static_cast<size_t>(col_dim) * sizeof(float));
            }
        }

        std::vector<float> ff_out(static_cast<size_t>(N * d));
        ly.w_down.forward_batch(N, lc.ff_act.data(), cfg.plastic_alpha, ff_out.data(), lc.w_down);
        for (size_t i = 0; i < h.size(); ++i) h[i] = lc.h_mid[i] + ff_out[i];
    }

    // Final RMSNorm + Tied LM Head + MTP-2 Head
    std::vector<float> h_fnorm(static_cast<size_t>(N * d));
    std::vector<float> inv_rms_final(static_cast<size_t>(N));
    fozen::rms_norm_fwd(N, d, h.data(), impl.final_norm.data(), 1e-5f, h_fnorm.data(), inv_rms_final.data());

    std::vector<float> u_lm;
    std::vector<float> logits(static_cast<size_t>(N * V));
    if (cfg.emb_rank > 0) {
        u_lm.resize(static_cast<size_t>(N * ed));
        fozen::gemm_nn(N, ed, d, 1.0f, h_fnorm.data(), d, impl.emb_proj.data(), ed, 0.0f, u_lm.data(), ed);
        fozen::gemm_nt(N, V, ed, 1.0f, u_lm.data(), ed, impl.emb_table.data(), ed, 0.0f, logits.data(), V);
    } else {
        fozen::gemm_nt(N, V, d, 1.0f, h_fnorm.data(), d, impl.emb_table.data(), d, 0.0f, logits.data(), V);
    }

    double sum_lm_loss = 0.0;
    int64_t correct_tokens = 0;
    std::vector<float> d_logits(static_cast<size_t>(N * V), 0.0f);
    const float inv_valid_lm = 1.0f / static_cast<float>(valid_lm);

    for (int n = 0; n < N; ++n) {
        const int32_t tgt = target_ids[n];
        if (tgt < 0 || tgt >= V) continue;
        const float* row = logits.data() + n * V;
        float max_v = row[0];
        int argmax = 0;
        for (int v = 1; v < V; ++v) {
            if (row[v] > max_v) { max_v = row[v]; argmax = v; }
        }
        if (argmax == tgt) correct_tokens++;

        float sum_exp = 0.0f;
        float* drow = d_logits.data() + n * V;
        for (int v = 0; v < V; ++v) {
            const float e = std::exp(row[v] - max_v);
            drow[v] = e;
            sum_exp += e;
        }
        const float inv_e = 1.0f / sum_exp;
        const float p_tgt = std::max(drow[tgt] * inv_e, 1e-12f);
        sum_lm_loss -= std::log(static_cast<double>(p_tgt));

        if (compute_grads) {
            for (int v = 0; v < V; ++v) {
                drow[v] = (drow[v] * inv_e - (v == tgt ? 1.0f : 0.0f)) * inv_valid_lm;
            }
        }
    }

    double sum_mtp_loss = 0.0;
    std::vector<float> mtp_mid_pre(static_cast<size_t>(N * cfg.mtp_rank));
    std::vector<float> mtp_mid_act(static_cast<size_t>(N * cfg.mtp_rank));
    std::vector<float> mtp_h(static_cast<size_t>(N * d));
    std::vector<float> d_mtp_h(static_cast<size_t>(N * d), 0.0f);

    if (valid_mtp > 0 && cfg.mtp_loss_weight > 0.0f) {
        impl.mtp_down.forward_batch(N, h_fnorm.data(), mtp_mid_pre.data());
        for (size_t i = 0; i < mtp_mid_pre.size(); ++i) mtp_mid_act[i] = silu_f(mtp_mid_pre[i]);
        impl.mtp_up.forward_batch(N, mtp_mid_act.data(), mtp_h.data());
        for (size_t i = 0; i < mtp_h.size(); ++i) mtp_h[i] += h_fnorm[i];

        std::vector<float> u_mtp;
        std::vector<float> mtp_logits(static_cast<size_t>(N * V));
        if (cfg.emb_rank > 0) {
            u_mtp.resize(static_cast<size_t>(N * ed));
            fozen::gemm_nn(N, ed, d, 1.0f, mtp_h.data(), d, impl.emb_proj.data(), ed, 0.0f, u_mtp.data(), ed);
            fozen::gemm_nt(N, V, ed, 1.0f, u_mtp.data(), ed, impl.emb_table.data(), ed, 0.0f, mtp_logits.data(), V);
        } else {
            fozen::gemm_nt(N, V, d, 1.0f, mtp_h.data(), d, impl.emb_table.data(), d, 0.0f, mtp_logits.data(), V);
        }

        std::vector<float> d_mtp_logits(static_cast<size_t>(N * V), 0.0f);
        const float w_mtp = cfg.mtp_loss_weight / static_cast<float>(valid_mtp);

        for (int b = 0; b < B; ++b) {
            for (int t = 0; t + 1 < T; ++t) {
                const int n = b * T + t;
                const int32_t tgt2 = target_ids[b * T + t + 1];
                if (tgt2 < 0 || tgt2 >= V) continue;

                const float* row = mtp_logits.data() + n * V;
                float max_v = row[0];
                for (int v = 1; v < V; ++v) max_v = std::max(max_v, row[v]);
                float sum_e = 0.0f;
                float* drow = d_mtp_logits.data() + n * V;
                for (int v = 0; v < V; ++v) {
                    const float e = std::exp(row[v] - max_v);
                    drow[v] = e;
                    sum_e += e;
                }
                const float inv_e = 1.0f / sum_e;
                sum_mtp_loss -= std::log(static_cast<double>(std::max(drow[tgt2] * inv_e, 1e-12f)));
                if (compute_grads) {
                    for (int v = 0; v < V; ++v) {
                        drow[v] = (drow[v] * inv_e - (v == tgt2 ? 1.0f : 0.0f)) * w_mtp;
                    }
                }
            }
        }
        if (compute_grads) {
            if (cfg.emb_rank > 0) {
                std::vector<float> d_umtp(static_cast<size_t>(N * ed), 0.0f);
                fozen::gemm_nn(N, ed, V, 1.0f, d_mtp_logits.data(), V, impl.emb_table.data(), ed, 0.0f, d_umtp.data(), ed);
                fozen::gemm_nt(N, d, ed, 1.0f, d_umtp.data(), ed, impl.emb_proj.data(), ed, 0.0f, d_mtp_h.data(), d);
                if (grad_slow) {
                    fozen::gemm_tn(V, ed, N, 1.0f, d_mtp_logits.data(), V, u_mtp.data(), ed, 1.0f, impl.g_emb.data(), ed);
                    fozen::gemm_tn(d, ed, N, 1.0f, mtp_h.data(), d, d_umtp.data(), ed, 1.0f, impl.g_eproj.data(), ed);
                }
            } else {
                fozen::gemm_nn(N, d, V, 1.0f, d_mtp_logits.data(), V, impl.emb_table.data(), d, 0.0f, d_mtp_h.data(), d);
                if (grad_slow) {
                    fozen::gemm_tn(V, d, N, 1.0f, d_mtp_logits.data(), V, mtp_h.data(), d, 1.0f, impl.g_emb.data(), d);
                }
            }
        }
    }

    const float avg_lm = static_cast<float>(sum_lm_loss / static_cast<double>(valid_lm));
    const float avg_mtp = valid_mtp ? static_cast<float>(sum_mtp_loss / static_cast<double>(valid_mtp)) : 0.0f;
    const float avg_pc = valid_pc ? static_cast<float>(sum_pc_loss / static_cast<double>(valid_pc * cfg.n_layers)) : 0.0f;
    const float avg_surp = valid_pc ? static_cast<float>(sum_surprise / static_cast<double>(valid_pc * cfg.n_layers)) : 0.0f;

    if (record_episodes && valid_pc > 0) {
        const float norm_div = static_cast<float>(std::max<int>(1, (T - 1) * cfg.n_layers));
        for (int b = 0; b < B; ++b) {
            const float bs = seq_surprise[static_cast<size_t>(b)] / norm_div;
            if (bs > cfg.landmark_threshold * 0.7f) {
                impl.record_episode(input_ids + b * T, T, bs);
            }
        }
    }

    // ================= BACKWARD PASS =================
    if (compute_grads) {
        std::vector<float> d_h_fnorm(static_cast<size_t>(N * d), 0.0f);
        if (cfg.emb_rank > 0) {
            std::vector<float> d_ulm(static_cast<size_t>(N * ed), 0.0f);
            fozen::gemm_nn(N, ed, V, 1.0f, d_logits.data(), V, impl.emb_table.data(), ed, 0.0f, d_ulm.data(), ed);
            fozen::gemm_nt(N, d, ed, 1.0f, d_ulm.data(), ed, impl.emb_proj.data(), ed, 0.0f, d_h_fnorm.data(), d);
            if (grad_slow) {
                fozen::gemm_tn(V, ed, N, 1.0f, d_logits.data(), V, u_lm.data(), ed, 1.0f, impl.g_emb.data(), ed);
                fozen::gemm_tn(d, ed, N, 1.0f, h_fnorm.data(), d, d_ulm.data(), ed, 1.0f, impl.g_eproj.data(), ed);
            }
        } else {
            fozen::gemm_nn(N, d, V, 1.0f, d_logits.data(), V, impl.emb_table.data(), d, 0.0f, d_h_fnorm.data(), d);
            if (grad_slow) {
                fozen::gemm_tn(V, d, N, 1.0f, d_logits.data(), V, h_fnorm.data(), d, 1.0f, impl.g_emb.data(), d);
            }
        }

        if (valid_mtp > 0 && cfg.mtp_loss_weight > 0.0f) {
            for (size_t i = 0; i < d_h_fnorm.size(); ++i) d_h_fnorm[i] += d_mtp_h[i];
            std::vector<float> d_mtp_mid(static_cast<size_t>(N * cfg.mtp_rank), 0.0f);
            impl.mtp_up.backward_batch(N, mtp_mid_act.data(), d_mtp_h.data(), d_mtp_mid.data());
            for (size_t i = 0; i < d_mtp_mid.size(); ++i) d_mtp_mid[i] *= silu_grad_f(mtp_mid_pre[i]);
            impl.mtp_down.backward_batch(N, h_fnorm.data(), d_mtp_mid.data(), d_h_fnorm.data());
        }

        std::vector<float> dh_vec(static_cast<size_t>(N * d), 0.0f);
        if (grad_slow) {
            fozen::rms_norm_bwd(N, d, h.data(), impl.final_norm.data(), inv_rms_final.data(), d_h_fnorm.data(), dh_vec.data(), impl.g_fnorm.data());
        } else {
            std::vector<float> dummy_g(static_cast<size_t>(d), 0.0f);
            fozen::rms_norm_bwd(N, d, h.data(), impl.final_norm.data(), inv_rms_final.data(), d_h_fnorm.data(), dh_vec.data(), dummy_g.data());
        }

        std::vector<float> dw_buf;
        std::vector<float> d_ff_act(static_cast<size_t>(N * ff));
        std::vector<float> d_ff_pre(static_cast<size_t>(N * ff));
        std::vector<float> d_ff_gate(static_cast<size_t>(N * ff));
        std::vector<float> d_n2(static_cast<size_t>(N * d));
        std::vector<float> d_mix(static_cast<size_t>(N * d));
        std::vector<float> d_q(static_cast<size_t>(N * d));
        std::vector<float> d_k(static_cast<size_t>(N * d));
        std::vector<float> d_v(static_cast<size_t>(N * d));
        std::vector<float> d_v0_accum(static_cast<size_t>(N * d), 0.0f);
        std::vector<float> d_n1(static_cast<size_t>(N * d));
        std::vector<float> dummy_norm_g(static_cast<size_t>(d));

        for (int l = cfg.n_layers - 1; l >= 0; --l) {
            auto& ly = impl.layers[static_cast<size_t>(l)];
            auto& lc = caches[static_cast<size_t>(l)];

            std::fill(d_ff_act.begin(), d_ff_act.end(), 0.0f);
            ly.w_down.backward_batch(N, lc.ff_act.data(), dh_vec.data(), lc.w_down, cfg.plastic_alpha, d_ff_act.data(), dw_buf, grad_slow, grad_plastic);

            for (int n = 0; n < N; ++n) {
                const uint8_t* mask = lc.ff_mask.data() + n * cfg.n_columns;
                const float* pre = lc.ff_pre.data() + n * ff;
                const float* dact = d_ff_act.data() + n * ff;
                float* dpre = d_ff_pre.data() + n * ff;
                float* dg = ly.use_swiglu ? (d_ff_gate.data() + n * ff) : nullptr;
                const float* gpre = ly.use_swiglu ? (lc.ff_gate_pre.data() + n * ff) : nullptr;
                const float* gsilu = ly.use_swiglu ? (lc.ff_gate_silu.data() + n * ff) : nullptr;

                for (int c = 0; c < cfg.n_columns; ++c) {
                    const int off = c * col_dim;
                    if (!mask[c]) {
                        std::memset(dpre + off, 0, static_cast<size_t>(col_dim) * sizeof(float));
                        if (dg) std::memset(dg + off, 0, static_cast<size_t>(col_dim) * sizeof(float));
                    } else if (ly.use_swiglu) {
                        for (int j = 0; j < col_dim; ++j) {
                            dpre[off + j] = dact[off + j] * gsilu[off + j];
                            dg[off + j] = dact[off + j] * pre[off + j] * silu_grad_f(gpre[off + j]);
                        }
                    } else {
                        for (int j = 0; j < col_dim; ++j) {
                            dpre[off + j] = dact[off + j] * silu_grad_f(pre[off + j]);
                        }
                    }
                }
            }

            std::fill(d_n2.begin(), d_n2.end(), 0.0f);
            ly.w_up.backward_batch(N, lc.n2.data(), d_ff_pre.data(), lc.w_up, cfg.plastic_alpha, d_n2.data(), dw_buf, grad_slow, grad_plastic);
            if (ly.use_swiglu) {
                ly.w_gate.backward_batch(N, lc.n2.data(), d_ff_gate.data(), lc.w_gate, cfg.plastic_alpha, d_n2.data(), dw_buf, grad_slow, grad_plastic);
            }

            fozen::rms_norm_bwd(
                N, d, lc.h_mid.data(), ly.norm2.data(), lc.inv_rms2.data(),
                d_n2.data(), dh_vec.data(), grad_slow ? ly.g_norm2.data() : dummy_norm_g.data()
            );

            std::fill(d_mix.begin(), d_mix.end(), 0.0f);
            ly.wo.backward_batch(N, lc.mix.data(), dh_vec.data(), lc.w_o, cfg.plastic_alpha, d_mix.data(), dw_buf, grad_slow, grad_plastic);

            std::fill(d_q.begin(), d_q.end(), 0.0f);
            std::fill(d_k.begin(), d_k.end(), 0.0f);
            std::fill(d_v.begin(), d_v.end(), 0.0f);

            if (!ly.is_attn) {
                std::vector<float> d_qnorm(static_cast<size_t>(N * d), 0.0f);
                std::vector<float> d_knorm(static_cast<size_t>(N * d), 0.0f);
                std::vector<float> d_ztau(static_cast<size_t>(N * nh), 0.0f);
                std::vector<float> d_zbeta(static_cast<size_t>(N * nh), 0.0f);
                const size_t s_stride = static_cast<size_t>(nh * dh * dh);

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (B * nh >= 8)
#endif
                for (int b = 0; b < B; ++b) {
                    for (int head = 0; head < nh; ++head) {
                        std::vector<float> heap_gs, heap_gsp, heap_dd;
                        alignas(16) float st_gs[4096], st_gsp[4096], st_dd[64];
                        float* gS = st_gs;
                        float* gS_prev = st_gsp;
                        float* ddelta = st_dd;
                        const int dh2 = dh * dh;
                        if (dh > 64) {
                            heap_gs.resize(static_cast<size_t>(dh2));
                            heap_gsp.resize(static_cast<size_t>(dh2));
                            heap_dd.resize(static_cast<size_t>(dh));
                            gS = heap_gs.data();
                            gS_prev = heap_gsp.data();
                            ddelta = heap_dd.data();
                        }
                        std::memset(gS, 0, static_cast<size_t>(dh2) * sizeof(float));
                        std::memset(gS_prev, 0, static_cast<size_t>(dh2) * sizeof(float));

                        for (int t = T - 1; t >= 0; --t) {
                            const int tok_idx = b * T + t;
                            const float* S_prev = lc.S_hist.data() + (b * (T + 1) + t) * s_stride + head * dh2;
                            const float* S_curr = lc.S_hist.data() + (b * (T + 1) + t + 1) * s_stride + head * dh2;

                            const float* kh = lc.k_norm.data() + tok_idx * d + head * dh;
                            const float* qh = lc.q_norm.data() + tok_idx * d + head * dh;
                            const float* deltah = lc.delta_hist.data() + (tok_idx * nh + head) * dh;
                            const float* dy = d_mix.data() + tok_idx * d + head * dh;

                            float* dqh = d_qnorm.data() + tok_idx * d + head * dh;
                            float* dkh = d_knorm.data() + tok_idx * d + head * dh;
                            float* dvh = d_v.data() + tok_idx * d + head * dh;

                            const float lam_v = lc.lam[static_cast<size_t>(tok_idx * nh + head)];
                            const float beta_v = lc.beta[static_cast<size_t>(tok_idx * nh + head)];

                            float dlam = 0.0f, dbeta = 0.0f;
                            for (int r = 0; r < dh; ++r) {
                                const float dy_r = dy[r];
                                const float* sc_row = S_curr + r * dh;
                                const float* sp_row = S_prev + r * dh;
                                float* gs_row = gS + r * dh;
                                float* gsp_row = gS_prev + r * dh;
                                float dot_gs_k = 0.0f;
                                float dlam_r = 0.0f;
                                int c = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
                                const float32x4_t vdy_r = vdupq_n_f32(dy_r);
                                const float32x4_t vlam = vdupq_n_f32(lam_v);
                                float32x4_t vdot_k = vdupq_n_f32(0.0f);
                                float32x4_t vdlam = vdupq_n_f32(0.0f);
                                for (; c + 4 <= dh; c += 4) {
                                    const float32x4_t vsc = vld1q_f32(sc_row + c);
                                    const float32x4_t vsp = vld1q_f32(sp_row + c);
                                    const float32x4_t vqh = vld1q_f32(qh + c);
                                    const float32x4_t vkh = vld1q_f32(kh + c);
                                    vst1q_f32(dqh + c, vfmaq_f32(vld1q_f32(dqh + c), vsc, vdy_r));
                                    const float32x4_t gval = vfmaq_f32(vld1q_f32(gs_row + c), vdy_r, vqh);
                                    vst1q_f32(gs_row + c, gval);
                                    vdlam = vfmaq_f32(vdlam, gval, vsp);
                                    vdot_k = vfmaq_f32(vdot_k, gval, vkh);
                                    vst1q_f32(gsp_row + c, vmulq_f32(vlam, gval));
                                }
                                dot_gs_k = vaddvq_f32(vdot_k);
                                dlam_r = vaddvq_f32(vdlam);
#endif
                                for (; c < dh; ++c) {
                                    dqh[c] += sc_row[c] * dy_r;
                                    const float gval = gs_row[c] + dy_r * qh[c];
                                    gs_row[c] = gval;
                                    dlam_r += gval * sp_row[c];
                                    dot_gs_k += gval * kh[c];
                                    gsp_row[c] = lam_v * gval;
                                }
                                dlam += dlam_r;
                                dbeta += deltah[r] * dot_gs_k;
                                const float dd_r = beta_v * dot_gs_k;
                                ddelta[r] = dd_r;
                                dvh[r] += dd_r;

                                const float b_del_r = beta_v * deltah[r];
                                int c2 = 0;
#if defined(__aarch64__) || defined(_M_ARM64)
                                const float32x4_t vbdr = vdupq_n_f32(b_del_r);
                                const float32x4_t vddr = vdupq_n_f32(dd_r);
                                for (; c2 + 4 <= dh; c2 += 4) {
                                    const float32x4_t gval = vld1q_f32(gs_row + c2);
                                    const float32x4_t vsp = vld1q_f32(sp_row + c2);
                                    const float32x4_t vkh = vld1q_f32(kh + c2);
                                    float32x4_t vdk = vld1q_f32(dkh + c2);
                                    vdk = vfmaq_f32(vdk, vbdr, gval);
                                    vdk = vfmsq_f32(vdk, vddr, vsp);
                                    vst1q_f32(dkh + c2, vdk);
                                    vst1q_f32(gsp_row + c2, vfmsq_f32(vld1q_f32(gsp_row + c2), vddr, vkh));
                                }
#endif
                                for (; c2 < dh; ++c2) {
                                    dkh[c2] += b_del_r * gs_row[c2] - dd_r * sp_row[c2];
                                    gsp_row[c2] -= dd_r * kh[c2];
                                }
                            }

                            d_ztau[static_cast<size_t>(tok_idx * nh + head)] = dlam * lam_v * (1.0f - lam_v);
                            d_zbeta[static_cast<size_t>(tok_idx * nh + head)] = dbeta * beta_v * (1.0f - beta_v);
                            std::swap(gS, gS_prev);
                        }
                    }
                }

                for (int n = 0; n < N; ++n) {
                    for (int head = 0; head < nh; ++head) {
                        const int idx = n * nh + head;
                        const float* qh = lc.q_norm.data() + n * d + head * dh;
                        const float* kh = lc.k_norm.data() + n * d + head * dh;
                        const float* dqh = d_qnorm.data() + n * d + head * dh;
                        const float* dkh = d_knorm.data() + n * d + head * dh;
                        float* dq_out = d_q.data() + n * d + head * dh;
                        float* dk_out = d_k.data() + n * d + head * dh;
                        const float qdot = fozen::vec_dot(dh, dqh, qh);
                        const float kdot = fozen::vec_dot(dh, dkh, kh);
                        const float qinv = lc.q_inv[static_cast<size_t>(idx)];
                        const float kinv = lc.k_inv[static_cast<size_t>(idx)];
                        for (int i = 0; i < dh; ++i) {
                            dq_out[i] = (dqh[i] - qh[i] * qdot) * qinv;
                            dk_out[i] = (dkh[i] - kh[i] * kdot) * kinv;
                        }
                    }
                }

                std::fill(d_n1.begin(), d_n1.end(), 0.0f);
                ly.w_tau.backward_batch(N, lc.n1.data(), d_ztau.data(), d_n1.data());
                ly.w_beta.backward_batch(N, lc.n1.data(), d_zbeta.data(), d_n1.data());
            } else {
                const float inv_sqrt_dh = 1.0f / std::sqrt(static_cast<float>(dh));
                const int win = cfg.window_size;

#ifdef _OPENMP
#pragma omp parallel for collapse(2) schedule(static) if (B * nh >= 8)
#endif
                for (int b = 0; b < B; ++b) {
                    for (int head = 0; head < nh; ++head) {
                        std::vector<float> dp(static_cast<size_t>(T));
                        for (int t = 0; t < T; ++t) {
                            const int s_start = std::max(0, t - win + 1);
                            const float* dy = d_mix.data() + (b * T + t) * d + head * dh;
                            const float* p_row = lc.attn_probs.data() + ((b * nh + head) * T + t) * T;
                            const float* qh = lc.q_rope.data() + (b * T + t) * d + head * dh;
                            float* dqh = d_q.data() + (b * T + t) * d + head * dh;

                            float sum_p_dp = 0.0f;
                            for (int s = s_start; s <= t; ++s) {
                                const float* vh = lc.v.data() + (b * T + s) * d + head * dh;
                                float* dvh = d_v.data() + (b * T + s) * d + head * dh;
                                const float p = p_row[s];
                                float dp_s = 0.0f;
                                for (int i = 0; i < dh; ++i) {
                                    dp_s += dy[i] * vh[i];
                                    dvh[i] += p * dy[i];
                                }
                                dp[static_cast<size_t>(s)] = dp_s;
                                sum_p_dp += p * dp_s;
                            }
                            for (int s = s_start; s <= t; ++s) {
                                const float ds = p_row[s] * (dp[static_cast<size_t>(s)] - sum_p_dp) * inv_sqrt_dh;
                                const float* kh = lc.k_rope.data() + (b * T + s) * d + head * dh;
                                float* dkh = d_k.data() + (b * T + s) * d + head * dh;
                                for (int i = 0; i < dh; ++i) {
                                    dqh[i] += ds * kh[i];
                                    dkh[i] += ds * qh[i];
                                }
                            }
                        }
                    }
                }
                apply_rope_bwd_seq(B, T, nh, dh, d_q.data());
                apply_rope_bwd_seq(B, T, nh, dh, d_k.data());
                if (cfg.use_qk_norm) {
                    qk_norm_seq_bwd(N, nh, dh, lc.q.data(), lc.q_qk_inv.data(), d_q.data());
                    qk_norm_seq_bwd(N, nh, dh, lc.k.data(), lc.k_qk_inv.data(), d_k.data());
                }
                std::fill(d_n1.begin(), d_n1.end(), 0.0f);
            }

            // Value Residual backward: accumulate into d_v0_accum for l > 0, apply at l == 0
            if (cfg.use_value_res) {
                if (l > 0) {
                    for (size_t i = 0; i < d_v.size(); ++i) d_v0_accum[i] += cfg.value_res_scale * d_v[i];
                } else {
                    for (size_t i = 0; i < d_v.size(); ++i) d_v[i] += d_v0_accum[i];
                }
            }

            ly.wq.backward_batch(N, lc.n1.data(), d_q.data(), lc.w_q, cfg.plastic_alpha, d_n1.data(), dw_buf, grad_slow, grad_plastic);
            ly.wk.backward_batch(N, lc.n1.data(), d_k.data(), lc.w_k, cfg.plastic_alpha, d_n1.data(), dw_buf, grad_slow, grad_plastic);
            ly.wv.backward_batch(N, lc.n1.data(), d_v.data(), lc.w_v, cfg.plastic_alpha, d_n1.data(), dw_buf, grad_slow, grad_plastic);

            fozen::rms_norm_bwd(
                N, d, lc.h_in.data(), ly.norm1.data(), lc.inv_rms1.data(),
                d_n1.data(), dh_vec.data(), grad_slow ? ly.g_norm1.data() : dummy_norm_g.data()
            );

            if (grad_slow && valid_pc > 0 && cfg.pc_loss_weight > 0.0f) {
                std::vector<float> d_pc_pred(static_cast<size_t>(N * d), 0.0f);
                const float pc_scale = cfg.pc_loss_weight / static_cast<float>(valid_pc * cfg.n_layers * d);
                for (int b = 0; b < B; ++b) {
                    for (int t = 1; t < T; ++t) {
                        if (target_ids[b * T + t - 1] < 0) continue;
                        const float* target_h = lc.h_in.data() + (b * T + t) * d;
                        const float* pred_h = lc.pc_pred.data() + (b * T + t - 1) * d;
                        float* d_pred = d_pc_pred.data() + (b * T + t - 1) * d;
                        for (int i = 0; i < d; ++i) d_pred[i] = pc_scale * (pred_h[i] - target_h[i]);
                    }
                }
                std::vector<float> d_pc_mid(static_cast<size_t>(N * cfg.pc_rank), 0.0f);
                ly.pc_up.backward_batch(N, lc.pc_mid_act.data(), d_pc_pred.data(), d_pc_mid.data());
                for (size_t i = 0; i < d_pc_mid.size(); ++i) d_pc_mid[i] *= silu_grad_f(lc.pc_mid_pre[i]);
                ly.pc_down.backward_batch(N, lc.h_in.data(), d_pc_mid.data(), nullptr);
            }
        }

        if (grad_slow) {
            if (cfg.emb_rank > 0) {
                std::vector<float> d_esel(static_cast<size_t>(N * ed), 0.0f);
                fozen::gemm_nn(N, ed, d, 1.0f, dh_vec.data(), d, impl.emb_proj.data(), ed, 0.0f, d_esel.data(), ed);
                fozen::gemm_tn(d, ed, N, 1.0f, dh_vec.data(), d, emb_gathered.data(), ed, 1.0f, impl.g_eproj.data(), ed);
                for (int n = 0; n < N; ++n) {
                    const int tid = static_cast<int>(input_ids[n]) % V;
                    float* ge = impl.g_emb.data() + tid * ed;
                    const float* de = d_esel.data() + n * ed;
                    for (int i = 0; i < ed; ++i) ge[i] += de[i];
                }
            } else {
                for (int n = 0; n < N; ++n) {
                    const int tid = static_cast<int>(input_ids[n]) % V;
                    float* ge = impl.g_emb.data() + tid * d;
                    const float* dhn = dh_vec.data() + n * d;
                    for (int i = 0; i < d; ++i) ge[i] += dhn[i];
                }
            }
        }
    }

    if (update_plastic_live && valid_pc > 0) {
        const float neuromod = std::clamp(avg_surp, 0.0f, 1.0f);
        if (neuromod > 0.05f) {
            for (auto& ly : impl.layers) {
                std::memcpy(ly.wq.last_x.data(), caches[0].n1.data() + (N - 1) * d, static_cast<size_t>(d) * sizeof(float));
                ly.wq.has_last_io = true;
                ly.wq.live_plastic_update(neuromod, cfg.plastic_lr * 0.25f, cfg.oja_decay, cfg.omega_beta, cfg.plastic_alpha);
            }
        }
    }

    if (out_stats) {
        out_stats->lm_loss = avg_lm;
        out_stats->mtp_loss = avg_mtp;
        out_stats->pc_loss = avg_pc;
        out_stats->total_loss = avg_lm + cfg.mtp_loss_weight * avg_mtp + cfg.pc_loss_weight * avg_pc;
        out_stats->token_acc = static_cast<float>(correct_tokens) / static_cast<float>(valid_lm);
        out_stats->avg_surprise = avg_surp;
        out_stats->valid_tokens = valid_lm;
    }
    return 0;
}

} // namespace

extern "C" {

int fozen_train_batch(
    FozenModel* m,
    const uint16_t* input_ids,
    const int32_t* target_ids,
    int batch_size,
    int seq_len,
    const FozenTrainOpts* opts,
    FozenTrainStats* out_stats
) {
    if (!m || !input_ids || !target_ids || batch_size <= 0 || seq_len <= 0 || !opts) return -1;
    auto t0 = std::chrono::steady_clock::now();

    auto& impl = m->impl;
    FozenTrainStats st{};
    int rc = run_batch_fwd_bwd(
        impl, input_ids, target_ids, batch_size, seq_len,
        true, opts->mode, opts->reset_state_per_seq,
        opts->update_plastic_live, opts->record_episodes,
        &st
    );
    if (rc != 0) return rc;

    double gsq = accumulate_grad_sq(impl.g_emb) + accumulate_grad_sq(impl.g_eproj) +
                 accumulate_grad_sq(impl.g_fnorm) +
                 accumulate_grad_sq(impl.mtp_down.gw) + accumulate_grad_sq(impl.mtp_up.gw);
    for (const auto& ly : impl.layers) {
        gsq += accumulate_grad_sq(ly.g_norm1) + accumulate_grad_sq(ly.g_norm2);
        gsq += accumulate_grad_sq(ly.pc_down.gw) + accumulate_grad_sq(ly.pc_up.gw);
        if (!ly.is_attn) {
            gsq += accumulate_grad_sq(ly.w_tau.gw) + accumulate_grad_sq(ly.w_tau.gb);
            gsq += accumulate_grad_sq(ly.w_beta.gw) + accumulate_grad_sq(ly.w_beta.gb);
        }
        std::vector<const fozen::DualLinear*> dls = {&ly.wq, &ly.wk, &ly.wv, &ly.wo, &ly.w_up, &ly.w_down};
        if (ly.use_swiglu) dls.push_back(&ly.w_gate);
        for (const fozen::DualLinear* dl : dls) {
            gsq += accumulate_grad_sq(dl->g_slow) + accumulate_grad_sq(dl->g_plastic) + accumulate_grad_sq(dl->g_pgain);
        }
    }

    const float gnorm = static_cast<float>(std::sqrt(gsq));
    st.grad_norm = gnorm;
    if (opts->grad_clip > 0.0f && gnorm > opts->grad_clip) {
        const float sc = opts->grad_clip / (gnorm + 1e-6f);
        scale_grad_vec(impl.g_emb, sc);
        scale_grad_vec(impl.g_eproj, sc);
        scale_grad_vec(impl.g_fnorm, sc);
        scale_grad_vec(impl.mtp_down.gw, sc);
        scale_grad_vec(impl.mtp_up.gw, sc);
        for (auto& ly : impl.layers) {
            scale_grad_vec(ly.g_norm1, sc);
            scale_grad_vec(ly.g_norm2, sc);
            scale_grad_vec(ly.pc_down.gw, sc);
            scale_grad_vec(ly.pc_up.gw, sc);
            if (!ly.is_attn) {
                scale_grad_vec(ly.w_tau.gw, sc);
                scale_grad_vec(ly.w_tau.gb, sc);
                scale_grad_vec(ly.w_beta.gw, sc);
                scale_grad_vec(ly.w_beta.gb, sc);
            }
            std::vector<fozen::DualLinear*> dls = {&ly.wq, &ly.wk, &ly.wv, &ly.wo, &ly.w_up, &ly.w_down};
            if (ly.use_swiglu) dls.push_back(&ly.w_gate);
            for (fozen::DualLinear* dl : dls) {
                scale_grad_vec(dl->g_slow, sc);
                scale_grad_vec(dl->g_plastic, sc);
                scale_grad_vec(dl->g_pgain, sc);
            }
        }
    }

    impl.step_count++;
    const float b1 = opts->beta1 > 0.0f ? opts->beta1 : 0.9f;
    const float b2 = opts->beta2 > 0.0f ? opts->beta2 : 0.95f;
    const float eps = opts->eps > 0.0f ? opts->eps : 1e-8f;
    const float bc1_inv = 1.0f / (1.0f - std::pow(b1, static_cast<float>(impl.step_count)));
    const float bc2_inv = 1.0f / (1.0f - std::pow(b2, static_cast<float>(impl.step_count)));

    const bool update_slow = (opts->mode != FOZEN_MODE_FINETUNE_PLASTIC);
    const bool update_plastic = (opts->mode != FOZEN_MODE_PRETRAIN);
    const bool shield_slow = (opts->mode == FOZEN_MODE_FINETUNE_HYBRID);
    const float lr_slow = (opts->mode == FOZEN_MODE_FINETUNE_HYBRID) ? (opts->lr * 0.15f) : opts->lr;
    const float lr_plastic = opts->lr;

    if (update_slow) {
        fozen::adamw_step(
            static_cast<int64_t>(impl.emb_table.size()),
            impl.emb_table.data(), impl.g_emb.data(), impl.m_emb.data(), impl.v_emb.data(),
            lr_slow, b1, b2, eps, opts->weight_decay, bc1_inv, bc2_inv, nullptr, 0, 0.0f
        );
        if (impl.cfg.emb_rank > 0) {
            fozen::adamw_step(
                static_cast<int64_t>(impl.emb_proj.size()),
                impl.emb_proj.data(), impl.g_eproj.data(), impl.m_eproj.data(), impl.v_eproj.data(),
                lr_slow, b1, b2, eps, opts->weight_decay, bc1_inv, bc2_inv, nullptr, 0, 0.0f
            );
        }
        fozen::adamw_step(
            static_cast<int64_t>(impl.final_norm.size()),
            impl.final_norm.data(), impl.g_fnorm.data(), impl.m_fnorm.data(), impl.v_fnorm.data(),
            lr_slow, b1, b2, eps, 0.0f, bc1_inv, bc2_inv, nullptr, 0, 0.0f
        );
        update_plain_adamw(impl.mtp_down, lr_slow, b1, b2, eps, opts->weight_decay, bc1_inv, bc2_inv);
        update_plain_adamw(impl.mtp_up, lr_slow, b1, b2, eps, opts->weight_decay, bc1_inv, bc2_inv);
    }

    for (auto& ly : impl.layers) {
        if (update_slow) {
            fozen::adamw_step(
                static_cast<int64_t>(ly.norm1.size()),
                ly.norm1.data(), ly.g_norm1.data(), ly.m_norm1.data(), ly.v_norm1.data(),
                lr_slow, b1, b2, eps, 0.0f, bc1_inv, bc2_inv, nullptr, 0, 0.0f
            );
            fozen::adamw_step(
                static_cast<int64_t>(ly.norm2.size()),
                ly.norm2.data(), ly.g_norm2.data(), ly.m_norm2.data(), ly.v_norm2.data(),
                lr_slow, b1, b2, eps, 0.0f, bc1_inv, bc2_inv, nullptr, 0, 0.0f
            );
            update_plain_adamw(ly.pc_down, lr_slow, b1, b2, eps, opts->weight_decay, bc1_inv, bc2_inv);
            update_plain_adamw(ly.pc_up, lr_slow, b1, b2, eps, opts->weight_decay, bc1_inv, bc2_inv);
            if (!ly.is_attn) {
                update_plain_adamw(ly.w_tau, lr_slow, b1, b2, eps, 0.0f, bc1_inv, bc2_inv);
                update_plain_adamw(ly.w_beta, lr_slow, b1, b2, eps, 0.0f, bc1_inv, bc2_inv);
            }
        }
        std::vector<fozen::DualLinear*> dls = {&ly.wq, &ly.wk, &ly.wv, &ly.wo, &ly.w_up, &ly.w_down};
        if (ly.use_swiglu) dls.push_back(&ly.w_gate);
        for (fozen::DualLinear* dl : dls) {
            update_dual_adamw(
                *dl, update_slow, update_plastic, lr_slow, lr_plastic,
                b1, b2, eps, opts->weight_decay, bc1_inv, bc2_inv,
                impl.cfg.omega_beta, shield_slow
            );
        }
    }

    auto t1 = std::chrono::steady_clock::now();
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_stats) *out_stats = st;
    return 0;
}

int fozen_eval_batch(
    FozenModel* m,
    const uint16_t* input_ids,
    const int32_t* target_ids,
    int batch_size,
    int seq_len,
    int update_plastic,
    FozenTrainStats* out_stats
) {
    if (!m || !input_ids || !target_ids || batch_size <= 0 || seq_len <= 0) return -1;
    auto t0 = std::chrono::steady_clock::now();
    FozenTrainStats st{};
    int rc = run_batch_fwd_bwd(
        m->impl, input_ids, target_ids, batch_size, seq_len,
        false, FOZEN_MODE_PRETRAIN, 1, update_plastic, 0, &st
    );
    auto t1 = std::chrono::steady_clock::now();
    st.elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    if (out_stats) *out_stats = st;
    return rc;
}

int fozen_sleep_consolidate(
    FozenModel* m,
    float alpha_transfer,
    float omega_gain,
    float plastic_decay,
    const uint16_t* anchor_input_ids,
    const int32_t* anchor_target_ids,
    int anchor_batch,
    int anchor_seq_len,
    float replay_lr,
    FozenSleepStats* out_stats
) {
    if (!m) return -1;
    auto t0 = std::chrono::steady_clock::now();
    auto& impl = m->impl;

    float norm_before = 0.0f;
    fozen_debug_layer_stats(m, nullptr, &norm_before, nullptr, nullptr);

    int replayed = 0;
    if (!impl.episodes.empty() && replay_lr > 0.0f) {
        FozenTrainOpts opts{};
        opts.mode = FOZEN_MODE_FINETUNE_HYBRID;
        opts.reset_state_per_seq = 1;
        opts.lr = replay_lr;
        opts.weight_decay = 0.01f;
        opts.grad_clip = 1.0f;
        opts.beta1 = 0.9f;
        opts.beta2 = 0.95f;
        opts.eps = 1e-8f;

        // Replay up to 16 top episodes in a single padded batch (8x faster than B=1 loop)
        const int max_rep = std::min<int>(16, static_cast<int>(impl.episodes.size()));
        int max_t = 0;
        for (int i = 0; i < max_rep; ++i) {
            max_t = std::max<int>(max_t, static_cast<int>(impl.episodes[static_cast<size_t>(i)].tokens.size()) - 1);
        }
        if (max_t >= 3) {
            std::vector<uint16_t> bx(static_cast<size_t>(max_rep * max_t), 0);
            std::vector<int32_t> by(static_cast<size_t>(max_rep * max_t), -100);
            for (int i = 0; i < max_rep; ++i) {
                const auto& toks = impl.episodes[static_cast<size_t>(i)].tokens;
                const int tlen = static_cast<int>(toks.size()) - 1;
                for (int t = 0; t < tlen; ++t) {
                    bx[static_cast<size_t>(i * max_t + t)] = toks[static_cast<size_t>(t)];
                    by[static_cast<size_t>(i * max_t + t)] = static_cast<int32_t>(toks[static_cast<size_t>(t + 1)]);
                }
                replayed++;
            }
            FozenTrainStats tmp{};
            fozen_train_batch(m, bx.data(), by.data(), max_rep, max_t, &opts, &tmp);
        }
    }

    if (anchor_input_ids && anchor_target_ids && anchor_batch > 0 && anchor_seq_len > 1 && replay_lr > 0.0f) {
        FozenTrainOpts opts{};
        opts.mode = FOZEN_MODE_FINETUNE_HYBRID;
        opts.reset_state_per_seq = 1;
        opts.lr = replay_lr;
        opts.weight_decay = 0.01f;
        opts.grad_clip = 1.0f;
        opts.beta1 = 0.9f;
        opts.beta2 = 0.95f;
        opts.eps = 1e-8f;
        FozenTrainStats tmp{};
        fozen_train_batch(m, anchor_input_ids, anchor_target_ids, anchor_batch, anchor_seq_len, &opts, &tmp);
    }

    const float alpha = impl.cfg.plastic_alpha;
    for (auto& ly : impl.layers) {
        std::vector<fozen::DualLinear*> dls = {&ly.wq, &ly.wk, &ly.wv, &ly.wo, &ly.w_up, &ly.w_down};
        if (ly.use_swiglu) dls.push_back(&ly.w_gate);
        for (fozen::DualLinear* dl : dls) {
            const int n_blocks = static_cast<int>(dl->omega.size());
            const int blk = dl->omega_block;
            for (int o = 0; o < dl->out_dim; ++o) {
                const float pg = dl->plastic_gain[static_cast<size_t>(o)];
                const float trans = alpha_transfer * alpha * pg;
                for (int i = 0; i < dl->in_dim; ++i) {
                    const int idx = o * dl->in_dim + i;
                    const float wp = dl->w_plastic[static_cast<size_t>(idx)];
                    dl->w_slow[static_cast<size_t>(idx)] += trans * wp;
                    dl->w_plastic[static_cast<size_t>(idx)] = wp * plastic_decay;
                }
            }
            for (int b = 0; b < n_blocks; ++b) {
                const int start = b * blk;
                const int end = std::min(start + blk, static_cast<int>(dl->w_plastic.size()));
                float bsq = 0.0f;
                for (int k = start; k < end; ++k) {
                    const float v = dl->w_plastic[static_cast<size_t>(k)];
                    bsq += v * v;
                }
                const float brms = std::sqrt(bsq / static_cast<float>(std::max(1, end - start)));
                dl->omega[static_cast<size_t>(b)] = std::min(50.0f, dl->omega[static_cast<size_t>(b)] + omega_gain * brms);
            }
            dl->quant_valid = false;
        }
    }

    if (impl.fast_quant_enabled) {
        fozen_quantize_fast(m, 1);
    }

    float norm_after = 0.0f, om_mean = 0.0f;
    fozen_debug_layer_stats(m, nullptr, &norm_after, &om_mean, nullptr);
    auto t1 = std::chrono::steady_clock::now();

    if (out_stats) {
        out_stats->replayed_episodes = replayed;
        out_stats->avg_plastic_norm_before = norm_before;
        out_stats->avg_plastic_norm_after = norm_after;
        out_stats->avg_omega = om_mean;
        out_stats->elapsed_ms = std::chrono::duration<double, std::milli>(t1 - t0).count();
    }
    return 0;
}

int fozen_debug_compute_grads(
    FozenModel* m,
    const uint16_t* input_ids,
    const int32_t* target_ids,
    int batch_size,
    int seq_len,
    int mode,
    FozenTrainStats* out_stats
) {
    if (!m || !input_ids || !target_ids || batch_size <= 0 || seq_len <= 0) return -1;
    return run_batch_fwd_bwd(
        m->impl, input_ids, target_ids, batch_size, seq_len,
        true, mode, 1, 0, 0, out_stats
    );
}

} // extern "C"
