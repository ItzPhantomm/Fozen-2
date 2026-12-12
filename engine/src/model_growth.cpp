#include "fozen/fozen.h"
#include "fozen/model_internal.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <vector>

namespace {

static void copy_matrix_top_left(
    const std::vector<float>& src, int src_rows, int src_cols,
    std::vector<float>& dst, int dst_rows, int dst_cols,
    bool zero_new_rows, bool zero_new_cols
) {
    const int r_copy = std::min(src_rows, dst_rows);
    const int c_copy = std::min(src_cols, dst_cols);
    for (int r = 0; r < dst_rows; ++r) {
        if (r >= r_copy && zero_new_rows) {
            std::memset(dst.data() + r * dst_cols, 0, static_cast<size_t>(dst_cols) * sizeof(float));
            continue;
        }
        if (r < r_copy) {
            std::memcpy(
                dst.data() + r * dst_cols,
                src.data() + r * src_cols,
                static_cast<size_t>(c_copy) * sizeof(float)
            );
            if (zero_new_cols && dst_cols > c_copy) {
                std::memset(
                    dst.data() + r * dst_cols + c_copy,
                    0,
                    static_cast<size_t>(dst_cols - c_copy) * sizeof(float)
                );
            }
        } else if (zero_new_cols && dst_cols > c_copy) {
            std::memset(
                dst.data() + r * dst_cols + c_copy,
                0,
                static_cast<size_t>(dst_cols - c_copy) * sizeof(float)
            );
        }
    }
}

static void grow_dual_linear(
    const fozen::DualLinear& src,
    fozen::DualLinear& dst,
    bool zero_new_rows,
    bool zero_new_cols,
    float noise_scale
) {
    // Initialize small symmetry-breaking noise only if non-zero new entries are desired
    if (noise_scale > 0.0f) {
        for (float& v : dst.w_slow) v *= noise_scale;
    }
    copy_matrix_top_left(
        src.w_slow, src.out_dim, src.in_dim,
        dst.w_slow, dst.out_dim, dst.in_dim,
        zero_new_rows, zero_new_cols
    );
    copy_matrix_top_left(
        src.w_plastic, src.out_dim, src.in_dim,
        dst.w_plastic, dst.out_dim, dst.in_dim,
        true, true
    );

    // Map 4x4 block Metaplasticity Shield Omega into matching top-left blocks
    const int r_copy = std::min(src.out_dim, dst.out_dim);
    const int c_copy = std::min(src.in_dim, dst.in_dim);
    for (int r = 0; r < r_copy; ++r) {
        for (int c = 0; c < c_copy; ++c) {
            const int s_blk = (r * src.in_dim + c) / src.omega_block;
            const int d_blk = (r * dst.in_dim + c) / dst.omega_block;
            dst.omega[static_cast<size_t>(d_blk)] = std::max(
                dst.omega[static_cast<size_t>(d_blk)],
                src.omega[static_cast<size_t>(s_blk)]
            );
        }
    }

    const int pg_copy = std::min(static_cast<int>(src.plastic_gain.size()), static_cast<int>(dst.plastic_gain.size()));
    for (int i = 0; i < pg_copy; ++i) {
        dst.plastic_gain[static_cast<size_t>(i)] = src.plastic_gain[static_cast<size_t>(i)];
    }
    dst.quant_valid = false;
}

static void grow_plain_linear(
    const fozen::PlainLinear& src,
    fozen::PlainLinear& dst,
    bool zero_new_rows,
    bool zero_new_cols
) {
    copy_matrix_top_left(
        src.w, src.out_dim, src.in_dim,
        dst.w, dst.out_dim, dst.in_dim,
        zero_new_rows, zero_new_cols
    );
    if (src.has_bias && dst.has_bias) {
        const int b_copy = std::min(static_cast<int>(src.b.size()), static_cast<int>(dst.b.size()));
        for (int i = 0; i < b_copy; ++i) dst.b[static_cast<size_t>(i)] = src.b[static_cast<size_t>(i)];
    }
}

static void grow_dual_ffn_cols(
    const fozen::DualLinear& src,
    fozen::DualLinear& dst,
    int n_cols,
    bool split_rows,
    bool split_cols,
    bool zero_new_rows,
    bool zero_new_cols,
    float noise_scale
) {
    if (noise_scale > 0.0f) {
        for (float& v : dst.w_slow) v *= noise_scale;
    }
    const int src_col_r = split_rows ? (src.out_dim / n_cols) : src.out_dim;
    const int dst_col_r = split_rows ? (dst.out_dim / n_cols) : dst.out_dim;
    const int src_col_c = split_cols ? (src.in_dim / n_cols) : src.in_dim;
    const int dst_col_c = split_cols ? (dst.in_dim / n_cols) : dst.in_dim;

    const int rc_blocks = split_rows ? n_cols : 1;
    const int cc_blocks = split_cols ? n_cols : 1;

    if (zero_new_rows || zero_new_cols) {
        // Zero entire matrix first if zeroing any new regions, or selectively zero non-copied blocks
        for (int rb = 0; rb < rc_blocks; ++rb) {
            const int r_base_d = rb * dst_col_r;
            const int r_base_s = rb * src_col_r;
            const int r_copy = std::min(src_col_r, dst_col_r);
            for (int r = 0; r < dst_col_r; ++r) {
                const int dr = r_base_d + r;
                if (r >= r_copy) {
                    if (zero_new_rows) {
                        std::memset(dst.w_slow.data() + dr * dst.in_dim, 0, static_cast<size_t>(dst.in_dim) * sizeof(float));
                    }
                    continue;
                }
                const int sr = r_base_s + r;
                for (int cb = 0; cb < cc_blocks; ++cb) {
                    const int c_base_d = cb * dst_col_c;
                    const int c_base_s = cb * src_col_c;
                    const int c_copy = std::min(src_col_c, dst_col_c);
                    std::memcpy(
                        dst.w_slow.data() + dr * dst.in_dim + c_base_d,
                        src.w_slow.data() + sr * src.in_dim + c_base_s,
                        static_cast<size_t>(c_copy) * sizeof(float)
                    );
                    if (zero_new_cols && dst_col_c > c_copy) {
                        std::memset(
                            dst.w_slow.data() + dr * dst.in_dim + c_base_d + c_copy,
                            0,
                            static_cast<size_t>(dst_col_c - c_copy) * sizeof(float)
                        );
                    }
                }
            }
        }
    } else {
        for (int rb = 0; rb < rc_blocks; ++rb) {
            const int r_copy = std::min(src_col_r, dst_col_r);
            for (int r = 0; r < r_copy; ++r) {
                const int dr = rb * dst_col_r + r;
                const int sr = rb * src_col_r + r;
                for (int cb = 0; cb < cc_blocks; ++cb) {
                    const int c_copy = std::min(src_col_c, dst_col_c);
                    std::memcpy(
                        dst.w_slow.data() + dr * dst.in_dim + cb * dst_col_c,
                        src.w_slow.data() + sr * src.in_dim + cb * src_col_c,
                        static_cast<size_t>(c_copy) * sizeof(float)
                    );
                }
            }
        }
    }

    std::fill(dst.w_plastic.begin(), dst.w_plastic.end(), 0.0f);
    for (int rb = 0; rb < rc_blocks; ++rb) {
        const int r_copy = std::min(src_col_r, dst_col_r);
        for (int r = 0; r < r_copy; ++r) {
            const int dr = rb * dst_col_r + r;
            const int sr = rb * src_col_r + r;
            for (int cb = 0; cb < cc_blocks; ++cb) {
                const int c_copy = std::min(src_col_c, dst_col_c);
                std::memcpy(
                    dst.w_plastic.data() + dr * dst.in_dim + cb * dst_col_c,
                    src.w_plastic.data() + sr * src.in_dim + cb * src_col_c,
                    static_cast<size_t>(c_copy) * sizeof(float)
                );
            }
        }
    }
    const int pg_copy = std::min(static_cast<int>(src.plastic_gain.size()), static_cast<int>(dst.plastic_gain.size()));
    for (int i = 0; i < pg_copy; ++i) dst.plastic_gain[static_cast<size_t>(i)] = src.plastic_gain[static_cast<size_t>(i)];
    dst.quant_valid = false;
}

static void zero_dual_for_identity(fozen::DualLinear& dl) {
    std::fill(dl.w_slow.begin(), dl.w_slow.end(), 0.0f);
    std::fill(dl.w_plastic.begin(), dl.w_plastic.end(), 0.0f);
    dl.quant_valid = false;
}

} // namespace

extern "C" {

FozenModel* fozen_grow_model(const FozenModel* src, const FozenConfig* new_cfg, uint64_t seed) {
    if (!src || !new_cfg) return nullptr;
    const auto& scfg = src->impl.cfg;
    const auto& dcfg = *new_cfg;

    if (dcfg.vocab_size != scfg.vocab_size ||
        dcfg.emb_rank != scfg.emb_rank ||
        dcfg.d_model < scfg.d_model ||
        dcfg.n_layers < scfg.n_layers ||
        dcfg.d_ff < scfg.d_ff ||
        dcfg.n_heads < scfg.n_heads ||
        dcfg.use_swiglu != scfg.use_swiglu) {
        return nullptr;
    }

    FozenModel* dst = fozen_create(&dcfg, seed);
    if (!dst) return nullptr;

    auto& simp = src->impl;
    auto& dimp = dst->impl;
    dimp.step_count = simp.step_count;

    // 1. Preserve embeddings exactly; zero new d_model rows of emb_proj so h_in[d_old:] = 0
    dimp.emb_table = simp.emb_table;
    if (dcfg.emb_rank > 0) {
        copy_matrix_top_left(
            simp.emb_proj, scfg.d_model, scfg.emb_rank,
            dimp.emb_proj, dcfg.d_model, dcfg.emb_rank,
            true, true
        );
    }

    // RMSNorm scaling factor preserving exact values on [:d_old] when h[d_old:] == 0:
    // rms(x_new) = rms(x_old) * sqrt(d_old / d_new) -> scale norm[:d_old] by sqrt(d_old / d_new)
    const float rms_scale = std::sqrt(static_cast<float>(scfg.d_model) / static_cast<float>(dcfg.d_model));
    std::fill(dimp.final_norm.begin(), dimp.final_norm.end(), 0.0f);
    for (int i = 0; i < scfg.d_model; ++i) {
        dimp.final_norm[static_cast<size_t>(i)] = simp.final_norm[static_cast<size_t>(i)] * rms_scale;
    }

    // Preserve MTP & Ponder Gate cleanly
    grow_plain_linear(simp.mtp_down, dimp.mtp_down, false, true);
    grow_plain_linear(simp.mtp_up, dimp.mtp_up, true, false);
    grow_plain_linear(simp.ponder_gate, dimp.ponder_gate, false, true);

    // 2. Grow existing layers (Net2Wider) & initialize new layers as zero-residual identity (Net2Deeper)
    for (int l = 0; l < dcfg.n_layers; ++l) {
        auto& dly = dimp.layers[static_cast<size_t>(l)];

        if (l < scfg.n_layers) {
            const auto& sly = simp.layers[static_cast<size_t>(l)];
            // Only grow matching layer types cleanly; if attn_every alignment shifts a layer type, skip invalid mismatch
            if (sly.is_attn != dly.is_attn) {
                fozen_free(dst);
                return nullptr;
            }

            std::fill(dly.norm1.begin(), dly.norm1.end(), 1.0f);
            std::fill(dly.norm2.begin(), dly.norm2.end(), 1.0f);
            for (int i = 0; i < scfg.d_model; ++i) {
                dly.norm1[static_cast<size_t>(i)] = sly.norm1[static_cast<size_t>(i)] * rms_scale;
                dly.norm2[static_cast<size_t>(i)] = sly.norm2[static_cast<size_t>(i)] * rms_scale;
            }

            // Mixer: zero new output rows of wv and wo so step-0 mixer output on new channels is identically 0,
            // while small non-zero wo[:, d_old:] allows gradients to flow immediately into wv on step 1.
            grow_dual_linear(sly.wq, dly.wq, false, false, 0.05f);
            grow_dual_linear(sly.wk, dly.wk, false, false, 0.05f);
            grow_dual_linear(sly.wv, dly.wv, true, false, 0.05f);
            grow_dual_linear(sly.wo, dly.wo, true, false, 0.05f);

            // FFN: preserve exact per-column layout when n_columns is unchanged, zeroing new w_up rows and w_down rows
            if (sly.n_columns == dly.n_columns && sly.kwta_k == dly.kwta_k) {
                if (dly.use_swiglu) {
                    grow_dual_ffn_cols(sly.w_gate, dly.w_gate, dly.n_columns, true, false, false, false, 0.05f);
                }
                grow_dual_ffn_cols(sly.w_up, dly.w_up, dly.n_columns, true, false, true, false, 0.05f);
                grow_dual_ffn_cols(sly.w_down, dly.w_down, dly.n_columns, false, true, true, false, 0.05f);
            } else {
                if (dly.use_swiglu) {
                    grow_dual_linear(sly.w_gate, dly.w_gate, false, false, 0.05f);
                }
                grow_dual_linear(sly.w_up, dly.w_up, true, false, 0.05f);
                grow_dual_linear(sly.w_down, dly.w_down, true, false, 0.05f);
            }

            // Predictive coding head
            grow_plain_linear(sly.pc_down, dly.pc_down, false, true);
            grow_plain_linear(sly.pc_up, dly.pc_up, true, false);

            // Column thresholds: preserve old columns; start new columns suppressed (+1.0) so step-0 k-WTA selects identical columns,
            // then homeostatic fatigue gradually lowers theta on unused columns.
            const float col_ratio = (sly.n_columns == dly.n_columns)
                ? (static_cast<float>(sly.d_ff / sly.n_columns) / static_cast<float>(dly.d_ff / dly.n_columns))
                : 1.0f;
            for (int c = 0; c < std::min(sly.n_columns, dly.n_columns); ++c) {
                dly.theta[static_cast<size_t>(c)] = sly.theta[static_cast<size_t>(c)] * col_ratio;
            }
            for (int c = sly.n_columns; c < dly.n_columns; ++c) {
                dly.theta[static_cast<size_t>(c)] = 1.0f;
            }

            if (!sly.is_attn) {
                grow_plain_linear(sly.w_tau, dly.w_tau, false, true);
                grow_plain_linear(sly.w_beta, dly.w_beta, false, true);
                for (int h = 0; h < std::min(sly.n_heads, dly.n_heads); ++h) {
                    const int dh2 = sly.d_head * sly.d_head;
                    if (sly.d_head == dly.d_head) {
                        std::memcpy(
                            dly.lpss_state.data() + h * dh2,
                            sly.lpss_state.data() + h * dh2,
                            static_cast<size_t>(dh2) * sizeof(float)
                        );
                    }
                }
            } else {
                dly.lm_count = std::min(sly.lm_count, dly.n_landmarks);
                for (int m = 0; m < dly.lm_count; ++m) {
                    std::memcpy(dly.lm_k.data() + m * dly.d_model, sly.lm_k.data() + m * sly.d_model, static_cast<size_t>(sly.d_model) * sizeof(float));
                    std::memcpy(dly.lm_v.data() + m * dly.d_model, sly.lm_v.data() + m * sly.d_model, static_cast<size_t>(sly.d_model) * sizeof(float));
                    dly.lm_salience[static_cast<size_t>(m)] = sly.lm_salience[static_cast<size_t>(m)];
                }
            }
        } else {
            // Net2Deeper: zero output projections (wo, w_down) so step-0 is exact identity even with value_res,
            // while non-zero inputs/mixers/up enable immediate gradient flow on step 1.
            zero_dual_for_identity(dly.wo);
            zero_dual_for_identity(dly.w_down);
            std::fill(dly.pc_up.w.begin(), dly.pc_up.w.end(), 0.0f);
        }
    }

    // 3. Preserve episodic buffer
    dimp.episodes = simp.episodes;
    dimp.ep_write_idx = simp.ep_write_idx;
    return dst;
}

} // extern "C"
