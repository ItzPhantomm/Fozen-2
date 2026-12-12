#include "fozen/fozen.h"
#include "fozen/model_internal.hpp"
#include "fozen/neon_kernels.hpp"

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <vector>

namespace {

constexpr uint32_t FZN_MAGIC_V2 = 0x324E5A46u; // "FZN2"
constexpr uint32_t FZN_MAGIC_V3 = 0x334E5A46u; // "FZN3" (supports compact FP16 + SwiGLU/factorized emb)
constexpr uint32_t FZN_VERSION = 2u;

struct LegacyFozenConfigV1 {
    int32_t vocab_size;
    int32_t d_model;
    int32_t n_layers;
    int32_t n_heads;
    int32_t d_ff;
    int32_t n_columns;
    int32_t kwta_k;
    int32_t attn_every;
    int32_t window_size;
    int32_t n_landmarks;
    int32_t pc_rank;
    int32_t mtp_rank;
    int32_t omega_block;
    int32_t max_ponder;
    float plastic_alpha;
    float plastic_lr;
    float plastic_decay;
    float oja_decay;
    float omega_beta;
    float ponder_threshold;
    float landmark_threshold;
    float pc_loss_weight;
    float mtp_loss_weight;
};

static FozenConfig upgrade_legacy_cfg(const LegacyFozenConfigV1& old) {
    FozenConfig c = fozen_default_config();
    c.vocab_size = old.vocab_size;
    c.emb_rank = 0;
    c.d_model = old.d_model;
    c.n_layers = old.n_layers;
    c.n_heads = old.n_heads;
    c.d_ff = old.d_ff;
    c.n_columns = old.n_columns;
    c.kwta_k = old.kwta_k;
    c.attn_every = old.attn_every;
    c.window_size = old.window_size;
    c.n_landmarks = old.n_landmarks;
    c.pc_rank = old.pc_rank;
    c.mtp_rank = old.mtp_rank;
    c.omega_block = old.omega_block;
    c.max_ponder = old.max_ponder;
    c.use_swiglu = 0;
    c.use_qk_norm = 0;
    c.use_value_res = 0;
    c.plastic_alpha = old.plastic_alpha;
    c.plastic_lr = old.plastic_lr;
    c.plastic_decay = old.plastic_decay;
    c.oja_decay = old.oja_decay;
    c.omega_beta = old.omega_beta;
    c.ponder_threshold = old.ponder_threshold;
    c.landmark_threshold = old.landmark_threshold;
    c.pc_loss_weight = old.pc_loss_weight;
    c.mtp_loss_weight = old.mtp_loss_weight;
    return c;
}

static inline uint16_t f32_to_f16(float f) {
    uint32_t x;
    std::memcpy(&x, &f, 4);
    uint32_t sign = (x >> 16) & 0x8000u;
    int32_t exp = static_cast<int32_t>((x >> 23) & 0xFFu) - 127 + 15;
    uint32_t mant = x & 0x7FFFFFu;
    if (exp <= 0) {
        if (exp < -10) return static_cast<uint16_t>(sign);
        mant = (mant | 0x800000u) >> (1 - exp);
        return static_cast<uint16_t>(sign | ((mant + 0x1000u) >> 13));
    }
    if (exp >= 31) {
        return static_cast<uint16_t>(sign | 0x7BFFu); // clamp to max finite fp16
    }
    uint32_t rounded = ((static_cast<uint32_t>(exp) << 10) | (mant >> 13));
    if (mant & 0x1000u) rounded += 1u;
    return static_cast<uint16_t>(sign | std::min<uint32_t>(rounded, 0x7BFFu));
}

static inline float f16_to_f32(uint16_t h) {
    uint32_t sign = static_cast<uint32_t>(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1Fu;
    uint32_t mant = h & 0x3FFu;
    uint32_t out = 0;
    if (exp == 0) {
        if (mant == 0) {
            out = sign;
        } else {
            exp = 127 - 14;
            while ((mant & 0x400u) == 0) {
                mant <<= 1;
                exp--;
            }
            mant &= 0x3FFu;
            out = sign | (exp << 23) | (mant << 13);
        }
    } else if (exp == 31) {
        out = sign | 0x7F800000u | (mant << 13);
    } else {
        out = sign | ((exp + 127 - 15) << 23) | (mant << 13);
    }
    float f;
    std::memcpy(&f, &out, 4);
    return f;
}

template <typename T>
bool write_pod(std::FILE* f, const T& v) {
    return std::fwrite(&v, sizeof(T), 1, f) == 1;
}

template <typename T>
bool read_pod(std::FILE* f, T& v) {
    return std::fread(&v, sizeof(T), 1, f) == 1;
}

bool write_vec_f32(std::FILE* f, const std::vector<float>& vec) {
    uint32_t sz = static_cast<uint32_t>(vec.size());
    if (!write_pod(f, sz)) return false;
    if (sz == 0) return true;
    return std::fwrite(vec.data(), sizeof(float), sz, f) == sz;
}

bool write_vec_weights(std::FILE* f, const std::vector<float>& vec, bool fp16) {
    if (!fp16) return write_vec_f32(f, vec);
    uint32_t sz = static_cast<uint32_t>(vec.size());
    if (!write_pod(f, sz)) return false;
    if (sz == 0) return true;
    std::vector<uint16_t> buf(sz);
    for (uint32_t i = 0; i < sz; ++i) buf[i] = f32_to_f16(vec[i]);
    return std::fwrite(buf.data(), sizeof(uint16_t), sz, f) == sz;
}

bool read_vec_f32(std::FILE* f, std::vector<float>& vec) {
    uint32_t sz = 0;
    if (!read_pod(f, sz)) return false;
    vec.resize(sz);
    if (sz == 0) return true;
    return std::fread(vec.data(), sizeof(float), sz, f) == sz;
}

bool read_vec_weights(std::FILE* f, std::vector<float>& vec, bool fp16) {
    if (!fp16) return read_vec_f32(f, vec);
    uint32_t sz = 0;
    if (!read_pod(f, sz)) return false;
    vec.resize(sz);
    if (sz == 0) return true;
    std::vector<uint16_t> buf(sz);
    if (std::fread(buf.data(), sizeof(uint16_t), sz, f) != sz) return false;
    for (uint32_t i = 0; i < sz; ++i) vec[i] = f16_to_f32(buf[i]);
    return true;
}

bool write_dual(std::FILE* f, const fozen::DualLinear& dl, bool fp16) {
    return write_vec_weights(f, dl.w_slow, fp16) &&
           write_vec_weights(f, dl.w_plastic, fp16) &&
           write_vec_f32(f, dl.omega) &&
           write_vec_f32(f, dl.plastic_gain);
}

bool read_dual(std::FILE* f, fozen::DualLinear& dl, bool fp16) {
    return read_vec_weights(f, dl.w_slow, fp16) &&
           read_vec_weights(f, dl.w_plastic, fp16) &&
           read_vec_f32(f, dl.omega) &&
           read_vec_f32(f, dl.plastic_gain);
}

bool write_plain(std::FILE* f, const fozen::PlainLinear& pl) {
    if (!write_vec_f32(f, pl.w)) return false;
    if (pl.has_bias && !write_vec_f32(f, pl.b)) return false;
    return true;
}

bool read_plain(std::FILE* f, fozen::PlainLinear& pl) {
    if (!read_vec_f32(f, pl.w)) return false;
    if (pl.has_bias && !read_vec_f32(f, pl.b)) return false;
    return true;
}

} // namespace

extern "C" {

int fozen_save_compact(const FozenModel* m, const char* path, int fp16_weights) {
    if (!m || !path) return -1;
    std::FILE* f = std::fopen(path, "wb");
    if (!f) return -2;

    const auto& impl = m->impl;
    const bool fp16 = (fp16_weights != 0);
    const uint8_t flags = fp16 ? 1u : 0u;

    bool ok = write_pod(f, FZN_MAGIC_V3) &&
              write_pod(f, FZN_VERSION) &&
              write_pod(f, flags) &&
              write_pod(f, impl.cfg) &&
              write_pod(f, impl.step_count) &&
              write_vec_weights(f, impl.emb_table, fp16) &&
              write_vec_weights(f, impl.emb_proj, fp16) &&
              write_vec_f32(f, impl.final_norm) &&
              write_plain(f, impl.mtp_down) &&
              write_plain(f, impl.mtp_up) &&
              write_plain(f, impl.ponder_gate);

    for (const auto& ly : impl.layers) {
        if (!ok) break;
        ok = write_vec_f32(f, ly.norm1) &&
             write_vec_f32(f, ly.norm2) &&
             write_dual(f, ly.wq, fp16) &&
             write_dual(f, ly.wk, fp16) &&
             write_dual(f, ly.wv, fp16) &&
             write_dual(f, ly.wo, fp16) &&
             write_dual(f, ly.w_up, fp16) &&
             (!ly.use_swiglu || write_dual(f, ly.w_gate, fp16)) &&
             write_dual(f, ly.w_down, fp16) &&
             write_plain(f, ly.pc_down) &&
             write_plain(f, ly.pc_up) &&
             write_vec_f32(f, ly.theta) &&
             write_vec_f32(f, ly.prev_pc_pred) &&
             write_pod(f, ly.has_prev_pc);

        if (ok && !ly.is_attn) {
            ok = write_plain(f, ly.w_tau) &&
                 write_plain(f, ly.w_beta) &&
                 write_vec_f32(f, ly.lpss_state);
        } else if (ok && ly.is_attn) {
            ok = write_vec_f32(f, ly.kv_k) &&
                 write_vec_f32(f, ly.kv_v) &&
                 write_pod(f, ly.kv_pos) &&
                 write_pod(f, ly.kv_len) &&
                 write_pod(f, ly.tok_step) &&
                 write_vec_f32(f, ly.lm_k) &&
                 write_vec_f32(f, ly.lm_v) &&
                 write_vec_f32(f, ly.lm_salience) &&
                 write_pod(f, ly.lm_count);
        }
    }

    if (ok) {
        uint32_t n_ep = static_cast<uint32_t>(impl.episodes.size());
        ok = write_pod(f, n_ep) && write_pod(f, impl.ep_write_idx);
        for (const auto& ep : impl.episodes) {
            if (!ok) break;
            uint32_t tlen = static_cast<uint32_t>(ep.tokens.size());
            ok = write_pod(f, ep.avg_surprise) && write_pod(f, tlen);
            if (ok && tlen > 0) {
                ok = std::fwrite(ep.tokens.data(), sizeof(uint16_t), tlen, f) == tlen;
            }
        }
    }

    std::fclose(f);
    return ok ? 0 : -3;
}

int fozen_save(const FozenModel* m, const char* path) {
    return fozen_save_compact(m, path, 0);
}

FozenModel* fozen_load(const char* path) {
    if (!path) return nullptr;
    std::FILE* f = std::fopen(path, "rb");
    if (!f) return nullptr;

    uint32_t magic = 0, version = 0;
    if (!read_pod(f, magic) || !read_pod(f, version)) {
        std::fclose(f);
        return nullptr;
    }

    FozenConfig cfg{};
    bool fp16 = false;
    bool is_v3 = false;

    if (magic == FZN_MAGIC_V2 && version == 1u) {
        LegacyFozenConfigV1 lcfg{};
        if (!read_pod(f, lcfg)) { std::fclose(f); return nullptr; }
        cfg = upgrade_legacy_cfg(lcfg);
    } else if (magic == FZN_MAGIC_V3 && version == FZN_VERSION) {
        uint8_t flags = 0;
        if (!read_pod(f, flags) || !read_pod(f, cfg)) { std::fclose(f); return nullptr; }
        fp16 = (flags & 1u) != 0;
        is_v3 = true;
    } else {
        std::fclose(f);
        return nullptr;
    }

    FozenModel* m = fozen_create(&cfg, 1);
    if (!m) { std::fclose(f); return nullptr; }

    auto& impl = m->impl;
    bool ok = read_pod(f, impl.step_count) &&
              read_vec_weights(f, impl.emb_table, fp16) &&
              (!is_v3 || read_vec_weights(f, impl.emb_proj, fp16)) &&
              read_vec_f32(f, impl.final_norm) &&
              read_plain(f, impl.mtp_down) &&
              read_plain(f, impl.mtp_up) &&
              read_plain(f, impl.ponder_gate);

    for (auto& ly : impl.layers) {
        if (!ok) break;
        ok = read_vec_f32(f, ly.norm1) &&
             read_vec_f32(f, ly.norm2) &&
             read_dual(f, ly.wq, fp16) &&
             read_dual(f, ly.wk, fp16) &&
             read_dual(f, ly.wv, fp16) &&
             read_dual(f, ly.wo, fp16) &&
             read_dual(f, ly.w_up, fp16) &&
             (!ly.use_swiglu || read_dual(f, ly.w_gate, fp16)) &&
             read_dual(f, ly.w_down, fp16) &&
             read_plain(f, ly.pc_down) &&
             read_plain(f, ly.pc_up) &&
             read_vec_f32(f, ly.theta) &&
             read_vec_f32(f, ly.prev_pc_pred) &&
             read_pod(f, ly.has_prev_pc);

        if (ok && !ly.is_attn) {
            ok = read_plain(f, ly.w_tau) &&
                 read_plain(f, ly.w_beta) &&
                 read_vec_f32(f, ly.lpss_state);
        } else if (ok && ly.is_attn) {
            ok = read_vec_f32(f, ly.kv_k) &&
                 read_vec_f32(f, ly.kv_v) &&
                 read_pod(f, ly.kv_pos) &&
                 read_pod(f, ly.kv_len) &&
                 read_pod(f, ly.tok_step) &&
                 read_vec_f32(f, ly.lm_k) &&
                 read_vec_f32(f, ly.lm_v) &&
                 read_vec_f32(f, ly.lm_salience) &&
                 read_pod(f, ly.lm_count);
        }
    }

    if (ok) {
        uint32_t n_ep = 0;
        if (read_pod(f, n_ep) && read_pod(f, impl.ep_write_idx)) {
            impl.episodes.resize(n_ep);
            for (uint32_t i = 0; i < n_ep; ++i) {
                uint32_t tlen = 0;
                if (!read_pod(f, impl.episodes[i].avg_surprise) || !read_pod(f, tlen)) {
                    ok = false;
                    break;
                }
                impl.episodes[i].tokens.resize(tlen);
                if (tlen > 0 && std::fread(impl.episodes[i].tokens.data(), sizeof(uint16_t), tlen, f) != tlen) {
                    ok = false;
                    break;
                }
            }
        }
    }

    std::fclose(f);
    if (!ok) {
        fozen_free(m);
        return nullptr;
    }
    return m;
}

} // extern "C"
