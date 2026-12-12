#ifndef FOZEN_H
#define FOZEN_H

#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define FOZEN_MODE_PRETRAIN         0
#define FOZEN_MODE_FINETUNE_FULL    1
#define FOZEN_MODE_FINETUNE_PLASTIC 2
#define FOZEN_MODE_FINETUNE_HYBRID  3

typedef struct {
    int32_t vocab_size;       /* Default: 2048 (or 512 legacy) */
    int32_t emb_rank;         /* Factorized embedding rank (e.g. 64; 0 = direct V x d_model) */
    int32_t d_model;          /* Default: 128 (grows 128 -> 192 -> 256 -> 320) */
    int32_t n_layers;         /* Default: 8 (grows 8 -> 12 -> 16 -> 20) */
    int32_t n_heads;          /* Default: 4 (d_head = 32) */
    int32_t d_ff;             /* Default: 128 with SwiGLU (or 192 legacy) */
    int32_t n_columns;        /* Default: 4 (col_dim = 32) */
    int32_t kwta_k;           /* Active columns */
    int32_t attn_every;       /* Default: 4 (3:1 LPSS to Attention ratio) */
    int32_t window_size;      /* Default: 128 */
    int32_t n_landmarks;      /* Default: 32 */
    int32_t pc_rank;          /* Default: 8 */
    int32_t mtp_rank;         /* Default: 64 */
    int32_t omega_block;      /* Default: 16 */
    int32_t max_ponder;       /* Default: 1 */
    int32_t use_swiglu;       /* 1 = SwiGLU k-WTA FFN, 0 = legacy single-up FFN */
    int32_t use_qk_norm;      /* 1 = parameter-free head RMSNorm on Q, K in attention */
    int32_t use_value_res;    /* 1 = Value residual from layer 0 */

    float plastic_alpha;      /* Default: 0.35 */
    float plastic_lr;         /* Default: 0.015 */
    float plastic_decay;      /* Default: 0.96 */
    float oja_decay;          /* Default: 0.001 */
    float omega_beta;         /* Default: 4.0 */
    float ponder_threshold;   /* Default: 0.45 */
    float landmark_threshold; /* Default: 0.35 */
    float pc_loss_weight;     /* Default: 0.05 */
    float mtp_loss_weight;    /* Default: 0.20 */
    float value_res_scale;    /* Default: 0.25 */
} FozenConfig;

typedef struct {
    int64_t slow_params;
    int64_t plastic_params;
    int64_t total_params;
    int64_t plastic_synapses;
    int64_t omega_params;
    int64_t working_state_params;
    int64_t landmark_params;
    int64_t homeostatic_params;
} FozenParamStats;

typedef struct {
    float surprise;
    float ponder_steps;
    float active_sparsity;
    float plastic_delta_norm;
    float landmark_writes;
    float elapsed_ms;
} FozenTelemetry;

typedef struct {
    int32_t mode;
    int32_t reset_state_per_seq;
    int32_t update_plastic_live;
    int32_t record_episodes;
    float lr;
    float weight_decay;
    float grad_clip;
    float beta1;
    float beta2;
    float eps;
} FozenTrainOpts;

typedef struct {
    float lm_loss;
    float mtp_loss;
    float pc_loss;
    float total_loss;
    float token_acc;
    float avg_surprise;
    float grad_norm;
    double elapsed_ms;
    int64_t valid_tokens;
} FozenTrainStats;

typedef struct {
    int32_t replayed_episodes;
    float avg_plastic_norm_before;
    float avg_plastic_norm_after;
    float avg_omega;
    double elapsed_ms;
} FozenSleepStats;

typedef struct FozenModel FozenModel;

FozenConfig fozen_default_config(void);
FozenConfig fozen_nano_config(void);
void fozen_count_params_cfg(const FozenConfig* cfg, FozenParamStats* out);

FozenModel* fozen_create(const FozenConfig* cfg, uint64_t seed);
void fozen_free(FozenModel* m);
int fozen_save(const FozenModel* m, const char* path);
int fozen_save_compact(const FozenModel* m, const char* path, int fp16_weights);
FozenModel* fozen_load(const char* path);

/**
 * Function-preserving Net2Wider + Net2Deeper upgrade from an existing model.
 * Preserves learned weights, plastic synapses, Omega shields, and episodes.
 */
FozenModel* fozen_grow_model(const FozenModel* src, const FozenConfig* new_cfg, uint64_t seed);

void fozen_get_config(const FozenModel* m, FozenConfig* out);
void fozen_param_counts(const FozenModel* m, FozenParamStats* out);
void fozen_reset_fast_state(FozenModel* m);
void fozen_reset_all_plastic(FozenModel* m);
int32_t fozen_episodic_count(const FozenModel* m);
void fozen_quantize_fast(FozenModel* m, int enable);

int fozen_forward_token(
    FozenModel* m,
    uint16_t token,
    float reward_signal,
    int plastic_update,
    float* out_logits,
    float* out_mtp_logits,
    FozenTelemetry* out_tel
);

int fozen_apply_reward(FozenModel* m, float reward);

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
);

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
);

int fozen_train_batch(
    FozenModel* m,
    const uint16_t* input_ids,
    const int32_t* target_ids,
    int batch_size,
    int seq_len,
    const FozenTrainOpts* opts,
    FozenTrainStats* out_stats
);

int fozen_eval_batch(
    FozenModel* m,
    const uint16_t* input_ids,
    const int32_t* target_ids,
    int batch_size,
    int seq_len,
    int update_plastic,
    FozenTrainStats* out_stats
);

int fozen_score_sequence(
    FozenModel* m,
    const uint16_t* tokens,
    int seq_len,
    float* out_avg_nll,
    float* out_total_logprob
);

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
);

int fozen_debug_layer_stats(
    const FozenModel* m,
    float* out_slow_norm,
    float* out_plastic_norm,
    float* out_omega_mean,
    float* out_state_norm
);

int fozen_debug_compute_grads(
    FozenModel* m,
    const uint16_t* input_ids,
    const int32_t* target_ids,
    int batch_size,
    int seq_len,
    int mode,
    FozenTrainStats* out_stats
);

#ifdef __cplusplus
}
#endif

#endif /* FOZEN_H */
