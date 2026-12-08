#pragma once

/*
 * Status codes returned by Ramen 4 deep API functions.
 */
enum ramen_4_deep_status {
    ramen_4_deep_status_success = 0,
    ramen_4_deep_status_invalid_argument = 1,
    ramen_4_deep_status_unsupported_argument = 2,
    ramen_4_deep_status_invalid_state = 3,
    ramen_4_deep_status_io_error = 4,
    ramen_4_deep_status_insufficient_memory = 5,
    ramen_4_deep_status_insufficient_resources = 6,
    ramen_4_deep_status_unsupported_system = 7,
    ramen_4_deep_status_context_overflow = 8,
};

enum ramen_4_deep_special_token {
    ramen_4_deep_special_token_invalid = 0,
    ramen_4_deep_special_token_return = 1,
    ramen_4_deep_special_token_start = 2,
    ramen_4_deep_special_token_message = 3,
    ramen_4_deep_special_token_end = 4,
    ramen_4_deep_special_token_refusal = 5,
    ramen_4_deep_special_token_constrain = 6,
    ramen_4_deep_special_token_channel = 7,
    ramen_4_deep_special_token_call = 8,
    ramen_4_deep_special_token_untrusted = 9,
    ramen_4_deep_special_token_end_untrusted = 10,
    ramen_4_deep_special_token_max,
};

/*
 * Model object is an opaque container comprised of:
 * - Weights
 * - Temporary buffers required to run the model
 * - Any other resources requires to run the model
 */
typedef struct ramen_4_deep_model* ramen_4_deep_model_t;

typedef struct ramen_4_deep_tokenizer* ramen_4_deep_tokenizer_t;

/*
 * Context is an opaque container comprised of:
 * - Input tokens
 * - Distribution over the output tokens
 * - KV cache
 *
 * Multiple contexts can be created and used with the same model.
 */
typedef struct ramen_4_deep_context* ramen_4_deep_context_t;

/*
 * Sampler is an opaque container for sampling parameters:
 * - Temperature
 * - Top-p (nucleus sampling)
 * - Frequency penalty
 * - Presence penalty
 *
 * Multiple samplers can be created and used with the same context.
 */
typedef struct ramen_4_deep_sampler* ramen_4_deep_sampler_t;
