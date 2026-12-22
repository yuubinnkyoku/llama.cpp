#include "diffusion.h"

#include "common.h"

#include "log.h"

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

static float calculate_confidence(const llama_token_data_array & cur_p,
                                  diffusion_algorithm            algorithm,
                                  std::mt19937 &                 rng) {
    switch (algorithm) {
        case DIFFUSION_ALGORITHM_CONFIDENCE_BASED:
            return cur_p.data[cur_p.selected].p;  // Selected token probability

        case DIFFUSION_ALGORITHM_ENTROPY_BASED:
            {
                float       entropy = 0.0f;
                const float epsilon = 1e-10f;
                for (size_t i = 0; i < cur_p.size; i++) {
                    float prob = cur_p.data[i].p;
                    entropy += prob * logf(prob + epsilon);
                }
                return -entropy;  // Higher entropy = lower confidence
            }

        case DIFFUSION_ALGORITHM_MARGIN_BASED:
            return (cur_p.size > 1) ? cur_p.data[0].p - cur_p.data[1].p : cur_p.data[0].p;

        case DIFFUSION_ALGORITHM_RANDOM:
            {
                std::uniform_real_distribution<float> uniform(0.0f, 1.0f);
                return uniform(rng);  // Random confidence
            }

        case DIFFUSION_ALGORITHM_ORIGIN:
            return cur_p.data[cur_p.selected].p;

        default:
            return 0.0f;
    }
}

struct diffusion_greedy_result {
    llama_token token;
    float       confidence;
    float       top1_logit;
    float       top2_logit;
};

static diffusion_greedy_result calculate_greedy_result(const float * logits, int32_t n_vocab) {
    llama_token best_id = 0;
    float       top1    = logits[0];
    float       top2    = -INFINITY;

    for (int32_t i = 1; i < n_vocab; i++) {
        const float value = logits[i];
        if (value > top1) {
            top2    = top1;
            top1    = value;
            best_id = i;
        } else if (value > top2) {
            top2 = value;
        }
    }

    double sum = 0.0;
    for (int32_t i = 0; i < n_vocab; i++) {
        sum += exp((double) logits[i] - top1);
    }

    const ggml_bf16_t confidence_bf16 = ggml_fp32_to_bf16((float) (1.0 / sum));
    return { best_id, ggml_bf16_to_fp32(confidence_bf16), top1, top2 };
}

// Unified transfer count calculation function
static int32_t calculate_transfer_count(int32_t                      step,
                                        int32_t                      total_steps,
                                        int32_t                      remaining_masked,
                                        diffusion_transfer_schedule  schedule,
                                        float                        eps,
                                        const std::vector<int32_t> & num_transfer_tokens = {}) {
    switch (schedule) {
        case DIFFUSION_TRANSFER_SCHEDULE_TIMESTEP_BASED:
            {
                float t          = 1.0f - (float) step / total_steps * (1.0f - eps);
                float s          = 1.0f - (float) (step + 1) / total_steps * (1.0f - eps);
                float p_transfer = (step < total_steps - 1) ? (1.0f - s / t) : 1.0f;
                return (int32_t) (remaining_masked * p_transfer);
            }

        case DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED:
            if (!num_transfer_tokens.empty() && step < (int32_t) num_transfer_tokens.size()) {
                return num_transfer_tokens[step];
            }
            return remaining_masked / (total_steps - step);  // Fallback

        default:
            return remaining_masked / (total_steps - step);
    }
}

static void add_gumbel_noise(float * logits, int32_t n_vocab, float temperature, std::mt19937 & rng) {
    if (temperature == 0.0f) {
        return;
    }

    std::uniform_real_distribution<double> uniform(0.0, 1.0);
    for (int32_t i = 0; i < n_vocab; i++) {
        double noise        = uniform(rng);
        // Prevent log(0)
        noise               = std::max(noise, 1e-20);
        double gumbel_noise = std::pow(-std::log(noise), temperature);
        logits[i]           = std::exp(logits[i]) / gumbel_noise;
    }
}

static std::vector<int32_t> get_num_transfer_tokens(int32_t mask_count, int32_t steps) {
    std::vector<int32_t> num_transfer_tokens(steps);

    int32_t base      = mask_count / steps;
    int32_t remainder = mask_count % steps;

    for (int32_t i = 0; i < steps; i++) {
        num_transfer_tokens[i] = base + (i < remainder ? 1 : 0);
    }

    return num_transfer_tokens;
}

void diffusion_generate(llama_context *          ctx,
                        const llama_token *      input_tokens,
                        llama_token *            output_tokens,
                        int32_t                  n_input,
                        const diffusion_params & params,
                        int32_t &                n_generated) {
    n_generated = 0;
    if (!ctx || !input_tokens || !output_tokens || n_input <= 0 || params.max_length <= n_input) {
        return;
    }

    if (params.greedy && params.temperature > 0.0f) {
        LOG_ERR("diffusion_generate: greedy mode requires temperature 0\n");
        return;
    }

    if (params.greedy && params.algorithm != DIFFUSION_ALGORITHM_CONFIDENCE_BASED) {
        LOG_ERR("diffusion_generate: greedy mode requires the confidence-based algorithm\n");
        return;
    }

    if (params.prefix_cache) {
        if (params.schedule != DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED || params.block_length <= 0) {
            LOG_ERR("diffusion_generate: prefix cache requires block-based scheduling\n");
            return;
        }
        if (params.prefix_cache_refresh < 1) {
            LOG_ERR("diffusion_generate: prefix cache requires a positive refresh interval\n");
            return;
        }
        if (params.cfg_scale > 0.0f) {
            LOG_ERR("diffusion_generate: prefix cache does not support CFG\n");
            return;
        }
        if (params.shift_logits) {
            LOG_ERR("diffusion_generate: prefix cache requires shift_logits=false\n");
            return;
        }
    }

    const llama_model * model = llama_get_model(ctx);
    const llama_token   eos_token = llama_vocab_eos(llama_model_get_vocab(model));

    // Initialize with input and pad with mask tokens
    std::copy(input_tokens, input_tokens + n_input, output_tokens);
    std::fill(output_tokens + n_input, output_tokens + params.max_length, params.mask_token_id);

    std::mt19937 rng(params.seed);

    llama_set_causal_attn(ctx, false);
    llama_memory_t memory = params.prefix_cache ? llama_get_memory(ctx) : nullptr;
    if (params.prefix_cache && memory == nullptr) {
        LOG_ERR("diffusion_generate: prefix cache requires a context memory\n");
        return;
    }

    int32_t n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    std::vector<llama_token_data> candidates(n_vocab);
    std::vector<llama_token_data> conf_candidates;
    conf_candidates.reserve(params.max_length);
    std::vector<int32_t> mask_positions;
    mask_positions.reserve(params.max_length);

    // Setup sampler chain
    struct llama_sampler * sampler = llama_sampler_chain_init(llama_sampler_chain_default_params());
    if (params.top_k > 0) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_k(params.top_k));
    }
    if (params.top_p < 1.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_top_p(params.top_p, 1));
    }
    if (params.temperature > 0.0f) {
        llama_sampler_chain_add(sampler, llama_sampler_init_temp(params.temperature));
    }
    llama_sampler_chain_add(sampler, llama_sampler_init_dist(params.seed));

    struct llama_sampler * dist_sampler = llama_sampler_init_dist(params.seed);

    common_batch batch(ctx);

    // Pre-allocate buffers for CFG if needed
    int32_t                  logits_size = n_vocab * params.max_length;
    std::vector<float>       cond_logits_buffer;
    std::vector<llama_token> un_x_buffer;
    if (params.cfg_scale > 0.0f) {
        cond_logits_buffer.resize(logits_size);
        un_x_buffer.resize(params.max_length);
    }

    // For block-based processing
    std::vector<int32_t> num_transfer_tokens;
    int32_t              num_blocks      = 1;
    int32_t              steps_per_block = params.steps;

    if (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
        GGML_ASSERT(params.max_length % params.block_length == 0);
        num_blocks = params.max_length / params.block_length;
        GGML_ASSERT(params.steps % num_blocks == 0);
        steps_per_block = params.steps / num_blocks;
    }

    std::vector<float> confidence(params.max_length);

    int64_t total_sampling_time = 0;
    int64_t total_time          = 0;
    int64_t time_start          = ggml_time_us();
    int32_t n_output_tokens     = params.max_length;
    int32_t step_early_stop_blocks = 0;
    int32_t step_early_stop_tokens = 0;
    std::vector<int32_t> step_early_stable(params.max_length, 0);
    std::vector<int32_t> step_early_prev(params.max_length, -1);
    int64_t prefix_refresh_calls = 0;
    int64_t prefix_active_calls  = 0;
    int64_t prefix_refresh_rows  = 0;
    int64_t prefix_active_rows   = 0;
    int64_t prefix_refresh_us    = 0;
    int64_t prefix_active_us     = 0;
    if (params.prefix_cache) {
        llama_perf_context_reset(ctx);
    }

    for (int block_num = 0; block_num < num_blocks; block_num++) {
        int32_t block_start = (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) ? n_input + block_num * params.block_length : 0;
        int32_t block_end   = (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) ?
                                  std::min(n_input + (block_num + 1) * params.block_length, params.max_length) :
                                  params.max_length;

        // Count masked tokens in current block for block-based processing
        if (params.schedule == DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED) {
            int32_t block_mask_count = 0;
            for (int i = block_start; i < block_end; i++) {
                if (output_tokens[i] == params.mask_token_id) {
                    block_mask_count++;
                }
            }
            if (params.step_skip_mode == 0 || steps_per_block <= 1 || block_mask_count <= 0) {
                num_transfer_tokens = get_num_transfer_tokens(block_mask_count, steps_per_block);
            } else {
                // high-noise first (mode 1) spreads transfers toward late steps;
                // low-noise first (mode 2) spreads them toward early steps.
                const double exponent = params.step_skip_mode == 1 ? 2.0 : 0.5;
                num_transfer_tokens.assign(steps_per_block, 0);
                int32_t previous_cumulative = 0;
                for (int32_t i = 0; i < steps_per_block; i++) {
                    int32_t cumulative = (int32_t) std::lround(
                        block_mask_count * std::pow((double) (i + 1) / steps_per_block, exponent));
                    cumulative = std::max(cumulative, previous_cumulative);
                    num_transfer_tokens[i] = cumulative - previous_cumulative;
                    previous_cumulative = cumulative;
                }
                num_transfer_tokens[steps_per_block - 1] += block_mask_count - previous_cumulative;
            }
            if (params.step_early_stop > 0) {
                std::fill(step_early_stable.begin(), step_early_stable.end(), 0);
                std::fill(step_early_prev.begin(), step_early_prev.end(), -1);
            }
        }

        for (int32_t step = 0; step < steps_per_block; step++) {
            int32_t global_step = block_num * steps_per_block + step;

            if (params.step_callback) {
                if (!params.step_callback(
                        global_step, params.steps, output_tokens, params.max_length, params.step_callback_user_data)) {
                    break;
                }
            }

            bool    prefix_refresh = false;
            int32_t prefix_rows    = 0;
            if (params.prefix_cache) {
                prefix_refresh = (step % params.prefix_cache_refresh) == 0;
                if (prefix_refresh) {
                    llama_memory_clear(memory, true);
                    prefix_rows = params.max_length;
                } else {
                    if (!llama_memory_seq_rm(memory, 0, block_start, block_end)) {
                        LOG_ERR("diffusion prefix-cache: failed to remove active positions\n");
                        break;
                    }
                    prefix_rows = block_end - block_start;
                }
            }

            // Setup batch
            batch.clear();
            if (params.prefix_cache && !prefix_refresh) {
                for (int32_t i = block_start; i < block_end; i++) {
                    batch.add(output_tokens[i], i, 0, true);
                }
            } else {
                for (int32_t i = 0; i < params.max_length; i++) {
                    batch.add(output_tokens[i], i, 0, true);
                }
            }

            float * logits = nullptr;

            if (params.cfg_scale > 0.0f) {
                int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("Failed to generate conditional");
                    break;
                }
                float * cond_logits_ptr = llama_get_logits(ctx);
                std::memcpy(cond_logits_buffer.data(), cond_logits_ptr, logits_size * sizeof(float));

                // Unconditional generation (mask input)
                std::copy(output_tokens, output_tokens + params.max_length, un_x_buffer.begin());
                for (int32_t i = 0; i < n_input; i++) {
                    un_x_buffer[i] = params.mask_token_id;
                }

                batch.clear();
                for (int32_t i = 0; i < params.max_length; i++) {
                    batch.add(un_x_buffer[i], i, 0, true);
                }
                ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (ret != 0) {
                    LOG_ERR("Failed to generate unconditional");
                    break;
                }
                float * uncond_logits = llama_get_logits(ctx);

                // Apply CFG
                for (int32_t i = 0; i < logits_size; i++) {
                    cond_logits_buffer[i] =
                        uncond_logits[i] + (params.cfg_scale + 1.0f) * (cond_logits_buffer[i] - uncond_logits[i]);
                }
                logits = cond_logits_buffer.data();
            } else {
                int64_t prefix_forward_start = params.prefix_cache ? ggml_time_us() : 0;
                int ret = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch.get());
                if (params.prefix_cache) {
                    const int64_t elapsed = ggml_time_us() - prefix_forward_start;
                    if (prefix_refresh) {
                        prefix_refresh_calls++;
                        prefix_refresh_rows += prefix_rows;
                        prefix_refresh_us += elapsed;
                    } else {
                        prefix_active_calls++;
                        prefix_active_rows += prefix_rows;
                        prefix_active_us += elapsed;
                    }
                }
                if (ret != 0) {
                    LOG_ERR("%s: failed to decode at step %d, ret = %d\n", __func__, global_step, ret);
                    break;
                }
                logits = llama_get_logits(ctx);
            }

            if (!logits) {
                LOG_ERR("%s: failed to get logits at step %d\n", __func__, global_step);
                break;
            }

            auto get_logits_for_pos = [&](int32_t pos) -> const float * {
                if (params.shift_logits) {
                    return pos == 0 ? logits : logits + (pos - 1) * n_vocab;
                }
                if (params.prefix_cache && !prefix_refresh) {
                    return logits + (pos - block_start) * n_vocab;
                }
                return logits + pos * n_vocab;
            };

            int64_t time_start_sampling = ggml_time_us();

            mask_positions.clear();
            for (int32_t i = 0; i < params.max_length; i++) {
                if (output_tokens[i] == params.mask_token_id) {
                    // For block-based, only consider current block
                    if (params.schedule != DIFFUSION_TRANSFER_SCHEDULE_BLOCK_BASED || (i >= block_start && i < block_end)) {
                        mask_positions.push_back(i);
                    }
                }
            }

            if (mask_positions.empty()) {
                break;
            }

            if (params.add_gumbel_noise && params.temperature > 0.0f) {
                add_gumbel_noise(logits, n_vocab, params.temperature, rng);
            }

            if (params.algorithm == DIFFUSION_ALGORITHM_ORIGIN) {
                int32_t transfer_count = calculate_transfer_count(
                    step, steps_per_block, mask_positions.size(), params.schedule, params.eps, num_transfer_tokens);
                float p_transfer = (float) transfer_count / mask_positions.size();

                for (int32_t pos : mask_positions) {
                    if (std::uniform_real_distribution<float>(0.0f, 1.0f)(rng) < p_transfer) {
                        const float * pos_logits = get_logits_for_pos(pos);
                        for (int32_t token_id = 0; token_id < n_vocab; token_id++) {
                            candidates[token_id].id    = token_id;
                            candidates[token_id].logit = pos_logits[token_id];
                            candidates[token_id].p     = 0.0f;
                        }

                        llama_token_data_array cur_p = {
                            candidates.data(),
                            (size_t) n_vocab,
                            -1,
                            false,
                        };

                        llama_sampler_apply(sampler, &cur_p);
                        output_tokens[pos] = cur_p.data[cur_p.selected].id;
                    }
                }
            } else {
                std::vector<std::pair<float, int32_t>> confidences;
                std::vector<llama_token>               sampled_tokens(mask_positions.size());
                std::vector<float>                     sampled_confidences(mask_positions.size(), 0.0f);
                std::vector<float>                     sampled_top1_logits(mask_positions.size(), 0.0f);
                std::vector<float>                     sampled_top2_logits(mask_positions.size(), 0.0f);

                for (size_t i = 0; i < mask_positions.size(); i++) {
                    int32_t       pos        = mask_positions[i];
                    const float * pos_logits = get_logits_for_pos(pos);

                    llama_token sampled_token = 0;
                    float       conf          = 0.0f;

                    if (params.greedy) {
                        const diffusion_greedy_result greedy = calculate_greedy_result(pos_logits, n_vocab);
                        sampled_token                        = greedy.token;
                        conf                                 = greedy.confidence;
                        sampled_top1_logits[i]               = greedy.top1_logit;
                        sampled_top2_logits[i]               = greedy.top2_logit;
                    } else {
                        for (int32_t token_id = 0; token_id < n_vocab; token_id++) {
                            candidates[token_id].logit = pos_logits[token_id];
                            candidates[token_id].p     = 0.0f;
                            candidates[token_id].id    = token_id;
                        }

                        llama_token_data_array cur_p = {
                            candidates.data(),
                            candidates.size(),
                            -1,
                            false,
                        };

                        llama_sampler_apply(sampler, &cur_p);
                        sampled_token = cur_p.data[cur_p.selected].id;

                        conf = calculate_confidence(cur_p, params.algorithm, rng);
                    }

                    sampled_tokens[i] = sampled_token;
                    sampled_confidences[i] = conf;
                    confidences.emplace_back(conf, i);
                }

                if (params.step_early_stop > 0) {
                    for (size_t i = 0; i < mask_positions.size(); i++) {
                        int32_t pos = mask_positions[i];
                        if (step_early_prev[pos] == sampled_tokens[i]) {
                            step_early_stable[pos]++;
                        } else {
                            step_early_stable[pos] = 1;
                        }
                        step_early_prev[pos] = sampled_tokens[i];
                    }
                }

                if (params.greedy && params.greedy_candidates_callback != nullptr) {
                    params.greedy_candidates_callback(
                        global_step, params.steps, mask_positions.data(), sampled_tokens.data(),
                        sampled_confidences.data(), sampled_top1_logits.data(), sampled_top2_logits.data(),
                        (int32_t) mask_positions.size(), params.greedy_candidates_callback_user_data);
                }

                int32_t transfer_count = calculate_transfer_count(
                    step, steps_per_block, mask_positions.size(), params.schedule, params.eps, num_transfer_tokens);

                if (transfer_count > 0) {
                    const int32_t            n_transfer = std::min(transfer_count, (int32_t) confidences.size());
                    std::vector<int32_t>     selected_positions;
                    std::vector<llama_token> selected_tokens;
                    std::vector<float>       selected_confidences;
                    std::vector<float>       selected_top1_logits;
                    std::vector<float>       selected_top2_logits;

                    if (params.alg_temp == 0.0f || params.greedy) {
                        std::partial_sort(confidences.begin(), confidences.begin() + n_transfer, confidences.end(),
                                          [](const std::pair<float, int32_t> & a, const std::pair<float, int32_t> & b) {
                                              if (a.first != b.first) {
                                                  return a.first > b.first;
                                              }
                                              return a.second < b.second;
                                          });

                        for (int32_t i = 0; i < n_transfer; i++) {
                            int32_t mask_idx   = confidences[i].second;
                            int32_t pos        = mask_positions[mask_idx];
                            output_tokens[pos] = sampled_tokens[mask_idx];

                            if (params.greedy) {
                                selected_positions.push_back(pos);
                                selected_tokens.push_back(sampled_tokens[mask_idx]);
                                selected_confidences.push_back(sampled_confidences[mask_idx]);
                                selected_top1_logits.push_back(sampled_top1_logits[mask_idx]);
                                selected_top2_logits.push_back(sampled_top2_logits[mask_idx]);
                            }
                        }
                    } else {
                        conf_candidates.clear();
                        for (size_t i = 0; i < confidences.size(); i++) {
                            float conf_logit = confidences[i].first / params.alg_temp;
                            conf_candidates.emplace_back(llama_token_data{ (int32_t) i, conf_logit, 0.0f });
                        }

                        llama_token_data_array conf_array = {
                            conf_candidates.data(),
                            conf_candidates.size(),
                            -1,
                            false,
                        };

                        for (int32_t i = 0; i < std::min(transfer_count, (int32_t) confidences.size()); i++) {
                            llama_sampler_apply(dist_sampler, &conf_array);
                            int32_t selected_idx = conf_array.selected;
                            int32_t mask_idx     = selected_idx;
                            int32_t pos          = mask_positions[mask_idx];
                            output_tokens[pos]   = sampled_tokens[mask_idx];

                            conf_candidates[selected_idx].p = 0.0f;
                            conf_array.selected             = -1;
                        }
                    }

                    if (params.greedy && params.greedy_selection_callback != nullptr) {
                        params.greedy_selection_callback(
                            global_step, params.steps, selected_positions.data(), selected_tokens.data(),
                            selected_confidences.data(), selected_top1_logits.data(), selected_top2_logits.data(),
                            (int32_t) selected_positions.size(), params.greedy_selection_callback_user_data);
                    }
                }
            }

            if (params.step_early_stop > 0) {
                int32_t remaining = 0;
                bool    all_stable = true;
                for (size_t i = 0; i < mask_positions.size(); i++) {
                    int32_t pos = mask_positions[i];
                    if (output_tokens[pos] == params.mask_token_id) {
                        remaining++;
                        if (step_early_stable[pos] < params.step_early_stop) {
                            all_stable = false;
                        }
                    }
                }
                if (remaining > 0 && all_stable) {
                    for (size_t i = 0; i < mask_positions.size(); i++) {
                        int32_t pos = mask_positions[i];
                        if (output_tokens[pos] == params.mask_token_id) {
                            output_tokens[pos] = step_early_prev[pos];
                        }
                    }
                    step_early_stop_blocks++;
                    step_early_stop_tokens += remaining;
                    LOG_INF("diffusion step early stop: block=%d step=%d k=%d finalized=%d skipped_steps=%d\n",
                            block_num, step, params.step_early_stop, remaining,
                            steps_per_block - 1 - step);
                    break;
                }
            }

            int64_t time_end_sampling = ggml_time_us();
            total_sampling_time += time_end_sampling - time_start_sampling;
        }

        // Stage A: check EOS only after all steps of this block are complete.
        if (params.early_stop) {
            bool stop_after_block = false;
            for (int32_t i = n_input; i < block_end; i++) {
                if (output_tokens[i] == eos_token) {
                    n_output_tokens   = i + 1;
                    stop_after_block = true;
                    LOG_INF("diffusion early stop: first EOS at token %d (block %d)\n", i, block_num);
                    break;
                }
            }
            if (stop_after_block) {
                break;
            }
        }
    }

    int64_t time_end = ggml_time_us();
    total_time += time_end - time_start;

    if (params.step_early_stop > 0) {
        LOG_INF("diffusion step early stop summary: k=%d blocks=%d finalized_tokens=%d\n",
                params.step_early_stop, step_early_stop_blocks, step_early_stop_tokens);
    }
    if (params.prefix_cache) {
        const llama_perf_context_data perf = llama_perf_context(ctx);
        LOG_INF("diffusion prefix-cache stats: R=%d refresh_calls=%lld refresh_rows=%lld refresh_time_ms=%.3f "
                "active_calls=%lld active_rows=%lld active_time_ms=%.3f "
                "graph_reused=%d graph_reallocs_same=%d graph_reallocs_diff=%d\n",
                params.prefix_cache_refresh,
                (long long) prefix_refresh_calls, (long long) prefix_refresh_rows, prefix_refresh_us / 1000.0,
                (long long) prefix_active_calls, (long long) prefix_active_rows, prefix_active_us / 1000.0,
                perf.n_reused, perf.n_reallocs_same, perf.n_reallocs_diff);
        llama_memory_clear(memory, true);
    }
    LOG_INF("\ntotal time: %0.2fms, time per step: %0.2fms, sampling time per step: %0.2fms\n",
            total_time / 1000.0,
            total_time / 1000.0 / params.steps,
            total_sampling_time / 1000.0 / params.steps);

    llama_sampler_free(sampler);
    llama_sampler_free(dist_sampler);

    n_generated = n_output_tokens;
}
