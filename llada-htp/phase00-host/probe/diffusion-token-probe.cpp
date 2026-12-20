#include "diffusion.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iomanip>
#include <utility>
#include <vector>

struct probe_callback_data {
    diffusion_step_callback_t original;
    void *                    original_user_data;
};

static std::vector<std::vector<llama_token>> g_probe_step_tokens;

struct probe_selection {
    int32_t                  step;
    int32_t                  total_steps;
    std::vector<int32_t>     positions;
    std::vector<llama_token> tokens;
    std::vector<float>       confidences;
    std::vector<float>       top1_logits;
    std::vector<float>       top2_logits;
};

static std::vector<probe_selection> g_probe_selections;

struct probe_candidates {
    int32_t                  step;
    int32_t                  total_steps;
    std::vector<int32_t>     positions;
    std::vector<llama_token> tokens;
    std::vector<float>       confidences;
    std::vector<float>       top1_logits;
    std::vector<float>       top2_logits;
};

static std::vector<probe_candidates> g_probe_candidates;

static void llada_probe_greedy_candidates_callback(int32_t             step,
                                                   int32_t             total_steps,
                                                   const int32_t *     positions,
                                                   const llama_token * tokens,
                                                   const float *       confidences,
                                                   const float *       top1_logits,
                                                   const float *       top2_logits,
                                                   int32_t             n_tokens,
                                                   void *              user_data) {
    (void) user_data;
    probe_candidates entry;
    entry.step        = step;
    entry.total_steps = total_steps;
    entry.positions.assign(positions, positions + n_tokens);
    entry.tokens.assign(tokens, tokens + n_tokens);
    entry.confidences.assign(confidences, confidences + n_tokens);
    entry.top1_logits.assign(top1_logits, top1_logits + n_tokens);
    entry.top2_logits.assign(top2_logits, top2_logits + n_tokens);
    g_probe_candidates.push_back(std::move(entry));
}

static void llada_probe_greedy_selection_callback(int32_t             step,
                                                  int32_t             total_steps,
                                                  const int32_t *     positions,
                                                  const llama_token * tokens,
                                                  const float *       confidences,
                                                  const float *       top1_logits,
                                                  const float *       top2_logits,
                                                  int32_t             n_tokens,
                                                  void *              user_data) {
    (void) user_data;
    probe_selection entry;
    entry.step        = step;
    entry.total_steps = total_steps;
    entry.positions.assign(positions, positions + n_tokens);
    entry.tokens.assign(tokens, tokens + n_tokens);
    entry.confidences.assign(confidences, confidences + n_tokens);
    entry.top1_logits.assign(top1_logits, top1_logits + n_tokens);
    entry.top2_logits.assign(top2_logits, top2_logits + n_tokens);
    g_probe_selections.push_back(std::move(entry));
}

static bool llada_probe_step_callback(
        int32_t             step,
        int32_t             total_steps,
        const llama_token * tokens,
        int32_t             n_tokens,
        void *              user_data) {
    auto * data = static_cast<probe_callback_data *>(user_data);
    g_probe_step_tokens.emplace_back(tokens, tokens + n_tokens);
    if (data->original != nullptr) {
        return data->original(step, total_steps, tokens, n_tokens, data->original_user_data);
    }
    return true;
}

static void write_token_array(std::ofstream & out, const llama_token * tokens, int32_t n) {
    out << "[";
    for (int32_t i = 0; i < n; i++) {
        if (i > 0) {
            out << ",";
        }
        out << static_cast<long long>(tokens[i]);
    }
    out << "]";
}

static void write_int_array(std::ofstream & out, const int32_t * values, int32_t n) {
    out << "[";
    for (int32_t i = 0; i < n; i++) {
        if (i > 0) {
            out << ",";
        }
        out << values[i];
    }
    out << "]";
}

static void write_float_array(std::ofstream & out, const float * values, int32_t n) {
    out << "[";
    out << std::setprecision(9);
    for (int32_t i = 0; i < n; i++) {
        if (i > 0) {
            out << ",";
        }
        out << values[i];
    }
    out << "]";
}

static void llada_probe_generate(
        llama_context *          ctx,
        const llama_token *      input_tokens,
        llama_token *            output_tokens,
        int32_t                  n_input,
        const diffusion_params & params,
        int32_t &                n_generated) {
    g_probe_step_tokens.clear();
    g_probe_selections.clear();
    g_probe_candidates.clear();
    diffusion_params probe_params = params;
    probe_callback_data callback_data = { params.step_callback, params.step_callback_user_data };
    probe_params.step_callback = llada_probe_step_callback;
    probe_params.step_callback_user_data = &callback_data;
    probe_params.greedy_selection_callback            = llada_probe_greedy_selection_callback;
    probe_params.greedy_selection_callback_user_data  = nullptr;
    probe_params.greedy_candidates_callback           = llada_probe_greedy_candidates_callback;
    probe_params.greedy_candidates_callback_user_data = nullptr;

    diffusion_generate(ctx, input_tokens, output_tokens, n_input, probe_params, n_generated);

    int32_t first_eos_position = -1;
    for (int32_t i = n_input; i < n_generated; i++) {
        if (output_tokens[i] == 2) {
            first_eos_position = i - n_input;
            break;
        }
    }
    int32_t first_eos_block = -1;
    if (first_eos_position >= 0 && params.block_length > 0) {
        first_eos_block = first_eos_position / params.block_length;
    }
    const bool early_stopped = params.early_stop && first_eos_position >= 0;

    const char * out_path = std::getenv("LLADA_PROBE_OUT");
    if (out_path == nullptr) {
        return;
    }

    std::ofstream out(out_path, std::ios::binary | std::ios::trunc);
    if (!out) {
        std::fprintf(stderr, "[probe] failed to open %s\n", out_path);
        return;
    }

    out << "{\n";
    out << "  \"n_input\": " << n_input << ",\n";
    out << "  \"n_generated\": " << n_generated << ",\n";
    out << "  \"max_length\": " << params.max_length << ",\n";
    out << "  \"steps\": " << params.steps << ",\n";
    out << "  \"block_length\": " << params.block_length << ",\n";
    out << "  \"algorithm\": " << static_cast<int>(params.algorithm) << ",\n";
    out << "  \"seed\": " << params.seed << ",\n";
    out << "  \"temperature\": " << params.temperature << ",\n";
    out << "  \"top_k\": " << params.top_k << ",\n";
    out << "  \"top_p\": " << params.top_p << ",\n";
    out << "  \"shift_logits\": " << (params.shift_logits ? "true" : "false") << ",\n";
    out << "  \"greedy\": " << (params.greedy ? "true" : "false") << ",\n";
    out << "  \"early_stop_enabled\": " << (params.early_stop ? "true" : "false") << ",\n";
    out << "  \"early_stopped\": " << (early_stopped ? "true" : "false") << ",\n";
    out << "  \"early_stop_block\": " << (early_stopped ? first_eos_block : -1) << ",\n";
    out << "  \"first_eos_position\": " << first_eos_position << ",\n";
    out << "  \"first_eos_block\": " << first_eos_block << ",\n";
    out << "  \"n_output_tokens\": " << (n_generated - n_input) << ",\n";
    out << "  \"n_forward\": " << g_probe_step_tokens.size() << ",\n";
    out << "  \"input_tokens\": ";
    write_token_array(out, input_tokens, n_input);
    out << ",\n  \"output_tokens\": ";
    write_token_array(out, output_tokens, n_generated);
    out << ",\n  \"step_tokens\": [";
    for (size_t i = 0; i < g_probe_step_tokens.size(); i++) {
        if (i > 0) {
            out << ",";
        }
        out << "\n    ";
        write_token_array(out, g_probe_step_tokens[i].data(), static_cast<int32_t>(g_probe_step_tokens[i].size()));
    }
    out << "\n  ]";
    out << ",\n  \"greedy_selections\": [";
    for (size_t i = 0; i < g_probe_selections.size(); i++) {
        const probe_selection & s = g_probe_selections[i];
        if (i > 0) {
            out << ",";
        }
        out << "\n    {\"step\": " << s.step << ", \"total_steps\": " << s.total_steps
            << ", \"n_tokens\": " << s.positions.size() << ", \"positions\": ";
        write_int_array(out, s.positions.data(), (int32_t) s.positions.size());
        out << ", \"tokens\": ";
        write_token_array(out, s.tokens.data(), (int32_t) s.tokens.size());
        out << ", \"confidences\": ";
        write_float_array(out, s.confidences.data(), (int32_t) s.confidences.size());
        out << ", \"top1_logits\": ";
        write_float_array(out, s.top1_logits.data(), (int32_t) s.top1_logits.size());
        out << ", \"top2_logits\": ";
        write_float_array(out, s.top2_logits.data(), (int32_t) s.top2_logits.size());
        out << "}";
    }
    out << "\n  ]";
    out << ",\n  \"greedy_candidates\": [";
    for (size_t i = 0; i < g_probe_candidates.size(); i++) {
        const probe_candidates & s = g_probe_candidates[i];
        if (i > 0) {
            out << ",";
        }
        out << "\n    {\"step\": " << s.step << ", \"total_steps\": " << s.total_steps
            << ", \"n_tokens\": " << s.positions.size() << ", \"positions\": ";
        write_int_array(out, s.positions.data(), (int32_t) s.positions.size());
        out << ", \"tokens\": ";
        write_token_array(out, s.tokens.data(), (int32_t) s.tokens.size());
        out << ", \"confidences\": ";
        write_float_array(out, s.confidences.data(), (int32_t) s.confidences.size());
        out << ", \"top1_logits\": ";
        write_float_array(out, s.top1_logits.data(), (int32_t) s.top1_logits.size());
        out << ", \"top2_logits\": ";
        write_float_array(out, s.top2_logits.data(), (int32_t) s.top2_logits.size());
        out << "}";
    }
    out << "\n  ]";
    out << "\n}\n";
    out.close();

    std::fprintf(stderr, "[probe] wrote %s\n", out_path);
}

#define diffusion_generate llada_probe_generate
#define main llama_diffusion_cli_main
#include "../../../examples/diffusion/diffusion-cli.cpp"
#undef main
#undef diffusion_generate

int main(int argc, char ** argv) {
    return llama_diffusion_cli_main(argc, argv);
}
