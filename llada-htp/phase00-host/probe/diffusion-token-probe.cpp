#include "diffusion.h"

#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <vector>

struct probe_callback_data {
    diffusion_step_callback_t original;
    void *                    original_user_data;
};

static std::vector<std::vector<llama_token>> g_probe_step_tokens;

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

static void llada_probe_generate(
        llama_context *          ctx,
        const llama_token *      input_tokens,
        llama_token *            output_tokens,
        int32_t                  n_input,
        const diffusion_params & params,
        int32_t &                n_generated) {
    g_probe_step_tokens.clear();
    diffusion_params probe_params = params;
    probe_callback_data callback_data = { params.step_callback, params.step_callback_user_data };
    probe_params.step_callback = llada_probe_step_callback;
    probe_params.step_callback_user_data = &callback_data;

    diffusion_generate(ctx, input_tokens, output_tokens, n_input, probe_params, n_generated);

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
