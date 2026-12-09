#pragma once

// Oasis 500M on ggml: DiT backbone and ViT autoencoder from Etched/Decart.
// The graph builder mirrors the reference implementation in oasis-htp/phase00-spec;
// layouts and op choices are recorded in 03-graph-design.md.

#include "ggml.h"
#include "ggml-backend.h"

#include <cstdint>
#include <map>
#include <string>
#include <vector>

// The reference DiT builds its temporal rotary cache for this many frames.
static constexpr int32_t OASIS_MAX_FRAMES = 32;

struct oasis_hparams {
    uint32_t n_block         = 0;
    uint32_t n_embd          = 0;
    uint32_t n_ff            = 0;
    uint32_t n_head          = 0;
    uint32_t head_dim        = 0;
    uint32_t patch_size      = 0;
    uint32_t n_in_ch         = 0;
    uint32_t latent_h        = 0;
    uint32_t latent_w        = 0;
    uint32_t n_ext_cond      = 0;
    uint32_t freq_dim        = 0;
    uint32_t max_period      = 0;
    uint32_t n_spatial_freq  = 0;
    uint32_t n_temporal_freq = 0;
    float    norm_eps        = 1e-6f;

    // tokens per frame in the DiT patch grid
    uint32_t n_tokens() const { return (latent_h / patch_size) * (latent_w / patch_size); }
    // K size of the patch embed matmul
    uint32_t patch_dim() const { return n_in_ch * patch_size * patch_size; }
    // out features of the final layer, = patch_size^2 * in_channels
    uint32_t out_dim() const { return patch_size * patch_size * n_in_ch; }
};

struct oasis_model {
    oasis_hparams hp;
    std::string   name;
    std::string   variant;

    ggml_context *        ctx_w = nullptr;  // metadata only, weights live in buf_w
    ggml_backend_buffer_t buf_w = nullptr;
    std::map<std::string, ggml_tensor *> w;

    // graph constants derived from the checkpoint: rope tables, rotation matrix, ones
    ggml_context *        ctx_c = nullptr;
    ggml_backend_buffer_t buf_c = nullptr;
    std::map<std::string, ggml_tensor *> c;

    ggml_backend_t       backend_cpu = nullptr;
    ggml_backend_sched_t sched       = nullptr;

    // rope frequencies from the checkpoint: shared across blocks in the reference
    std::vector<float> rope_freq_spatial;
    std::vector<float> rope_freq_temporal;

    // spatial rope tables, constant for the 9x16 patch grid: [head_dim/2, n_tokens]
    std::vector<float> rope_cos_spatial;
    std::vector<float> rope_sin_spatial;
};

oasis_model * oasis_model_load(const char * path);
void          oasis_model_free(oasis_model * m);

// One graph for one window length. Inputs are per denoise step, so the graph is reused
// for every step of a frame and rebuilt only when the window length changes.
struct oasis_dit_window {
    int32_t        n_frames = 0;
    ggml_context * ctx      = nullptr;
    ggml_cgraph *  gf       = nullptr;

    ggml_tensor * in_x        = nullptr;  // [in_ch, latent_h, latent_w, T]
    ggml_tensor * in_tfreq    = nullptr;  // [freq_dim, T]
    ggml_tensor * in_actions  = nullptr;  // [ext_cond_dim, T]
    ggml_tensor * in_cos_t    = nullptr;  // [n_embd, 1, T]
    ggml_tensor * in_sin_t    = nullptr;  // [n_embd, 1, T]
    ggml_tensor * in_mask     = nullptr;  // [T, T] f16 causal mask
    ggml_tensor * out_v       = nullptr;  // [out_dim, n_tokens, T], patch layout

    std::map<std::string, ggml_tensor *> capture;
};

oasis_dit_window * oasis_dit_window_new(oasis_model * m, int32_t n_frames, bool capture);
void               oasis_dit_window_free(oasis_dit_window * w);

// Fill the graph inputs. x is the latent window in (in_ch, latent_h, latent_w, T) order,
// tfreq is the host side sinusoid of t, actions is (ext_cond_dim, T).
void oasis_dit_set_inputs(oasis_model *            m,
                          oasis_dit_window *       w,
                          const std::vector<float> & x,
                          const std::vector<float> & tfreq,
                          const std::vector<float> & actions);

void oasis_dit_forward(oasis_model * m, oasis_dit_window * w);

void oasis_tensor_get(const ggml_tensor * t, std::vector<float> & out);

// Host side timestep embedding, same formula as the reference TimestepEmbedder.
void oasis_timestep_freq(const oasis_hparams & hp, const float * t, int32_t n, std::vector<float> & out);

// Unpatchify the raw DiT output [out_dim, tokens, T] into (in_ch, latent_h, latent_w, T).
void oasis_dit_unpatchify(const oasis_hparams & hp, const std::vector<float> & v, int32_t T, std::vector<float> & out);
