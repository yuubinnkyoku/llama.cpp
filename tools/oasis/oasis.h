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

    // HTP offload of the DiT matmuls, enabled by GGML_OASIS_HTP_MM=1
    ggml_backend_t       backend_htp = nullptr;
    bool                 htp_mm      = false;
    // op class mask for the DSP plan, 0 keeps the matmul only plan of W3 to W6
    int                  htp_plan    = 0;
    // shared memory buffer for the activations, so a backend switch needs no copy
    ggml_backend_buffer_type_t buft_shared = nullptr;

    // rope frequencies from the checkpoint: shared across blocks in the reference
    std::vector<float> rope_freq_spatial;
    std::vector<float> rope_freq_temporal;

    // spatial rope tables, constant for the 9x16 patch grid: [head_dim/2, n_tokens]
    std::vector<float> rope_cos_spatial;
    std::vector<float> rope_sin_spatial;
};

oasis_model * oasis_model_load(const char * path);
void          oasis_model_free(oasis_model * m);

// Threads the CPU backend was set to, for the run record.
int oasis_threads();

// CPU thread count from OASIS_THREADS, or the machine when it is unset.
int oasis_cpu_thread_count();

// The first HTP device as a backend, or nullptr when the backend is not built in.
ggml_backend_t oasis_htp_backend_init();

// The HTP device host buffer type: shared memory the DSP reads and writes directly. Null until
// GGML_HEXAGON_HOSTBUF is on.
ggml_backend_buffer_type_t oasis_htp_host_buft();

// Switch cost driver: one matmul per dispatch at several shapes and idle gaps.
int oasis_htp_sweep(int iters);

// Same driver with the DiT weight shapes and the candidate weight types of W5.
int oasis_htp_sweep_quant(int iters);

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

// ViT autoencoder. The reference is vit-l-20-shallow-encoder: 6 encoder blocks, 12 decoder
// blocks, patch 20, 16 latent channels.
struct oasis_vae_hparams {
    uint32_t n_enc_block = 0;
    uint32_t n_dec_block = 0;
    uint32_t n_embd      = 0;
    uint32_t n_ff        = 0;
    uint32_t n_head      = 0;
    uint32_t head_dim    = 0;
    uint32_t patch_size  = 0;
    uint32_t n_in_ch     = 0;
    uint32_t image_h     = 0;
    uint32_t image_w     = 0;
    uint32_t latent_dim  = 0;
    uint32_t n_rope_freq = 0;
    uint32_t rope_max_freq = 0;
    float    norm_eps    = 1e-6f;
    float    scaling_factor = 0.07843137255f;

    uint32_t seq_h() const { return image_h / patch_size; }
    uint32_t seq_w() const { return image_w / patch_size; }
    uint32_t n_tokens() const { return seq_h() * seq_w(); }
    uint32_t patch_dim() const { return n_in_ch * patch_size * patch_size; }
    // pairs of the head that the axial rotary table actually turns
    uint32_t n_rope_pairs() const { return head_dim / 4; }
};

struct oasis_vae {
    oasis_vae_hparams hp;
    std::string       name;
    std::string       variant;

    ggml_context *        ctx_w = nullptr;
    ggml_backend_buffer_t buf_w = nullptr;
    std::map<std::string, ggml_tensor *> w;

    ggml_context *        ctx_c = nullptr;
    ggml_backend_buffer_t buf_c = nullptr;
    std::map<std::string, ggml_tensor *> c;

    ggml_backend_t       backend_cpu = nullptr;
    ggml_backend_sched_t sched       = nullptr;

    // axial rotary table, [head_dim, n_tokens], two copies per turn pair and identity
    // entries for the untouched half of the head
    std::vector<float> rope_cos;
    std::vector<float> rope_sin;
};

oasis_vae * oasis_vae_load(const char * path);
void        oasis_vae_free(oasis_vae * v);

// One graph per direction. Encode takes an image and returns the posterior mean.
// Decode takes a latent and returns the raw predictor output in patch layout.
struct oasis_vae_graph {
    ggml_context * ctx = nullptr;
    ggml_cgraph *  gf  = nullptr;

    ggml_tensor * in  = nullptr;  // encode [in_ch, image_h, image_w]; decode [latent_dim, tokens]
    ggml_tensor * out = nullptr;  // encode [latent_dim, tokens];        decode [patch_dim, tokens]

    std::map<std::string, ggml_tensor *> capture;
};

oasis_vae_graph * oasis_vae_encode_new(oasis_vae * v, bool capture);
oasis_vae_graph * oasis_vae_decode_new(oasis_vae * v, bool capture);
void              oasis_vae_graph_free(oasis_vae_graph * g);
void              oasis_vae_forward(oasis_vae * v, oasis_vae_graph * g);

// Image copies. numpy order is (in_ch, image_h, image_w); the graph order is
// c + in_ch * (h + image_h * w), which is channel innermost.
void oasis_vae_image_to_graph(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out);
void oasis_vae_image_from_graph(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out);

// Latent copies between the graph order c + latent_dim * (h + seq_h * w) and the
// reference order token * latent_dim + c with token = h * seq_w + w.
void oasis_vae_latent_to_tokens(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out);
void oasis_vae_latent_from_tokens(const oasis_vae_hparams & hp, const std::vector<float> & in, std::vector<float> & out);

// predictor output [patch_dim, tokens] -> (in_ch, image_h, image_w) in numpy order.
void oasis_vae_unpatchify(const oasis_vae_hparams & hp, const std::vector<float> & pred, std::vector<float> & out);

// Compare the recomputed axial table with the reference angle buffer [seq_h, seq_w, head_dim/2].
void oasis_vae_check_rope(const oasis_vae * v, const std::vector<float> & ref_angle,
                          double & max_abs, int64_t & n_bad);

// Round trip every copy above on a ramp and on an index identity. Returns false and fills
// err on the first mismatch.
bool oasis_vae_layout_selftest(const oasis_vae_hparams & hp, std::string & err);
