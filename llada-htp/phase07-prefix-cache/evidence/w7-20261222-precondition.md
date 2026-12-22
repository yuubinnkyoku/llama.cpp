# W7 precondition source trace

HEAD `c277d08d707603d4c5c0a8fa56fc7086833f6302`. These are read-only observations of the existing code; W7 made no source edit.

## Full-canvas batch is still 160 tokens every step

`examples/diffusion/diffusion.cpp` 263-277:

```
263:         for (int32_t step = 0; step < steps_per_block; step++) {
264:             int32_t global_step = block_num * steps_per_block + step;
265: 
266:             if (params.step_callback) {
267:                 if (!params.step_callback(
268:                         global_step, params.steps, output_tokens, params.max_length, params.step_callback_user_data)) {
269:                     break;
270:                 }
271:             }
272: 
273:             // Setup batch
274:             batch.clear();
275:             for (int32_t i = 0; i < params.max_length; i++) {
276:                 batch.add(output_tokens[i], i, 0, true);
277:             }
```

`examples/diffusion/diffusion-cli.cpp` 260-264 (`diff_params.max_length = params.n_ubatch`):

```
260:     diff_params.temperature      = params.sampling.temp;
261:     diff_params.steps            = params.diffusion.steps;
262:     diff_params.algorithm        = static_cast<diffusion_algorithm>(params.diffusion.algorithm);
263:     diff_params.max_length       = params.n_ubatch;
264:     diff_params.top_p            = params.sampling.top_p;
```

## The LLaDA model graph explicitly uses attention without KV cache

`src/models/llada.cpp` 89-116:

```
89:     // Non-causal attention for diffusion
90:     auto * inp_attn = build_attn_inp_no_cache();
91: 
92:     ggml_tensor * inp_out_ids = build_inp_out_ids();
93: 
94:     for (int il = 0; il < n_layer; ++il) {
95:         ggml_tensor * inpSA = inpL;
96: 
97:         // norm
98:         cur = build_norm(inpL, model.layers[il].attn_norm, NULL, LLM_NORM_RMS, il);
99:         cb(cur, "attn_norm", il);
100: 
101:         // self-attention
102:         {
103:             // compute separate Q, K, V projections without bias, matching LLaDALlamaBlock
104:             auto [Qcur, Kcur, Vcur] = build_qkv(model.layers[il], cur,
105:                     n_embd_head, n_head, n_head_kv, il);
106: 
107:             Qcur = build_rope(Qcur, inp_pos, il);
108:             Kcur = build_rope(Kcur, inp_pos, il);
109: 
110:             cb(Qcur, "Qcur", il);
111:             cb(Kcur, "Kcur", il);
112:             cb(Vcur, "Vcur", il);
113: 
114:             cur = build_attn(inp_attn,
115:                     model.layers[il].wo, NULL,
116:                     Qcur, Kcur, Vcur, nullptr, nullptr, nullptr, 1.0f / sqrtf(float(n_embd_head)), il);
```

`src/llama-graph.cpp` 3386-3406:

```
3386: llm_graph_input_attn_no_cache * llm_graph_context::build_attn_inp_no_cache() const {
3387:     auto inp = std::make_unique<llm_graph_input_attn_no_cache>(hparams, cparams);
3388: 
3389:     // flash attention requires an f16 mask
3390:     const auto type_mask = cparams.flash_attn ? GGML_TYPE_F16 : GGML_TYPE_F32;
3391: 
3392:     // note: there is no KV cache, so the KV values are the tokens of the batch, padded like the KV cache (see llama_kv_cache::get_n_kv)
3393:     const int64_t n_kv = GGML_PAD(n_tokens, 256);
3394: 
3395:     inp->self_attn_mask.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
3396:     ggml_set_input(inp->self_attn_mask.raw);
3397:     cb(inp->self_attn_mask.raw, "self_kq_mask", -1);
3398: 
3399:     if (hparams.swa_type != LLAMA_SWA_TYPE_NONE) {
3400:         inp->self_attn_mask_swa.raw = ggml_new_tensor_4d(ctx0, type_mask, n_kv, n_tokens, 1, 1);
3401:         ggml_set_input(inp->self_attn_mask_swa.raw);
3402:     } else {
3403:         inp->self_attn_mask_swa.raw = nullptr;
3404:     }
3405: 
3406:     return (llm_graph_input_attn_no_cache *) res->add_input(std::move(inp));
```

`src/llama-graph.cpp` 3431-3454 (the no-cache build_attn overload):

```
3431:     const auto & kq_mask = is_swa ? inp->self_attn_mask_swa.raw : inp->self_attn_mask.raw;
3432:     const auto & kv_rows = is_swa ? inp->self_attn_mask_swa.rows : inp->self_attn_mask.rows;
3433: 
3434:     // [TAG_NO_CACHE_PAD]
3435:     // TODO: if ubatch.equal_seqs() == true, we can split the three tensors below into ubatch.n_seqs_unq streams
3436:     //       but it might not be worth it: https://github.com/ggml-org/llama.cpp/pull/15636
3437:     //assert(!ubatch.equal_seqs() || (k_cur->ne[3] == 1 && k_cur->ne[3] == ubatch.n_seqs_unq));
3438: 
3439:     ggml_tensor * q = q_cur;
3440:     ggml_tensor * k = k_cur;
3441:     ggml_tensor * v = v_cur;
3442: 
3443:     // the KV values and the KQ bias are padded with zeros up to the KV dimension of the mask
3444:     const int64_t n_kv_pad = kq_mask->ne[0] - k->ne[2];
3445: 
3446:     k = ggml_pad(ctx0, k, 0, 0, n_kv_pad, 0);
3447:     v = ggml_pad(ctx0, v, 0, 0, n_kv_pad, 0);
3448: 
3449:     if (kq_b) {
3450:         kq_b = ggml_pad(ctx0, kq_b, n_kv_pad, 0, 0, 0);
3451:     }
3452: 
3453:     ggml_tensor * cur = build_attn_mha(q, k, v, kq_mask, kv_rows, kq_b, nullptr, sinks, v_mla, 0, kq_scale, il);
3454:     cb(cur, "kqv_out", il);
```

## No context option switches this path

`src/llama-context.cpp` 1745-1751:

```
1745: void llama_context::set_causal_attn(bool value) {
1746:     LLAMA_LOG_DEBUG("%s: value = %d\n", __func__, value);
1747: 
1748:     // no scheduler reserve needed because graph shapes must not depend on causal_attn, a flip only rebuilds the graph
1749: 
1750:     cparams.causal_attn = value;
1751: }
```

Search result (all -> 0):
`rg -n "build_attn_inp_kv" src/models/llada.cpp` returned no matches (exit1).

`src/models/llada.cpp` contains `build_attn_inp_no_cache` once (line 90) and calls the no-cache overload of `build_attn` (line 114); it never calls `build_attn_inp_kv`.
