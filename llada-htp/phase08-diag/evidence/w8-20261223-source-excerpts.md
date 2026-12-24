# W8 static source excerpts


## htp_is_tiled_weight_type membership
`ggml/src/ggml-hexagon/htp-repack.h` lines 10-24

```
10: static inline bool htp_is_tiled_weight_type(enum ggml_type type) {
11:     return type == GGML_TYPE_Q1_0  || type == GGML_TYPE_Q2_0   ||
12:            type == GGML_TYPE_Q4_0  || type == GGML_TYPE_Q4_1   ||
13:            type == GGML_TYPE_Q5_0  || type == GGML_TYPE_Q5_1   ||
14:            type == GGML_TYPE_MXFP4 || type == GGML_TYPE_IQ4_NL ||
15:            type == GGML_TYPE_NVFP4 || type == GGML_TYPE_IQ2_XXS ||
16:            type == GGML_TYPE_IQ4_XS || type == GGML_TYPE_IQ2_XS ||
17:            type == GGML_TYPE_IQ2_S  || type == GGML_TYPE_IQ3_XXS ||
18:            type == GGML_TYPE_IQ3_S  ||
19:            type == GGML_TYPE_Q8_0  || type == GGML_TYPE_Q6_K   ||
20:            type == GGML_TYPE_Q2_K  || type == GGML_TYPE_Q3_K   ||
21:            type == GGML_TYPE_Q4_K  || type == GGML_TYPE_Q5_K   ||
22:            type == GGML_TYPE_F16   || type == GGML_TYPE_F32    ||
23:            type == GGML_TYPE_BF16  || type == GGML_TYPE_F8_E4M3;
24: }
```

## htp_is_tiled_weight_tensor shape gate
`ggml/src/ggml-hexagon/htp-repack.h` lines 30-44

```
30: static inline bool htp_is_tiled_weight_tensor(const struct ggml_tensor * t) {
31:     if (!htp_is_tiled_weight_type(t->type)) {
32:         return false;
33:     }
34:     if (!ggml_is_contiguous(t) || ggml_is_view(t)) {
35:         return false;
36:     }
37:     if (t->ne[0] < 32 || (t->ne[0] % 32 != 0) || t->ne[3] != 1) {
38:         return false;
39:     }
40:     if (!htp_is_quantized_weight_type(t->type)) {
41:         return t->ne[1] > 1;
42:     }
43:     return true;
44: }
```

## htp_matmul_check_types MUL_MAT_ID switch (first half)
`ggml/src/ggml-hexagon/htp-kparams.cpp` lines 1282-1350

```
1282: static bool htp_matmul_check_types(
1283:     const struct ggml_tensor * src0,
1284:     const struct ggml_tensor * src1,
1285:     const struct ggml_tensor * dst
1286: ) {
1287:     const bool is_matmul_id = (dst->op == GGML_OP_MUL_MAT_ID);
1288: 
1289:     if (dst->type != GGML_TYPE_F32 && dst->type != GGML_TYPE_F16) {
1290:         return false;
1291:     }
1292: 
1293:     if (ggml_prec_get_src(dst, 1) == GGML_PREC_BF16 || ggml_prec_get_src(dst, 1) == GGML_PREC_F32) {
1294:         return false;
1295:     }
1296: 
1297:     if (is_matmul_id) {
1298:         const struct ggml_tensor * src2 = dst->src[2];
1299:         const bool src1_ok = (src1->type == GGML_TYPE_F32 || src1->type == GGML_TYPE_F16);
1300:         if (!src1_ok || !src2 || src2->type != GGML_TYPE_I32) {
1301:             return false;
1302:         }
1303:         switch (src0->type) {
1304:             case GGML_TYPE_Q1_0:
1305:             case GGML_TYPE_Q2_0:
1306:             case GGML_TYPE_Q4_0:
1307:             case GGML_TYPE_Q4_1:
1308:             case GGML_TYPE_Q5_0:
1309:             case GGML_TYPE_Q5_1:
1310:             case GGML_TYPE_Q8_0:
1311:             case GGML_TYPE_IQ4_NL:
1312:             case GGML_TYPE_IQ4_XS:
1313:             case GGML_TYPE_MXFP4:
1314:             case GGML_TYPE_IQ2_XXS:
1315:             case GGML_TYPE_IQ2_XS:
1316:             case GGML_TYPE_IQ2_S:
1317:             case GGML_TYPE_IQ3_XXS:
1318:             case GGML_TYPE_IQ3_S:
1319:             case GGML_TYPE_NVFP4:
1320:             case GGML_TYPE_Q4_K:
1321:             case GGML_TYPE_Q5_K:
1322:             case GGML_TYPE_Q6_K:
1323:             case GGML_TYPE_Q3_K:
1324:             case GGML_TYPE_Q2_K:
1325:                 if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
1326:                     return false;
1327:                 }
1328:                 if (src0->ne[0] % ggml_blck_size(src0->type) != 0) {
1329:                     return false;
1330:                 }
1331:                 return true;
1332: 
1333:             case GGML_TYPE_F8_E4M3:
1334:                 if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
1335:                     return false;
1336:                 }
1337:                 return src0->ne[0] >= 32 && (src0->ne[0] % 32 == 0) && src0->ne[3] == 1;
1338: 
1339:             case GGML_TYPE_F16:
1340:             case GGML_TYPE_F32:
1341:             case GGML_TYPE_BF16:
1342:                 if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0)) {
1343:                     return false;
1344:                 }
1345:                 return src0->ne[0] % 32 == 0;
1346: 
1347:             default:
1348:                 return false;
1349:         }
1350:     }
```

## htp_matmul_check_types MUL_MAT switch (second half)
`ggml/src/ggml-hexagon/htp-kparams.cpp` lines 1352-1401

```
1352:     if (src1->type != GGML_TYPE_F32 && src1->type != GGML_TYPE_F16) {
1353:         return false;
1354:     }
1355:     if (src1->ne[2] < src0->ne[2] || src1->ne[3] < src0->ne[3] ||
1356:         src1->ne[2] % src0->ne[2] != 0 || src1->ne[3] % src0->ne[3] != 0) {
1357:         return false;
1358:     }
1359: 
1360:     switch (src0->type) {
1361:         case GGML_TYPE_Q1_0:
1362:         case GGML_TYPE_Q2_0:
1363:         case GGML_TYPE_Q4_0:
1364:         case GGML_TYPE_Q4_1:
1365:         case GGML_TYPE_Q5_0:
1366:         case GGML_TYPE_Q5_1:
1367:         case GGML_TYPE_Q8_0:
1368:         case GGML_TYPE_IQ4_NL:
1369:         case GGML_TYPE_IQ4_XS:
1370:         case GGML_TYPE_MXFP4:
1371:         case GGML_TYPE_IQ2_XXS:
1372:         case GGML_TYPE_IQ2_XS:
1373:         case GGML_TYPE_IQ2_S:
1374:         case GGML_TYPE_IQ3_XXS:
1375:         case GGML_TYPE_IQ3_S:
1376:         case GGML_TYPE_NVFP4:
1377:         case GGML_TYPE_Q4_K:
1378:         case GGML_TYPE_Q5_K:
1379:         case GGML_TYPE_Q6_K:
1380:         case GGML_TYPE_Q3_K:
1381:         case GGML_TYPE_Q2_K:
1382:             if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
1383:                 return false;
1384:             }
1385:             return src0->ne[0] % ggml_blck_size(src0->type) == 0;
1386: 
1387:         case GGML_TYPE_F8_E4M3:
1388:             if (!ggml_is_contiguous(src0) || ggml_is_permuted(src0) || ggml_is_view(src0)) {
1389:                 return false;
1390:             }
1391:             return src0->ne[0] >= 32 && (src0->ne[0] % 32 == 0) && src0->ne[3] == 1;
1392: 
1393:         case GGML_TYPE_F32:
1394:         case GGML_TYPE_F16:
1395:         case GGML_TYPE_BF16:
1396:             return src0->nb[1] >= src0->nb[0];
1397: 
1398:         default:
1399:             return false;
1400:     }
1401: }
```

## htp_repack_tensor_tiled type dispatch
`ggml/src/ggml-hexagon/htp-repack.cpp` lines 1879-1968

```
1879: void htp_repack_tensor_tiled(ggml_tensor * tensor, const void * data, size_t size) {
1880:     switch (tensor->type) {
1881:         case GGML_TYPE_Q1_0:
1882:             repack_q1_0_tiled(tensor, data, 0, size);
1883:             break;
1884:         case GGML_TYPE_Q4_0:
1885:         case GGML_TYPE_IQ4_NL:
1886:             repack_q4_0_tiled(tensor, data, 0, size);
1887:             break;
1888:         case GGML_TYPE_Q4_1:
1889:             repack_q4_1_tiled(tensor, data, 0, size);
1890:             break;
1891:         case GGML_TYPE_Q5_0:
1892:             repack_q5_0_tiled(tensor, data, 0, size);
1893:             break;
1894:         case GGML_TYPE_Q5_1:
1895:             repack_q5_1_tiled(tensor, data, 0, size);
1896:             break;
1897:         case GGML_TYPE_Q8_0:
1898:             repack_q8_0_tiled(tensor, data, 0, size);
1899:             break;
1900:         case GGML_TYPE_MXFP4:
1901:             repack_mxfp4_tiled(tensor, data, 0, size);
1902:             break;
1903:         case GGML_TYPE_NVFP4:
1904:             repack_nvfp4_tiled(tensor, data, 0, size);
1905:             break;
1906:         case GGML_TYPE_F8_E4M3:
1907:             repack_f8_e4m3_to_tiled(tensor, data, 0, size);
1908:             break;
1909:         case GGML_TYPE_IQ2_XXS:
1910:             repack_iq2_xxs_tiled(tensor, data, 0, size);
1911:             break;
1912:         case GGML_TYPE_IQ4_XS:
1913:             repack_iq4_xs_tiled(tensor, data, 0, size);
1914:             break;
1915:         case GGML_TYPE_IQ2_XS:
1916:             repack_iq2_xs_tiled(tensor, data, 0, size);
1917:             break;
1918:         case GGML_TYPE_IQ2_S:
1919:             repack_iq2_s_tiled(tensor, data, 0, size);
1920:             break;
1921:         case GGML_TYPE_IQ3_XXS:
1922:             repack_iq3_xxs_tiled(tensor, data, 0, size);
1923:             break;
1924:         case GGML_TYPE_IQ3_S:
1925:             repack_iq3_s_tiled(tensor, data, 0, size);
1926:             break;
1927:         case GGML_TYPE_Q2_0:
1928:             repack_q2_0_tiled(tensor, data, 0, size);
1929:             break;
1930:         case GGML_TYPE_Q2_K:
1931:             repack_q2_K_tiled(tensor, data, 0, size);
1932:             break;
1933:         case GGML_TYPE_Q3_K:
1934:             repack_q3_K_tiled(tensor, data, 0, size);
1935:             break;
1936:         case GGML_TYPE_Q4_K:
1937:             repack_q4_K_tiled(tensor, data, 0, size);
1938:             break;
1939:         case GGML_TYPE_Q5_K:
1940:             repack_q5_K_tiled(tensor, data, 0, size);
1941:             break;
1942:         case GGML_TYPE_Q6_K:
1943:             repack_q6_K_tiled(tensor, data, 0, size);
1944:             break;
1945:         case GGML_TYPE_F16:
1946:             repack_float_to_f16_tiled<uint16_t>(tensor, data, 0, size,
1947:                 [](uint16_t v) { return v; });
1948:             break;
1949:         case GGML_TYPE_F32:
1950:             repack_float_to_f16_tiled<float>(tensor, data, 0, size,
1951:                 [](float v) { return (uint16_t) GGML_FP32_TO_FP16(v); });
1952:             break;
1953:         case GGML_TYPE_BF16:
1954:             repack_float_to_f16_tiled<ggml_bf16_t>(tensor, data, 0, size,
1955:                 [](ggml_bf16_t v) { return (uint16_t) GGML_FP32_TO_FP16(GGML_BF16_TO_FP32(v)); });
1956:             break;
1957:         default:
1958:             break;
1959:     }
1960: }
1961: 
1962: void htp_unpack_tensor_tiled(void * data, const ggml_tensor * tensor, size_t offset, size_t size) {
1963:     GGML_ASSERT(offset + size <= ggml_nbytes(tensor));
1964: 
1965:     switch (tensor->type) {
1966:         case GGML_TYPE_Q1_0:
1967:             repack_tiled_q1_0(data, tensor, offset, size);
1968:             break;
```

## tile sizes (IQ4_NL)
`ggml/src/ggml-hexagon/htp/htp-tensor.h` lines 18-24

```
18: #define HTP_TENSOR_TILE_SIZE_Q4_1   640
19: #define HTP_TENSOR_TILE_SIZE_Q5_0   704
20: #define HTP_TENSOR_TILE_SIZE_Q5_1   768
21: #define HTP_TENSOR_TILE_SIZE_Q8_0   1088
22: #define HTP_TENSOR_TILE_SIZE_IQ4_NL 576
23: #define HTP_TENSOR_TILE_SIZE_MXFP4  544
24: #define HTP_TENSOR_TILE_SIZE_NVFP4  576
```

## tile sizes (Q5_K, Q6_K)
`ggml/src/ggml-hexagon/htp/htp-tensor.h` lines 78-82

```
78: #define HTP_IQ3S_LUT_BYTES              ((HTP_IQ3S_GRID_OFF + HTP_IQ3S_GRID_REGION + 127) & ~127)
79: #define HTP_TENSOR_TILE_SIZE_Q4_K   640
80: #define HTP_TENSOR_TILE_SIZE_Q5_K   768
81: #define HTP_TENSOR_TILE_SIZE_Q6_K   896
82: #define HTP_TENSOR_TILE_SIZE_Q3_K   512
```

## HTP tile size mapping
`ggml/src/ggml-hexagon/htp/htp-tensor.h` lines 148-165

```
148: }
149: 
150: static inline uint32_t htp_tensor_get_tile_size(int type) {
151:     switch (type) {
152:         case HTP_TYPE_Q4_0:   return HTP_TENSOR_TILE_SIZE_Q4_0;
153:         case HTP_TYPE_IQ4_NL:
154:         case HTP_TYPE_IQ4_XS: return HTP_TENSOR_TILE_SIZE_IQ4_NL;
155:         case HTP_TYPE_Q4_1:   return HTP_TENSOR_TILE_SIZE_Q4_1;
156:         case HTP_TYPE_Q5_0:   return HTP_TENSOR_TILE_SIZE_Q5_0;
157:         case HTP_TYPE_Q5_1:   return HTP_TENSOR_TILE_SIZE_Q5_1;
158:         case HTP_TYPE_Q4_K:   return HTP_TENSOR_TILE_SIZE_Q4_K;
159:         case HTP_TYPE_Q8_0:   return HTP_TENSOR_TILE_SIZE_Q8_0;
160:         case HTP_TYPE_Q5_K:   return HTP_TENSOR_TILE_SIZE_Q5_K;
161:         case HTP_TYPE_Q6_K:   return HTP_TENSOR_TILE_SIZE_Q6_K;
162:         case HTP_TYPE_Q3_K:   return HTP_TENSOR_TILE_SIZE_Q3_K;
163:         case HTP_TYPE_Q2_K:   return HTP_TENSOR_TILE_SIZE_Q2_K;
164:         case HTP_TYPE_Q1_0:   return HTP_TENSOR_TILE_SIZE_Q1_0;
165:         case HTP_TYPE_Q2_0:   return HTP_TENSOR_TILE_SIZE_Q2_0;
```

## mixed weight type compatibility / raw LUT check
`ggml/src/ggml-hexagon/htp-fusion.cpp` lines 286-304

```
286: static bool htp_mm_nx_wtypes_compatible(
287:         const struct htp_mm_kernel_params * orig_kparams,
288:         ggml_type w0_type,
289:         ggml_type w_in_type,
290:         bool is_id) {
291:     if (w_in_type == w0_type) {
292:         return true;
293:     }
294:     if (is_id || htp_mm_hmx_lut_bytes_raw(w0_type) != htp_mm_hmx_lut_bytes_raw(w_in_type)) {
295:         return false;
296:     }
297:     if (orig_kparams->n_hmx > 0) {
298:         return orig_kparams->kernel_type == HTP_MM_KERNEL_HMX_W8A8_2D ||
299:                orig_kparams->kernel_type == HTP_MM_KERNEL_HMX_F16_2D;
300:     }
301:     return (orig_kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_BLOCK ||
302:             orig_kparams->kernel_type == HTP_MM_KERNEL_HVX_QUANT_ROW) &&
303:            htp_mm_get_hvx_act_format(w0_type) == htp_mm_get_hvx_act_format(w_in_type);
304: }
```

## fuse_mm_nx preconditions
`ggml/src/ggml-hexagon/htp-fusion.cpp` lines 306-345

```
306: static bool fuse_mm_nx(const ggml_hexagon_session * sess, htp_opnode & prev, const htp_opnode & cur, bool is_id) {
307:     const htp_op_code base_op = is_id ? HTP_OP_MUL_MAT_ID : HTP_OP_MUL_MAT;
308:     const htp_op_code nx_op   = is_id ? HTP_OP_MUL_MAT_ID_NX : HTP_OP_MUL_MAT_NX;
309:     if (prev.opcode != base_op && prev.opcode != nx_op) return false;
310: 
311:     const uint32_t curr_n     = (uint32_t) prev.outputs.size();
312:     const uint32_t new_n      = curr_n + 1;
313:     const uint32_t extra_in   = is_id ? 2u : 1u;
314: 
315:     auto * orig_kparams      = prev.kparams<htp_mm_kernel_params>();
316:     const auto * cur_kparams = cur.kparams<htp_mm_kernel_params>();
317: 
318:     const bool   prev_has_scale = (orig_kparams->scale_mask != 0);
319:     const bool   w0_has_scale   = ((orig_kparams->scale_mask & 1u) != 0);
320:     const bool   cur_has_scale  = (cur_kparams->scale_mask != 0);
321:     const bool   any_scale      = prev_has_scale || cur_has_scale;
322:     const size_t needed_in      = any_scale ? (2 * new_n + extra_in) : (new_n + extra_in);
323:     if (curr_n >= HTP_OP_MAX_OUTPUTS || needed_in > HTP_OP_MAX_INPUTS) return false;
324: 
325:     const ggml_tensor * w0   = prev.inputs[0];
326:     const ggml_tensor * x    = prev.inputs[curr_n];
327:     const ggml_tensor * ids  = is_id ? prev.inputs[curr_n + 1] : nullptr;
328:     const ggml_tensor * w_in = cur.src0();
329:     const ggml_tensor * x_in = cur.src1();
330:     const ggml_tensor * d_in = cur.dst();
331: 
332:     if (x_in != x || !htp_mm_nx_wtypes_compatible(orig_kparams, w0->type, w_in->type, is_id) ||
333:         w_in->ne[0] != w0->ne[0] ||
334:         (w_in->type == w0->type && ggml_needs_scale(w0->type) && w0_has_scale != cur_has_scale) ||
335:         ggml_hexagon_tensor_is_tiled(w_in) != ggml_hexagon_tensor_is_tiled(w0) ||
336:         orig_kparams->n_hmx != cur_kparams->n_hmx) {
337:         return false;
338:     }
339:     if (is_id) {
340:         if (cur.node->src[2] != ids || w_in->ne[2] != w0->ne[2]) return false;
341:     } else {
342:         if (!ggml_is_matrix(w0) || !ggml_is_matrix(w_in) ||
343:             orig_kparams->kernel_type != cur_kparams->kernel_type) {
344:             return false;
345:         }
```

## fusion dispatch for MUL_MAT_NX
`ggml/src/ggml-hexagon/htp-fusion.cpp` lines 936-956

```
936:         case HTP_OP_UNARY_SOFTPLUS:
937:         case HTP_OP_UNARY_TANH:
938:             return htp_fusion_enabled(HTP_FUSE_UNARY_SCALE) && fuse_scale_unary(sess, prev, cur);
939:         case HTP_OP_GET_ROWS:
940:             return htp_fusion_enabled(HTP_FUSE_REPEAT_GET_ROWS) && fuse_repeat_get_rows(sess, prev, cur);
941:         case HTP_OP_CPY:
942:             return htp_fusion_enabled(HTP_FUSE_GDN_CPY) && fuse_gdn_cpy(sess, prev, cur);
943:         case HTP_OP_MUL_MAT:
944:             return htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX) && fuse_mm_nx(sess, prev, cur, false);
945:         case HTP_OP_MUL_MAT_ID:
946:             return htp_fusion_enabled(HTP_FUSE_MUL_MAT_ID_NX) && fuse_mm_nx(sess, prev, cur, true);
947:         case HTP_OP_GLU_SWIGLU:
948:         case HTP_OP_GLU_GEGLU:
949:         case HTP_OP_GLU_GEGLU_QUICK:
950:         case HTP_OP_GLU_REGLU:
951:             return htp_fusion_enabled(HTP_FUSE_MUL_MAT_NX_GLU) && fuse_mul_mat_nx_glu(sess, prev, cur);
952:         default:
953:             return false;
954:     }
955: }
956: 
```

## raw LUT payload sizes
`ggml/src/ggml-hexagon/htp/matmul-ops.h` lines 417-429

```
417: static inline size_t htp_mm_hmx_lut_bytes_raw(int wtype) {
418:     switch (wtype) {
419:         case HTP_TYPE_IQ2_XXS: return HTP_IQ2XXS_GRID_OFF + HTP_IQ2XXS_GRID_REGION;
420:         case HTP_TYPE_IQ2_XS:  return HTP_IQ2XS_GRID_OFF  + HTP_IQ2XS_GRID_REGION;
421:         case HTP_TYPE_IQ2_S:   return HTP_IQ2S_GRID_OFF   + HTP_IQ2S_GRID_REGION;
422:         case HTP_TYPE_IQ3_XXS: return HTP_IQ3XXS_GRID_OFF + HTP_IQ3XXS_GRID_REGION;
423:         case HTP_TYPE_IQ3_S:   return HTP_IQ3S_GRID_OFF   + HTP_IQ3S_GRID_REGION;
424:         default:               return 0;
425:     }
426: }
427: 
428: // Tile-aligned LUT size, used to lay out VTCM. The tile rounding hides the payload differences between types, so the fusion checks use htp_mm_hmx_lut_bytes_raw instead.
429: static inline size_t htp_mm_hmx_lut_bytes(int wtype) {
```

## backend env defaults (MM_SELECT etc.)
`ggml/src/ggml-hexagon/ggml-hexagon.cpp` lines 137-158

```
137: int    opt_mm_select     = 3; // 3 = W8A8 INT HMX -> FP16 HMX -> HVX -> CPU (default), 2 = FP16 HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU
138: int    opt_mm_fwht       = 1; // 0 = off, 1 = auto (default, Q6_K/Q8_0/F8_E4M3), 2 = always enable online block-32 FWHT in W8A8 HMX matmul
139: int    opt_fa_select     = 3; // 3 = INT HMX W8A8 (default) -> FP16 HMX -> HVX -> CPU, 2 = FP16 HMX -> HVX -> CPU, 1 = HVX -> CPU, 0 = CPU
140: int    opt_fa_split      = 1; // 1 = head-split + team-split when n_kv_heads < N_cores (default), 0 = off
141: int    opt_li_select     = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
142: int    opt_gdn_select    = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
143: int    opt_ssm_select    = 2; // 2 = HMX -> HVX, 1 = HVX, 0 = CPU (unsupported)
144: int    opt_ar_select     = 2; // 2 = fused ALLREDUCE+ADD (default), 1 = unfused ALLREDUCE, 0 = fallback to CPY+FENCE
145: int    opt_ar_scatter    = 1; // 1 = reduce-scatter the fused ALLREDUCE+ADD (default), 0 = full reduction
146: 
147: // Default PMU events, if profiling with PMU (mode=2) is enabled
148: // See https://docs.qualcomm.com/doc/80-N2040-60/topic/pmu-events.html
149: //     https://docs.qualcomm.com/doc/80-N2040-61/topic/hvx-pmu-events.html
150: static u32vec opt_pmu_evt { 0x3, 0x111, 0x100, 0x105, 0x240, 0x256, 0x7D, 0x8C };
151: 
152: int    opt_opbatch   = 2048; // max number of ops in a batch
153: int    opt_opqueue   = 8;    // max number of pending batches
154: int    opt_optrace   = 0;    // trace buffer size per thread (0 means default)
155: int    opt_oppoll    = 0;    // polling for batch completions
156: int    opt_opfusion  = 1;    // enable/disable op fusion
157: int    opt_oplower   = 1;    // lower internal F32 ops to F16 (0: off, 1: on)
158: int    opt_rt_repack = 1;    // runtime repacking: 0 = disabled, 1 = all tileable weights (default)
```

## env variable names
`ggml/src/ggml-hexagon/ggml-hexagon.cpp` lines 3734-3764

```
3734: 
3735:     const char * str_verbose  = getenv("GGML_HEXAGON_VERBOSE");
3736:     const char * str_opbatch  = getenv("GGML_HEXAGON_OPBATCH");
3737:     const char * str_opqueue  = getenv("GGML_HEXAGON_OPQUEUE");
3738:     const char * str_oppoll   = getenv("GGML_HEXAGON_OPPOLL");
3739:     const char * str_opfusion = getenv("GGML_HEXAGON_OPFUSION");
3740:     const char * str_oplower  = getenv("GGML_HEXAGON_OPLOWER");
3741:     const char * str_rt_repack = getenv("GGML_HEXAGON_RT_REPACK");
3742:     const char * str_opfilter = getenv("GGML_HEXAGON_OPFILTER");
3743:     const char * str_profile  = getenv("GGML_HEXAGON_PROFILE");
3744:     const char * str_etm      = getenv("GGML_HEXAGON_ETM");
3745:     const char * str_nhvx     = getenv("GGML_HEXAGON_NHVX");
3746:     const char * str_nhmx     = getenv("GGML_HEXAGON_NHMX");
3747:     const char * str_vtcm_size = getenv("GGML_HEXAGON_VTCM_SIZE");
3748:     const char * str_mm_select = getenv("GGML_HEXAGON_MM_SELECT");
3749:     const char * str_mm_fwht   = getenv("GGML_HEXAGON_MM_FWHT");
3750:     const char * str_fa_select = getenv("GGML_HEXAGON_FA_SELECT");
3751:     const char * str_fa_split  = getenv("GGML_HEXAGON_FA_SPLIT");
3752:     const char * str_li_select = getenv("GGML_HEXAGON_LI_SELECT");
3753:     const char * str_gdn_select = getenv("GGML_HEXAGON_GDN_SELECT");
3754:     const char * str_ssm_select = getenv("GGML_HEXAGON_SSM_SELECT");
3755:     const char * str_ar_select = getenv("GGML_HEXAGON_AR_SELECT");
3756:     const char * str_ar_scatter = getenv("GGML_HEXAGON_AR_SCATTER");
3757:     const char * str_ndev     = getenv("GGML_HEXAGON_NDEV");
3758:     const char * str_arch     = getenv("GGML_HEXAGON_ARCH");
3759:     const char * str_vmem     = getenv("GGML_HEXAGON_VMEM");
3760:     const char * str_mbuf     = getenv("GGML_HEXAGON_MBUF");
3761:     const char * str_optrace  = getenv("GGML_HEXAGON_OPTRACE");
3762:     const char * str_hostbuf  = getenv("GGML_HEXAGON_HOSTBUF");
3763:     const char * str_dma64    = getenv("GGML_HEXAGON_DMA64");
3764:     const char * str_power_mode = getenv("GGML_HEXAGON_POWER_MODE");
```

## env value loading
`ggml/src/ggml-hexagon/ggml-hexagon.cpp` lines 3804-3825

```
3804:     opt_opqueue   = str_opqueue  ? strtoul(str_opqueue, NULL, 0)          : opt_opqueue;
3805:     opt_optrace   = str_optrace  ? strtoul(str_optrace, NULL, 0)          : (opt_opbatch * HTP_TRACE_MAX_EVENTS + 131072);
3806:     opt_oppoll    = str_oppoll   ? strtoul(str_oppoll,  NULL, 0)          : (htpdrv_has_read_noblock() ? 50 : 0);
3807:     opt_opfusion  = str_opfusion ? atoi(str_opfusion)                     : opt_opfusion;
3808:     opt_oplower   = str_oplower  ? (atoi(str_oplower) != 0 ? 1 : 0)       : opt_oplower;
3809:     opt_rt_repack = str_rt_repack ? atoi(str_rt_repack)                   : opt_rt_repack;
3810:     opt_profile   = str_profile  ? atoi(str_profile)                      : 0;
3811:     opt_etm       = str_etm      ? atoi(str_etm)                          : 0;
3812:     if (str_power_mode) {
3813:         int m = htp_power_mode_from_str(str_power_mode);
3814:         if (m < 0) {
3815:             GGML_LOG_WARN("ggml-hex: unknown GGML_HEXAGON_POWER_MODE '%s', falling back to 'burst'\n", str_power_mode);
3816:         } else {
3817:             opt_power_mode = m;
3818:         }
3819:     }
3820:     opt_nhvx      = str_nhvx     ? strtoul(str_nhvx, NULL, 0)             : opt_nhvx;
3821:     opt_nhmx      = str_nhmx     ? atoi(str_nhmx)                         : opt_nhmx;
3822:     opt_vtcm_size = str_vtcm_size ? parse_size(str_vtcm_size)                 : opt_vtcm_size;
3823:     opt_mm_select = str_mm_select ? atoi(str_mm_select)                   : opt_mm_select;
3824:     opt_mm_fwht   = str_mm_fwht   ? atoi(str_mm_fwht)                     : opt_mm_fwht;
3825:     opt_fa_select = str_fa_select ? atoi(str_fa_select)                   : opt_fa_select;
```

## documented MM_SELECT default and env list
`docs/backend/snapdragon/README.md` lines 401-434

```
401:   - `0x1,...,0x8`: Extended profile with per-op `usecs`, `cycles` and custom PMU counter data
402: 
403:   The logging output can be saved to a file or piped directly into the post-processing script:
404: 
405:   ```bash
406:   ./scripts/snapdragon/run.py --target adb --hex-profile 1 -- llama-cli ... |& \
407:       ./scripts/snapdragon/ggml-hexagon-profile.py -
408:   ```
409: 
410: - `GGML_HEXAGON_OPFILTER=regex`
411:   Filters (disables) Ops matching the regex pattern (configurable via `--hex-opfilter` in `run.py`):
412: 
413:   ```bash
414:   # Disable Flash Attention on Hexagon (falls back to CPU or GPU)
415:   ./scripts/snapdragon/run.py --target adb --hex-opfilter "FLASH_ATTN_EXT" -- llama-cli ...
416: 
417:   # Disable ADD and SUB on Hexagon (fall back to CPU or GPU)
418:   ./scripts/snapdragon/run.py --target adb --hex-opfilter "ADD|SUB" -- llama-cli ...
419:   ```
420: 
421: - `GGML_HEXAGON_OPLOWER=N`
422:   Controls internal FP32-to-FP16 activation tensor lowering inside HTP opbatches (configurable via `--hex-oplower` in `run.py`):
423: 
424:   - `0`: Disabled - keep internal activations in FP32
425:   - `1`: Enabled (default) - lower internal `FP32` activation tensors across the opbatch to `FP16` while respecting `GGML_PREC_F32` hints
426: 
427: - `GGML_HEXAGON_MM_SELECT=N`
428:   Selects the matrix multiplication engine on HTP (configurable via `--hex-mm-select` in `run.py`):
429: 
430:   - `0`: Disabled (falls back to CPU or GPU)
431:   - `1`: HVX vector kernels only
432:   - `2`: `FP16` HMX matrix engine
433:   - `3`: `W8A8` integer HMX matrix engine (default)
434: 
```

## production command env (only LD_LIBRARY_PATH)
`llada-htp/phase03-termination/07-production-preset.md` lines 90-103

```
90: W4.1 の Task A は probe で 16 run 検証した。以下は IQ4_XS 用の CLI 直接実行形:
91: 
92: ```sh
93: export MSYS_NO_PATHCONV=1
94: export NPU_ADB=D:/android-sdk/platform-tools/adb.exe
95: export NPU_ADB_SERIAL=192.168.55.12:5555
96: # gate 取得後 (例: bash /d/npu-gate/gate.sh with --project llada --min-mem 7 -- <script>)
97: cd /data/local/tmp/llada
98: LD_LIBRARY_PATH=/data/local/tmp/llada/lib \
99: /data/local/tmp/llada/bin/llama-diffusion-cli \
100:   -m /data/local/tmp/llada/models/iLLaDA-8B-Instruct-IQ4_XS.gguf \
101:   -p "$(cat /data/local/tmp/llada/prompts/math.txt)" \
102:   -ngl 33 -t 16 -c 192 -b 160 -ub 160 \
103:   --diffusion-block-length 32 --diffusion-steps 160 \
```
