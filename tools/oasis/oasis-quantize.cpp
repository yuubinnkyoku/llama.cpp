// Quantize the Oasis DiT GGUF in place, or report the error of one candidate type.
//
// The llama-quantize tool needs a model arch that it knows, and oasis is not one. This
// tool does the same work on the GGUF alone: read the tensor table, encode rows with
// ggml_quantize_chunk, write a new GGUF with the same metadata.
//
//   llama-oasis-quantize --in dit-f32.gguf --out dit-q.gguf --scheme mix-iq4
//   llama-oasis-quantize --in dit-f32.gguf --report IQ4_XS,IQ2_S,Q4_K
//
// Report mode prints one CSV row per tensor and type, then an aggregate weighted by the
// MAC count of one DiT step. It exists so the format choice is measured on the real
// weights with the same encoder the device runs, not on a python reimplementation.
#include "ggml.h"
#include "gguf.h"

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <map>
#include <string>
#include <vector>

static ggml_type type_by_name(const std::string & name) {
    // ggml_type_name returns lower case names such as q4_K; compare without case so a
    // scheme can stay readable.
    auto lower = [](std::string s) {
        for (char & c : s) {
            if (c >= 'A' && c <= 'Z') {
                c = (char) (c - 'A' + 'a');
            }
        }
        return s;
    };
    const std::string want = lower(name);
    for (int t = 0; t < GGML_TYPE_COUNT; ++t) {
        if (want == lower(ggml_type_name((ggml_type) t))) {
            return (ggml_type) t;
        }
    }
    return GGML_TYPE_COUNT;
}

// Class of one DiT tensor, by name. The classes are what a scheme maps to a type: the
// mlp and attention weights carry the MACs, the conditioning blocks are small and
// precision sensitive, the patch embed has a 64 wide K that rules out the 256 block types.
static const char * tensor_class(const char * name) {
    if (strstr(name, "x_embedder") != nullptr) return "embed";
    if (strstr(name, "mlp.fc1")    != nullptr) return "mlp1";
    if (strstr(name, "mlp.fc2")    != nullptr) return "mlp2";
    if (strstr(name, "to_qkv")     != nullptr) return "qkv";
    if (strstr(name, "to_out")     != nullptr) return "out";
    if (strstr(name, "adaLN")      != nullptr) return "cond";
    if (strstr(name, "t_embedder") != nullptr) return "cond";
    if (strstr(name, "external_cond") != nullptr) return "cond";
    return "other";
}

struct scheme {
    const char * name;
    const char * mlp1;
    const char * mlp2;
    const char * qkv;
    const char * out;
    const char * cond;
    const char * embed;
    const char * other;
};

// The conditioning weights and the small projections stay at 8 bits: they are a third of
// the parameters and the measured outlier structure there is the worst in the model, while
// their MAC count is one token per step.
static const scheme schemes[] = {
    { "mix-iq4",   "IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ4_XS", "Q8_0", "Q8_0", "Q8_0" },
    { "mix-iq4q6", "IQ4_XS", "IQ4_XS", "IQ4_XS", "IQ4_XS", "Q6_K", "Q8_0", "Q8_0" },
    { "mix-iq3",   "IQ3_S",  "IQ3_S",  "IQ3_S",  "IQ3_S",  "Q8_0", "Q8_0", "Q8_0" },
    { "mix-iq2",   "IQ2_S",  "IQ2_S",  "IQ2_S",  "IQ2_S",  "Q8_0", "Q8_0", "Q8_0" },
    { "mix-q4k",   "Q4_K",   "Q4_K",   "Q4_K",   "Q4_K",   "Q8_0", "Q8_0", "Q8_0" },
    { "mix-q6k",   "Q6_K",   "Q6_K",   "Q6_K",   "Q6_K",   "Q8_0", "Q8_0", "Q8_0" },
    { "mix-q8",    "Q8_0",   "Q8_0",   "Q8_0",   "Q8_0",   "Q8_0", "Q8_0", "Q8_0" },
};

static ggml_type scheme_type(const scheme & s, const char * cls) {
    if (strcmp(cls, "mlp1") == 0) return type_by_name(s.mlp1);
    if (strcmp(cls, "mlp2") == 0) return type_by_name(s.mlp2);
    if (strcmp(cls, "qkv")  == 0) return type_by_name(s.qkv);
    if (strcmp(cls, "out")  == 0) return type_by_name(s.out);
    if (strcmp(cls, "cond") == 0) return type_by_name(s.cond);
    if (strcmp(cls, "embed") == 0) return type_by_name(s.embed);
    return type_by_name(s.other);
}

// Target type of one tensor under a scheme. A tensor keeps its stored type when the
// target block size does not divide the row, so a 64 wide embed row never reaches a
// 256 block type. 1-D tensors stay f32: biases and the rope tables are read as float.
static ggml_type target_type(ggml_type src, const scheme & s, const char * cls, int64_t k, int n_dims) {
    if (n_dims <= 1) {
        return GGML_TYPE_F32;
    }
    const ggml_type want = scheme_type(s, cls);
    if (want >= GGML_TYPE_COUNT) {
        return src;
    }
    if (k % ggml_blck_size(want) != 0) {
        return src;
    }
    if (ggml_quantize_requires_imatrix(want)) {
        return src;
    }
    return want;
}

struct tensor_meta {
    std::string name;
    ggml_type   type;
    int         n_dims;
    int64_t     ne[GGML_MAX_DIMS];
    int64_t     offset;
    size_t      size;
};

static std::vector<tensor_meta> read_meta(const gguf_context * g) {
    std::vector<tensor_meta> out;
    const int64_t n = gguf_get_n_tensors(g);
    out.reserve(n);
    for (int64_t i = 0; i < n; ++i) {
        tensor_meta m;
        m.name  = gguf_get_tensor_name(g, i);
        m.type  = gguf_get_tensor_type(g, i);
        m.offset = (int64_t) gguf_get_tensor_offset(g, i);
        m.size  = gguf_get_tensor_size(g, i);
        const int64_t * ne = gguf_get_tensor_ne(g, i);
        m.n_dims = 1;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            m.ne[d] = ne[d];
            if (ne[d] > 1) {
                m.n_dims = d + 1;
            }
        }
        out.push_back(m);
    }
    return out;
}

static void read_tensor(std::ifstream & fin, size_t data_off, const tensor_meta & m, std::vector<uint8_t> & buf) {
    buf.resize(m.size);
    fin.seekg((std::streamoff) (data_off + (size_t) m.offset), std::ios::beg);
    fin.read(reinterpret_cast<char *>(buf.data()), (std::streamsize) m.size);
    if (!fin) {
        fprintf(stderr, "read failed for %s\n", m.name.c_str());
        exit(1);
    }
}

// Encode every row of a 2-D f32 tensor into the tiled-agnostic ggml blocks the type
// defines. The GGUF stores the same layout, the HTP repack happens at upload.
static void quantize_rows(ggml_type type, const float * src, uint8_t * dst, int64_t k, int64_t rows) {
    ggml_quantize_chunk(type, src, dst, 0, rows, k, nullptr);
}

static int run_report(const char * path, const std::vector<ggml_type> & types, int64_t tokens, int64_t max_rows) {
    struct gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(path, params);
    if (g == nullptr) {
        fprintf(stderr, "cannot open %s\n", path);
        return 1;
    }
    const size_t data_off = gguf_get_data_offset(g);
    const std::vector<tensor_meta> meta = read_meta(g);
    std::ifstream fin(path, std::ios::binary);

    printf("tensor,type,rows,k,rel,rms_rel,max_abs,bytes,params,mac\n");
    std::vector<double> mac_sum(types.size(), 0.0), mac_err(types.size(), 0.0);
    std::vector<size_t> total_bytes(types.size(), 0);
    std::vector<double> worst_rel(types.size(), 0.0);
    std::vector<size_t> param_count(types.size(), 0);

    std::vector<uint8_t> src;
    std::vector<float>   f32;
    std::vector<uint8_t> q;
    std::vector<float>   back;

    for (const tensor_meta & m : meta) {
        if (m.n_dims != 2) {
            continue;
        }
        const int64_t k = m.ne[0];
        const int64_t rows = m.ne[1];
        if (m.type != GGML_TYPE_F32) {
            fprintf(stderr, "%s is not f32, skipping\n", m.name.c_str());
            continue;
        }
        read_tensor(fin, data_off, m, src);
        // The LUT based encoders cost seconds per tensor; a strided row sample keeps the
        // candidate table affordable and still hits the outlier rows.
        int64_t stride = 1;
        int64_t rows_eff = rows;
        if (max_rows > 0 && rows > max_rows) {
            stride = (rows + max_rows - 1) / max_rows;
            rows_eff = (rows + stride - 1) / stride;
        }
        f32.resize((size_t) (k * rows_eff));
        for (int64_t r = 0; r < rows_eff; ++r) {
            const float * src_row = reinterpret_cast<const float *>(src.data()) + (size_t) (r * stride * k);
            memcpy(f32.data() + (size_t) (r * k), src_row, (size_t) k * sizeof(float));
        }

        // The conditioning matmuls run one token per step, the token matmuls run the window.
        const bool   is_cond = strcmp(tensor_class(m.name.c_str()), "cond") == 0;
        const double mac = (double) k * (double) rows * (is_cond ? 1.0 : (double) tokens);
        for (size_t ti = 0; ti < types.size(); ++ti) {
            const ggml_type type = types[ti];
            if (k % ggml_blck_size(type) != 0 || ggml_quantize_requires_imatrix(type)) {
                continue;
            }
            const size_t row_size = ggml_row_size(type, k);
            const size_t bytes = row_size * (size_t) rows;
            q.resize(row_size * (size_t) rows_eff);
            quantize_rows(type, f32.data(), q.data(), k, rows_eff);

            const ggml_type_traits * traits = ggml_get_type_traits(type);
            double sum2 = 0.0, max_abs = 0.0, src2 = 0.0;
            back.resize((size_t) k);
            for (int64_t r = 0; r < rows_eff; ++r) {
                traits->to_float(q.data() + (size_t) r * row_size, back.data(), k);
                const float * s = f32.data() + (size_t) r * (size_t) k;
                for (int64_t i = 0; i < k; ++i) {
                    const double d = (double) s[i] - (double) back[(size_t) i];
                    sum2 += d * d;
                    src2 += (double) s[i] * (double) s[i];
                    const double ad = fabs(d);
                    if (ad > max_abs) {
                        max_abs = ad;
                    }
                }
            }
            const double rel = sqrt(sum2 / src2);
            const double rms_rel = sqrt(sum2 / (double) (k * rows_eff)) / sqrt(src2 / (double) (k * rows_eff));
            printf("%s,%s,%lld,%lld,%.6e,%.6e,%.6e,%zu,%lld,%.0f\n", m.name.c_str(), ggml_type_name(type),
                   (long long) rows_eff, (long long) k, rel, rms_rel, max_abs, bytes,
                   (long long) (k * rows), mac);
            mac_sum[ti] += mac;
            mac_err[ti] += rel * mac;
            total_bytes[ti] += bytes;
            param_count[ti] += (size_t) (k * rows);
            if (rel > worst_rel[ti]) {
                worst_rel[ti] = rel;
            }
        }
    }

    printf("type,total_bytes,bpw,mac_weighted_rel,worst_rel\n");
    for (size_t ti = 0; ti < types.size(); ++ti) {
        if (param_count[ti] == 0) {
            continue;
        }
        const double bpw = 8.0 * (double) total_bytes[ti] / (double) param_count[ti];
        const double agg = mac_sum[ti] > 0.0 ? mac_err[ti] / mac_sum[ti] : 0.0;
        printf("%s,%zu,%.4f,%.6e,%.6e\n", ggml_type_name(types[ti]), total_bytes[ti], bpw, agg, worst_rel[ti]);
    }
    fin.close();
    gguf_free(g);
    return 0;
}

// Exact error of a converted file: dequantize every tensor and compare it with the f32
// source, tensor by tensor. This is the number the weight gate is proposed from, and it
// covers the mix as stored, not one type at a time.
static int run_check(const char * in_path, const char * ref_path, int64_t tokens) {
    struct gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(in_path, params);
    gguf_context * r = gguf_init_from_file(ref_path, params);
    if (g == nullptr || r == nullptr) {
        fprintf(stderr, "cannot open %s or %s\n", in_path, ref_path);
        return 1;
    }
    const size_t data_off = gguf_get_data_offset(g);
    const size_t ref_off  = gguf_get_data_offset(r);
    const std::vector<tensor_meta> meta = read_meta(g);
    std::ifstream fin(in_path, std::ios::binary);
    std::ifstream fr(ref_path, std::ios::binary);

    printf("tensor,rows,k,rel,rms_rel,max_abs,mac\n");
    double sum2 = 0.0, src2 = 0.0, mac_err = 0.0, mac_sum = 0.0;
    double worst = 0.0;
    std::string worst_name;

    std::vector<uint8_t> src, ref;
    std::vector<float>   back;
    for (const tensor_meta & m : meta) {
        const int64_t id = gguf_find_tensor(r, m.name.c_str());
        if (id < 0) {
            fprintf(stderr, "reference has no %s\n", m.name.c_str());
            continue;
        }
        tensor_meta rm;
        rm.name = m.name;
        rm.type = gguf_get_tensor_type(r, id);
        rm.offset = (int64_t) gguf_get_tensor_offset(r, id);
        rm.size = gguf_get_tensor_size(r, id);
        rm.n_dims = m.n_dims;
        for (int d = 0; d < GGML_MAX_DIMS; ++d) {
            rm.ne[d] = m.ne[d];
        }
        if (rm.type != GGML_TYPE_F32) {
            fprintf(stderr, "reference %s is not f32\n", m.name.c_str());
            continue;
        }
        read_tensor(fin, data_off, m, src);
        read_tensor(fr, ref_off, rm, ref);

        const int64_t k = m.ne[0];
        const int64_t rows = m.n_dims <= 1 ? 1 : m.ne[1];
        const size_t in_row = ggml_row_size(m.type, k);
        const ggml_type_traits * traits = ggml_get_type_traits(m.type);
        double t_sum2 = 0.0, t_src2 = 0.0, t_max = 0.0;
        back.resize((size_t) k);
        for (int64_t row = 0; row < rows; ++row) {
            if (m.type == GGML_TYPE_F32) {
                memcpy(back.data(), src.data() + (size_t) row * in_row, (size_t) k * sizeof(float));
            } else {
                traits->to_float(src.data() + (size_t) row * in_row, back.data(), k);
            }
            const float * rf = reinterpret_cast<const float *>(ref.data()) + (size_t) row * (size_t) k;
            for (int64_t i = 0; i < k; ++i) {
                const double d = (double) back[(size_t) i] - (double) rf[i];
                t_sum2 += d * d;
                t_src2 += (double) rf[i] * (double) rf[i];
                const double ad = fabs(d);
                if (ad > t_max) {
                    t_max = ad;
                }
            }
        }
        const double rel = t_src2 > 0.0 ? sqrt(t_sum2 / t_src2) : 0.0;
        const double rms_rel = t_src2 > 0.0 ? sqrt(t_sum2 / (double) (k * rows)) / sqrt(t_src2 / (double) (k * rows)) : 0.0;
        const bool   is_cond = strcmp(tensor_class(m.name.c_str()), "cond") == 0;
        const double mac = (double) k * (double) rows * (is_cond ? 1.0 : (double) tokens);
        printf("%s,%lld,%lld,%.6e,%.6e,%.6e,%.0f\n", m.name.c_str(), (long long) rows, (long long) k,
               rel, rms_rel, t_max, mac);
        sum2 += t_sum2;
        src2 += t_src2;
        mac_sum += mac;
        mac_err += rel * mac;
        if (rel > worst) {
            worst = rel;
            worst_name = m.name;
        }
    }
    printf("total,rel=%.6e,mac_weighted_rel=%.6e,worst=%.6e,%s\n", sqrt(sum2 / src2), mac_err / mac_sum,
           worst, worst_name.c_str());
    fin.close();
    fr.close();
    gguf_free(g);
    gguf_free(r);
    return 0;
}

static int run_convert(const char * in_path, const char * out_path, const scheme & s) {
    struct gguf_init_params params = { /*.no_alloc =*/ true, /*.ctx =*/ nullptr };
    gguf_context * g = gguf_init_from_file(in_path, params);
    if (g == nullptr) {
        fprintf(stderr, "cannot open %s\n", in_path);
        return 1;
    }
    const size_t data_off = gguf_get_data_offset(g);
    const std::vector<tensor_meta> meta = read_meta(g);
    std::ifstream fin(in_path, std::ios::binary);

    gguf_context * out = gguf_init_empty();
    gguf_set_kv(out, g);

    ggml_init_params ip = { /*.mem_size =*/ (size_t) 1024 * 1024, /*.mem_buffer =*/ nullptr, /*.no_alloc =*/ true };
    ggml_context * scratch = ggml_init(ip);

    std::vector<uint8_t> src;
    // gguf_set_tensor_data stores the pointer, it does not copy, so every tensor keeps its
    // own buffer: moving the outer vector does not move the heap block behind each entry.
    std::vector<std::vector<uint8_t>> keep(meta.size());
    size_t bytes_in = 0, bytes_out = 0;
    std::map<std::string, int> class_count;

    for (size_t ti = 0; ti < meta.size(); ++ti) {
        const tensor_meta & m = meta[ti];
        const char * cls = tensor_class(m.name.c_str());
        const ggml_type type = target_type(m.type, s, cls, m.ne[0], m.n_dims);
        read_tensor(fin, data_off, m, src);
        bytes_in += src.size();

        std::vector<uint8_t> & dst = keep[ti];
        if (type == m.type) {
            dst = src;
        } else {
            const size_t row_size = ggml_row_size(type, m.ne[0]);
            dst.resize(row_size * (size_t) m.ne[1]);
            if (m.type != GGML_TYPE_F32) {
                fprintf(stderr, "%s: source must be f32 to quantize\n", m.name.c_str());
                return 1;
            }
            quantize_rows(type, reinterpret_cast<const float *>(src.data()), dst.data(), m.ne[0], m.ne[1]);
        }
        bytes_out += dst.size();

        ggml_tensor * t = ggml_new_tensor(scratch, type, m.n_dims, m.ne);
        snprintf(t->name, sizeof(t->name), "%s", m.name.c_str());
        gguf_add_tensor(out, t);
        gguf_set_tensor_data(out, m.name.c_str(), dst.data());

        class_count[std::string(cls) + "/" + ggml_type_name(type)]++;
        printf("%-44s %-8s %-8s %8.1f MiB -> %8.1f MiB\n", m.name.c_str(), cls, ggml_type_name(type),
               (double) src.size() / (1024.0 * 1024.0), (double) dst.size() / (1024.0 * 1024.0));
    }

    for (const auto & kv : class_count) {
        printf("class %-20s %d tensors\n", kv.first.c_str(), kv.second);
    }
    printf("total %.2f GiB -> %.2f GiB\n", (double) bytes_in / (1024.0 * 1024.0 * 1024.0),
           (double) bytes_out / (1024.0 * 1024.0 * 1024.0));

    const bool ok = gguf_write_to_file(out, out_path, false);
    ggml_free(scratch);
    gguf_free(out);
    gguf_free(g);
    fin.close();
    if (!ok) {
        fprintf(stderr, "write failed\n");
        return 1;
    }
    return 0;
}

static void usage(const char * prog) {
    printf("usage: %s --in dit.gguf --out dit-q.gguf --scheme NAME\n", prog);
    printf("       %s --in dit.gguf --report TYPE[,TYPE...] [--tokens N]\n", prog);
    printf("schemes:");
    for (const scheme & s : schemes) {
        printf(" %s", s.name);
    }
    printf("\n");
}

int main(int argc, char ** argv) {
    std::string in_path, out_path, scheme_name, report, check_path;
    int64_t tokens = 144;
    int64_t max_rows = 0;

    for (int i = 1; i < argc; ++i) {
        const std::string a = argv[i];
        auto next = [&]() -> std::string { return i + 1 < argc ? argv[++i] : std::string(); };
        if (a == "--in")          { in_path = next(); }
        else if (a == "--out")    { out_path = next(); }
        else if (a == "--scheme") { scheme_name = next(); }
        else if (a == "--report") { report = next(); }
        else if (a == "--check")  { check_path = next(); }
        else if (a == "--tokens") { tokens = atoll(next().c_str()); }
        else if (a == "--max-rows") { max_rows = atoll(next().c_str()); }
        else if (a == "--help" || a == "-h") { usage(argv[0]); return 0; }
        else { fprintf(stderr, "unknown argument %s\n", a.c_str()); return 1; }
    }
    if (in_path.empty()) {
        usage(argv[0]);
        return 1;
    }
    if (!check_path.empty()) {
        return run_check(in_path.c_str(), check_path.c_str(), tokens);
    }
    if (!report.empty()) {
        std::vector<ggml_type> types;
        size_t pos = 0;
        while (pos <= report.size()) {
            const size_t comma = report.find(',', pos);
            const std::string one = report.substr(pos, comma == std::string::npos ? std::string::npos : comma - pos);
            if (!one.empty()) {
                const ggml_type t = type_by_name(one);
                if (t == GGML_TYPE_COUNT) {
                    fprintf(stderr, "unknown type %s\n", one.c_str());
                    return 1;
                }
                types.push_back(t);
            }
            if (comma == std::string::npos) {
                break;
            }
            pos = comma + 1;
        }
        return run_report(in_path.c_str(), types, tokens, max_rows);
    }
    const scheme * s = nullptr;
    for (const scheme & cand : schemes) {
        if (scheme_name == cand.name) {
            s = &cand;
        }
    }
    if (s == nullptr || out_path.empty()) {
        usage(argv[0]);
        return 1;
    }
    return run_convert(in_path.c_str(), out_path.c_str(), *s);
}
