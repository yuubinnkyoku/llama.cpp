#include "oasis.h"

#include "ggml-impl.h"

#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <map>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

// Per op timing of one graph. The graph runs one node at a time, so the numbers are wall
// time per node with the normal thread pool. This path is for the CPU backend only.

namespace {

struct op_stat {
    int64_t us    = 0;
    int64_t calls = 0;
};

struct profile_state {
    bool    enabled = false;
    int64_t graphs  = 0;
    int64_t nodes   = 0;
    int64_t us      = 0;
    std::map<int, op_stat> by_op;
};

profile_state g_state;

const char * op_class(enum ggml_op op) {
    switch (op) {
        case GGML_OP_MUL_MAT:
        case GGML_OP_MUL_MAT_ID:
            return "matmul";
        case GGML_OP_FLASH_ATTN_EXT:
            return "attention";
        case GGML_OP_RMS_NORM:
        case GGML_OP_NORM:
        case GGML_OP_GROUP_NORM:
        case GGML_OP_L2_NORM:
            return "norm";
        case GGML_OP_ROPE:
            return "rope";
        case GGML_OP_ADD:
        case GGML_OP_ADD1:
        case GGML_OP_SUB:
        case GGML_OP_MUL:
        case GGML_OP_DIV:
        case GGML_OP_UNARY:
        case GGML_OP_SCALE:
        case GGML_OP_SOFT_MAX:
        case GGML_OP_SUM_ROWS:
            return "elementwise";
        case GGML_OP_CPY:
        case GGML_OP_CONT:
        case GGML_OP_PERMUTE:
        case GGML_OP_RESHAPE:
        case GGML_OP_VIEW:
        case GGML_OP_TRANSPOSE:
        case GGML_OP_GET_ROWS:
            return "copy";
        default:
            return "other";
    }
}

void add_class(const char * cls, const op_stat & s, std::map<std::string, op_stat> & out) {
    op_stat & d = out[cls];
    d.us    += s.us;
    d.calls += s.calls;
}

} // namespace

bool oasis_profile_enabled() {
    return g_state.enabled;
}

void oasis_profile_graph(ggml_backend_t backend, ggml_cgraph * gf) {
    if (!g_state.enabled) {
        return;
    }
    g_state.graphs++;
    for (int i = 0; i < gf->n_nodes; ++i) {
        ggml_tensor * node = gf->nodes[i];
        // the node order is topological, so one node alone is a valid graph
        ggml_cgraph sub = *gf;
        sub.nodes   = gf->nodes + i;
        sub.n_nodes = 1;

        const int64_t t0 = ggml_time_us();
        const ggml_status status = ggml_backend_graph_compute(backend, &sub);
        const int64_t dt = ggml_time_us() - t0;
        if (status != GGML_STATUS_SUCCESS) {
            throw std::runtime_error("oasis: op profile compute failed");
        }
        op_stat & s = g_state.by_op[(int) node->op];
        s.us    += dt;
        s.calls += 1;
        g_state.nodes++;
        g_state.us += dt;
    }
}

void oasis_profile_enable() {
    g_state.enabled = true;
}

void oasis_profile_report(const char * tag) {
    if (!g_state.enabled) {
        return;
    }
    if (g_state.graphs == 0) {
        printf("oasis-profile %s: no graphs\n", tag);
        return;
    }
    const double total_ms = (double) g_state.us / 1000.0;
    printf("oasis-profile %s graphs %lld nodes %lld sum_ms %.1f\n",
            tag, (long long) g_state.graphs, (long long) g_state.nodes, total_ms);

    std::map<std::string, op_stat> classes;
    for (const auto & kv : g_state.by_op) {
        add_class(op_class((enum ggml_op) kv.first), kv.second, classes);
    }

    printf("oasis-profile %-12s %-12s %8s %12s %10s %8s\n",
            tag, "class", "calls", "total_ms", "per_call_us", "share");
    for (const char * cls : { "matmul", "attention", "norm", "rope", "elementwise", "copy", "other" }) {
        auto it = classes.find(cls);
        if (it == classes.end()) {
            continue;
        }
        const op_stat & s = it->second;
        printf("oasis-profile %-12s %-12s %8lld %12.1f %10.1f %7.1f%%\n",
                tag, cls, (long long) s.calls, (double) s.us / 1000.0,
                (double) s.us / (double) s.calls, 100.0 * (double) s.us / (double) g_state.us);
    }

    // per op rows, heaviest first
    std::vector<std::pair<int, op_stat>> rows(g_state.by_op.begin(), g_state.by_op.end());
    std::sort(rows.begin(), rows.end(), [](const auto & a, const auto & b) {
        return a.second.us > b.second.us;
    });
    for (const auto & r : rows) {
        printf("oasis-profile %-12s %-12s %8lld %12.1f %10.1f %7.1f%%\n",
                tag, ggml_op_name((enum ggml_op) r.first), (long long) r.second.calls,
                (double) r.second.us / 1000.0, (double) r.second.us / (double) r.second.calls,
                100.0 * (double) r.second.us / (double) g_state.us);
    }
    fflush(stdout);

    g_state.graphs = 0;
    g_state.nodes  = 0;
    g_state.us     = 0;
    g_state.by_op.clear();
}
