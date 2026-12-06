// Phase 0c Batch 0.3 (iv): the cost of the whole-graph row check D-6 (a)
// adds to the discrete reward transform, isolated. Builds the model shape of
// probe_transform_cost.py (a chain of N vertices, forward weight 0.2-0.5,
// 30% back-edges and 30% skip-7 edges of weight < 0.1; rows < 1) with the
// C++ API, then times ptd_dph_validate_row_sums alone and
// Graph::dph_reward_transform (which on the tip runs that check first),
// median of REPS. usage: probe_rowcheck_cost N REPS
#include "phasiccpp.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

static double median(std::vector<double> v) {
    std::sort(v.begin(), v.end());
    return v[v.size() / 2];
}

int main(int argc, char **argv) {
    int N = argc > 1 ? std::atoi(argv[1]) : 60000;
    int REPS = argc > 2 ? std::atoi(argv[2]) : 31;
    std::mt19937_64 rng(20261206);
    std::uniform_real_distribution<double> U(0.0, 1.0);
    phasic::Graph g(1);
    std::vector<phasic::Vertex> vs;
    vs.reserve(N);
    for (int k = 1; k <= N; ++k) vs.push_back(g.find_or_create_vertex({k}));
    g.starting_vertex().add_edge(vs[0], 1.0);
    for (int k = 0; k < N - 1; ++k) {
        vs[k].add_edge(vs[k + 1], 0.2 + 0.3 * U(rng));
        if (k > 10 && U(rng) < 0.3) {
            int back = (int) (U(rng) * (k - 5));
            vs[k].add_edge(vs[back], 0.1 * U(rng));
        }
        if (k + 7 < N && U(rng) < 0.3) vs[k].add_edge(vs[k + 7], 0.1 * U(rng));
    }
    size_t n = g.vertices_length();
    std::vector<int> rewards(n, 0);
    for (size_t i = 1; i < n; ++i) { double u = U(rng); rewards[i] = u < 0.25 ? 0 : (u < 0.75 ? 1 : 2); }

    std::vector<double> tc, tt;
    int bad = 0;
    for (int r = 0; r < REPS; ++r) {
        auto t0 = std::chrono::steady_clock::now();
        bad += ptd_dph_validate_row_sums(g.c_graph());
        auto t1 = std::chrono::steady_clock::now();
        phasic::Graph h = g.dph_reward_transform(rewards);
        auto t2 = std::chrono::steady_clock::now();
        tc.push_back(std::chrono::duration<double, std::milli>(t1 - t0).count());
        tt.push_back(std::chrono::duration<double, std::milli>(t2 - t1).count());
        if (r == 0) std::printf("transformed vertices %zu\n", (size_t) h.vertices_length());
    }
    double mc = median(tc), mt = median(tt);
    std::printf("N=%zu reps=%d invalid=%d row check median %.3f ms; transform median %.1f ms; ratio %.3f%%\n",
                n, REPS, bad, mc, mt, 100.0 * mc / mt);
    return 0;
}
