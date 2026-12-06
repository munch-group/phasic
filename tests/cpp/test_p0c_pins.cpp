// Refactor phase 0c (plans-and-findings/core-ssot-p0c-core-fixes-plan.md):
// CTest pins through the C++ API.
//   - D-1 (OI-088): phasic::Graph::moments(k) right for k >= 21 (the long
//     factorial overflowed from 21!), checked at k = 12, 13, 20, 21, 25.
//   - D-10 (OI-033): Graph::discretize refuses a non-finite or non-positive
//     fixed rate, a callback returning NaN or a negative rate, and an empty
//     callback; a fixed rate above 1 is accepted.
// The D-2 assignment cases run as separate CTest entries from
// scripts/asan/cpp_api_cases.cpp (CMakeLists.txt).
#include "phasiccpp.h"

#include <cmath>
#include <cstdio>
#include <functional>
#include <limits>
#include <stdexcept>
#include <string>
#include <vector>

static int failures = 0;

#define CHECK(cond, ...) do { if (!(cond)) { std::printf("FAIL %s:%d: ", __FILE__, __LINE__); \
    std::printf(__VA_ARGS__); std::printf("\n"); ++failures; } } while (0)

static phasic::Graph exponential(double rate) {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto a = g.find_or_create_vertex({1});
    auto t = g.find_or_create_vertex({2});
    s.add_edge(a, 1.0);
    a.add_edge(t, rate);
    return g;
}

static void moments_closed_form() {
    const int ks[] = {12, 13, 20, 21, 25};
    for (int k : ks) {
        phasic::Graph g = exponential(1.0);
        std::vector<double> m = g.moments(k);
        CHECK((int) m.size() == k, "moments(%d) returned %zu values", k, m.size());
        long double fact = 1.0L;
        for (int j = 1; j <= k && j <= (int) m.size(); ++j) {
            fact *= (long double) j;              // E[T^j] = j! at rate 1
            double rel = std::fabs((double) ((m[j - 1] - fact) / fact));
            CHECK(rel < 1e-13, "moments(%d)[%d] = %.17g, expected %.17Lg (rel %.3g)",
                  k, j, m[j - 1], fact, rel);
        }
    }
}

// expects a std::invalid_argument whose message contains `needle`
static void expect_invalid(const char *what, const std::function<void()> &f,
                           const std::string &needle) {
    try {
        f();
        CHECK(false, "%s: no exception", what);
    } catch (const std::invalid_argument &e) {
        CHECK(std::string(e.what()).find(needle) != std::string::npos,
              "%s: message '%s' lacks '%s'", what, e.what(), needle.c_str());
    } catch (const std::exception &e) {
        CHECK(false, "%s: wrong exception type, message '%s'", what, e.what());
    }
}

static phasic::Graph continuous_chain() {
    phasic::Graph g(1);
    auto s = g.starting_vertex();
    auto a = g.find_or_create_vertex({1});
    auto b = g.find_or_create_vertex({2});
    auto t = g.find_or_create_vertex(std::vector<int>{3});  // ({0} would pick the int* overload)
    s.add_edge(a, 1.0);
    a.add_edge(b, 2.0);
    b.add_edge(t, 3.0);
    return g;
}

static void discretize_pins() {
    const double nan = std::numeric_limits<double>::quiet_NaN();
    expect_invalid("discretize(NaN)", [&] { continuous_chain().discretize(nan); },
                   "rate must be larger than 0 and finite, got nan");
    expect_invalid("discretize(0.0)", [&] { continuous_chain().discretize(0.0); },
                   "rate must be larger than 0 and finite, got 0.0");
    expect_invalid("discretize(-1.0)", [&] { continuous_chain().discretize(-1.0); },
                   "rate must be larger than 0 and finite, got -1.0");
    expect_invalid("discretize(inf)",
                   [&] { continuous_chain().discretize(std::numeric_limits<double>::infinity()); },
                   "rate must be larger than 0 and finite");

    // a fixed rate above 1 is accepted (before 2026-10 it had to be < 1)
    try {
        phasic::Graph g = continuous_chain();
        size_t n = g.vertices_length();
        phasic::DiscretizeResult r = g.discretize(2.0);
        CHECK(r.graph.vertices_length() > n, "discretize(2.0) added no auxiliary vertex");
        CHECK(g.vertices_length() == n, "discretize(2.0) changed the original graph");
    } catch (const std::exception &e) {
        CHECK(false, "discretize(2.0) threw '%s'", e.what());
    }

    expect_invalid("callback returning NaN",
                   [&] { continuous_chain().discretize(
                             std::function<double(const std::vector<int>&)>(
                                 [&](const std::vector<int>&) { return nan; })); },
                   "the callable returned nan");
    expect_invalid("callback returning a negative rate",
                   [&] { continuous_chain().discretize(
                             std::function<double(const std::vector<int>&)>(
                                 [](const std::vector<int>&) { return -0.5; })); },
                   "the rate must be finite and >= 0");
    expect_invalid("empty callback",
                   [&] { continuous_chain().discretize(
                             std::function<double(const std::vector<int>&)>()); },
                   "the rate callback is empty");
}

int main() {
    moments_closed_form();
    discretize_pins();
    if (failures) {
        std::printf("%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("ALL OK\n");
    return 0;
}
