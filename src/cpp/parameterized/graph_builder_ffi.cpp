#include "graph_builder_ffi.hpp"
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#include <string>
#include <memory>
#include <limits>
#include <mutex>
#include <atomic>
#include <algorithm>
#include <cstdlib>
#include <functional>
#include <initializer_list>
#include <utility>
#include <cstring>   // std::strncpy in BatchError (allocation-free error recording)
#include <nlohmann/json.hpp>

#ifdef PHASIC_HAVE_OPENMP
#include <omp.h>
#endif

extern "C" {
#include "../../c/phasic_log.h"
}

namespace phasic {
namespace parameterized {
namespace ffi_handlers {

namespace ffi = xla::ffi;

// Refactor phase 0c (D-11): refuse, BEFORE any write, a result buffer smaller
// than what the handler is about to write. A direct call with a 2-D theta
// once declared a one-row output while the handler wrote one row per theta
// row, past the buffer's end. The wrappers now declare the batch; this check
// is the safety net for any caller that does not. A LARGER buffer is
// refused only by compute_pmf_and_moments (the exact check below); in the
// other handlers its extra rows stay unwritten, which only a raw ffi_call
// that declares too much can see (the wrappers declare exactly).
static ffi::Error ptd_ffi_check_result_size(const char* handler, const char* what,
                                            size_t declared, size_t batch,
                                            size_t per_element) {
    const size_t required = batch * per_element;
    if (declared < required) {
        return ffi::Error::InvalidArgument(
            std::string(handler) + ": the " + what + " buffer holds "
            + std::to_string(declared) + " values but this call writes "
            + std::to_string(required) + " (" + std::to_string(batch)
            + " batch element(s) x " + std::to_string(per_element)
            + "). A batched operand (for example a 2-D theta) needs a "
            "batched result; the phasic wrappers declare one, or use jax.vmap.");
    }
    return ffi::Error::Success();
}

// Review 7 M1: the same check, but refusing any size other than the exact one.
// Used by compute_pmf_and_moments_ffi, whose wrapper declares exactly what
// the handler writes, so a buffer larger than that (rows the handler would
// never write, left as uninitialised memory) is refused as well.
static ffi::Error ptd_ffi_check_result_size_exact(const char* handler, const char* what,
                                                  size_t declared, size_t batch,
                                                  size_t per_element) {
    ffi::Error e = ptd_ffi_check_result_size(handler, what, declared, batch, per_element);
    if (e.failure()) return e;
    const size_t required = batch * per_element;
    if (declared != required) {
        return ffi::Error::InvalidArgument(
            std::string(handler) + ": the " + what + " buffer holds "
            + std::to_string(declared) + " values but this call writes only "
            + std::to_string(required) + " (" + std::to_string(batch)
            + " batch element(s) x " + std::to_string(per_element)
            + "); the rest would be left unwritten.");
    }
    return ffi::Error::Success();
}

// Review 8 M1: every batched operand's leading size must be the call's batch
// (the largest) or 1, which is broadcast to every batch element. The older
// rules compared only sizes above 1, so a batch of 0 next to one above 0
// passed and the loop read an empty buffer (segfault or garbage); the
// conditioned sampler compared nothing, so 2 theta rows with 3 targets read
// past theta. Unbatched operands count as 1. An all-empty call never gets
// here: XLA does not run a handler whose results are all empty.
static ffi::Error ptd_ffi_check_batch_sizes(
        const char* handler,
        std::initializer_list<std::pair<const char*, size_t>> operands) {
    size_t batch = 0;
    for (const auto& op : operands) batch = std::max(batch, op.second);
    for (const auto& op : operands) {
        if (op.second != batch && op.second != 1) {
            std::string msg = std::string(handler) + ": batch sizes must match:";
            for (const auto& o : operands)
                msg += std::string(" ") + o.first + "=" + std::to_string(o.second);
            msg += " (each operand's leading size must be the batch, "
                + std::to_string(batch) + ", or 1 to broadcast)";
            return ffi::Error::InvalidArgument(msg);
        }
    }
    return ffi::Error::Success();
}

// ===========================================================================
// OpenMP exception safety
// ===========================================================================
//
// An exception must NEVER escape an OpenMP structured block. The OpenMP spec
// requires a throw inside a parallel region to be caught by the SAME thread,
// INSIDE that region. Letting one escape calls std::terminate and HARD-KILLS the
// process -- uncatchable, no Python traceback, no checkpoint:
//
//     libc++abi: terminating due to uncaught exception of type
//                std::invalid_argument: ...
//     Abort trap: 6
//
// It fires even on a SINGLE thread: `if(batch_size > 1)` (or `> 4`) still *opens*
// a region, with a team of one. So OMP_NUM_THREADS=1 is not a workaround, and
// neither is a small batch that keeps the `if` clause false.
//
// The loop bodies can throw from several places -- GraphBuilder::build() (theta
// length mismatch; a non-positive 'log' product; a negative/non-finite 'formula'
// weight), compute_moments_impl(), the rewards parsing, and the C layer (a DPH
// row sum > 1 + 1e-9 makes pdf()/dph_pmf() throw). So the WHOLE loop body is
// wrapped, not just build().
//
// Measured BEFORE this fix, with jax.vmap over 2 elements (SVGD vmaps over its
// particles, so batch_size > 1 is the DEFAULT path): ComputePmfFfiImpl,
// ComputeMomentsFfiImpl, ComputeSojournTimesFfiImpl and
// SamplePathConditionedFfiImpl all aborted the interpreter. The remaining
// handlers already caught per-iteration and were unaffected.
//
// The daisy-chain handlers had already hand-rolled this pattern (record under
// `omp critical`, report after the loop); BatchError generalises it.
struct BatchError {
    // Fixed inline buffer, filled without allocating: a std::string assignment
    // inside the `omp critical` could itself throw std::bad_alloc (from within a
    // catch handler, inside a structured block) and re-trigger the very
    // std::terminate this guards against. A char buffer + strncpy cannot throw.
    static constexpr size_t kMsgCap = 480;
    bool seen = false;
    char msg[kMsgCap] = {0};

    void record(const std::exception& e) noexcept {
        set(e.what());
    }

    void record_unknown() noexcept {
        set("unknown (non-std::exception) error in batched FFI handler");
    }

    // `seen`/`msg` are shared across the team; keep the FIRST error (which
    // iteration wins is not deterministic under threads, but the FAILURE is).
    void set(const char* what) noexcept {
        #pragma omp critical(ffi_batch_error)
        {
            if (!seen) {
                seen = true;
                std::strncpy(msg, what, kMsgCap - 1);
                msg[kMsgCap - 1] = '\0';
            }
        }
    }

    std::string message() const { return std::string(msg); }
};

// Thread-local cache for GraphBuilder instances
// Key: JSON string, Value: GraphBuilder instance and the model's key in the
// process-wide model-memory LRU (std::hash of the JSON). Always go through
// cached_builder(): it enforces the model-memory cap (ticket T11).
struct BuilderCacheEntry {
    std::shared_ptr<GraphBuilder> builder;
    size_t model_key;
};
thread_local std::unordered_map<std::string, BuilderCacheEntry> builder_cache;

// Parsed daisy-chain metadata + topology-derived lookup tables.
// Computed once per builder (topology-only — no theta dependence) and
// reused across every FFI call for that model. Eliminates the ~few-ms
// JSON re-parse + the per-batch collapsed_pos rebuild.
struct DaisyChainMeta {
    int n_epochs;
    int param_length;
    double t_eval;
    int granularity;
    std::vector<double> epoch_dts;
    std::vector<int> ipv_target_indices;
    std::vector<int> t_aux_keys;
    std::vector<int> t_aux_values;
    std::vector<int> t_vertex_indices;

    // Derived (topology-only).
    size_t n_vertices = 0;
    size_t n_collapsed = 0;
    std::unordered_set<int> aux_set;
    std::unordered_map<int, int> t_to_aux;
    std::vector<int> collapsed_pos;  // length n_vertices, -1 for aux entries
};

// Cache parsed daisy-chain metadata by structure-json string.
// Process-wide (not thread-local) because the metadata is read-only
// after the initial population — multiple OMP threads can share it
// safely. The initial population happens under
// daisy_chain_meta_init_mutex. Keyed by json_str (rather than
// GraphBuilder*) so the entry is shared across the per-thread
// builder_cache copies of the same model.
static std::unordered_map<std::string, std::shared_ptr<const DaisyChainMeta>>
    daisy_chain_meta_cache;
static std::mutex daisy_chain_meta_init_mutex;

// Per-thread persistent Graph, keyed by GraphBuilder*. Each OMP thread
// builds its Graph once on first use, then reuses via update_weights
// (zero alloc) on every subsequent batch element. Eliminates the
// dominant allocator-contention loss in the per-obs path.
//
// Keyed by address, which can be reused once a builder is destroyed
// (builders live in the CALLING thread's builder_cache and die with that
// thread, while OpenMP workers are long-lived). Each entry therefore
// records the builder's instance_id() and is rebuilt when it does not
// match; without this a new model could run on a previous model's graph
// (measured: "Invalid vertex index" errors and NaN results).
// Every slot object alive is counted in model_memory::cached_graph_count().
struct PerThreadGraphSlot {
    uint64_t builder_id = 0;
    std::unique_ptr<phasic::Graph> graph;
    PerThreadGraphSlot() { model_memory::count_cached_graph(+1); }
    PerThreadGraphSlot(PerThreadGraphSlot&& o) noexcept
        : builder_id(o.builder_id), graph(std::move(o.graph)) {
        model_memory::count_cached_graph(+1);
    }
    PerThreadGraphSlot& operator=(PerThreadGraphSlot&& o) noexcept {
        builder_id = o.builder_id; graph = std::move(o.graph); return *this;
    }
    PerThreadGraphSlot(const PerThreadGraphSlot&) = delete;
    PerThreadGraphSlot& operator=(const PerThreadGraphSlot&) = delete;
    ~PerThreadGraphSlot() { model_memory::count_cached_graph(-1); }
};
thread_local std::unordered_map<const GraphBuilder*, PerThreadGraphSlot>
    per_thread_graph_cache;

// ---------------------------------------------------------------------
// Model-memory cap (ticket T11). Each thread keeps its own builders and
// graphs (builders are not shared across threads), but WHICH models may
// stay cached is decided process-wide: a least-recently-used list of
// model keys holds at most model_memory_capacity() models. A thread drops
// its builder for a model that left the list on its next call; dropping
// the builder destroys it, and every thread then sweeps its per-thread
// graphs of builders that are gone (model_memory::generation()).
// ---------------------------------------------------------------------
namespace {
struct ModelLru {
    std::mutex mutex;
    std::unordered_map<size_t, uint64_t> last_used;  // model key -> clock
    uint64_t clock = 0;
};
ModelLru& model_lru() {
    static ModelLru* m = new ModelLru();  // never destroyed (see LiveRegistry)
    return *m;
}
std::atomic<uint64_t> g_lru_generation{0};    // bumped when models leave the list
std::atomic<size_t> g_model_capacity{0};      // 0 = not yet read from the env
std::mutex g_capacity_mutex;
std::string g_capacity_error;                 // non-empty: bad env value

thread_local uint64_t tl_builders_seen_lru = 0;
thread_local uint64_t tl_builders_seen_clear = 0;
thread_local uint64_t tl_slots_seen_generation = 0;
}  // namespace

size_t model_memory_capacity_now() {
    size_t cap = g_model_capacity.load(std::memory_order_relaxed);
    if (cap != 0) return cap;
    std::lock_guard<std::mutex> lock(g_capacity_mutex);
    cap = g_model_capacity.load(std::memory_order_relaxed);
    if (cap != 0) return cap;
    if (!g_capacity_error.empty()) throw std::invalid_argument(g_capacity_error);
    // Read once: setenv is not thread-safe, so the env var is only the
    // start-up value; phasic.configure() calls set_model_memory_capacity.
    const char* v = std::getenv("PHASIC_MODEL_MEMORY_CACHE_SIZE");
    size_t parsed = 4;
    if (v != nullptr && *v != '\0') {
        char* end = nullptr;
        long long n = std::strtoll(v, &end, 10);
        if (end == v || *end != '\0' || n < 1) {
            g_capacity_error = std::string("invalid PHASIC_MODEL_MEMORY_CACHE_SIZE "
                                           "(not a structure problem): must be an "
                                           "integer >= 1; got '") + v + "'";
            throw std::invalid_argument(g_capacity_error);
        }
        parsed = static_cast<size_t>(n);
    }
    g_model_capacity.store(parsed, std::memory_order_relaxed);
    return parsed;
}

// Drop this thread's per-thread FFI graphs whose builder is destroyed.
// Never a live builder's slot: a handler may hold the Graph* of one slot
// while it looks up another (DaisyChainSojournFfiImpl holds the JSP graph
// while fetching the sojourn graph), and clearing all slots there freed
// the held graph (review of T11).
static void sweep_thread_ffi_slots() {
    const uint64_t gen = model_memory::generation();
    if (gen == tl_slots_seen_generation) return;
    std::vector<const GraphBuilder*> dead;
    for (auto& kv : per_thread_graph_cache)
        if (!model_memory::builder_is_live(kv.second.builder_id))
            dead.push_back(kv.first);
    for (auto* k : dead) per_thread_graph_cache.erase(k);
    tl_slots_seen_generation = gen;
}

static void forget_daisy_meta(const std::string& json_str) {
    std::lock_guard<std::mutex> lock(daisy_chain_meta_init_mutex);
    daisy_chain_meta_cache.erase(json_str);
}

// Drop this thread's builders for models no longer in the LRU list (or
// all of them after a clear request).
static void prune_thread_builders() {
    const uint64_t lru = g_lru_generation.load(std::memory_order_relaxed);
    const uint64_t clr = model_memory::clear_generation();
    if (lru == tl_builders_seen_lru && clr == tl_builders_seen_clear) return;
    std::vector<std::string> drop;
    if (clr != tl_builders_seen_clear) {
        for (auto& kv : builder_cache) drop.push_back(kv.first);
    } else {
        ModelLru& L = model_lru();
        std::lock_guard<std::mutex> lock(L.mutex);
        for (auto& kv : builder_cache)
            if (!L.last_used.count(kv.second.model_key)) drop.push_back(kv.first);
    }
    for (auto& k : drop) {
        builder_cache.erase(k);
        forget_daisy_meta(k);
    }
    tl_builders_seen_lru = lru;
    tl_builders_seen_clear = clr;
}

// The builder for `json_str` in this thread: cached, or parsed and cached.
// Marks the model as most recently used and evicts the least recently
// used models beyond the capacity. Throws on a bad structure JSON or a
// bad PHASIC_MODEL_MEMORY_CACHE_SIZE.
static std::shared_ptr<GraphBuilder> cached_builder(const std::string& json_str) {
    const size_t cap = model_memory_capacity_now();
    const size_t key = std::hash<std::string>{}(json_str);
    {
        ModelLru& L = model_lru();
        std::lock_guard<std::mutex> lock(L.mutex);
        L.last_used[key] = ++L.clock;
        bool evicted = false;
        while (L.last_used.size() > cap) {
            auto victim = std::min_element(
                L.last_used.begin(), L.last_used.end(),
                [](const auto& a, const auto& b) { return a.second < b.second; });
            L.last_used.erase(victim);   // never `key`: it holds the newest clock
            evicted = true;
        }
        if (evicted) g_lru_generation.fetch_add(1, std::memory_order_relaxed);
    }
    prune_thread_builders();
    auto it = builder_cache.find(json_str);
    if (it != builder_cache.end()) return it->second.builder;
    auto builder = std::make_shared<GraphBuilder>(json_str);
    builder_cache.emplace(json_str, BuilderCacheEntry{builder, key});
    return builder;
}

// This thread's Graph for `builder` (built at theta = ones on first use or
// when the slot belongs to an earlier builder at the same address).
static phasic::Graph* per_thread_graph_for(GraphBuilder& builder,
                                           size_t theta_len) {
    sweep_thread_ffi_slots();
    auto& slot = per_thread_graph_cache[&builder];
    if (!slot.graph || slot.builder_id != builder.instance_id()) {
        std::vector<double> dummy_theta(theta_len, 1.0);
        slot.graph = std::make_unique<phasic::Graph>(
            builder.build(dummy_theta.data(), theta_len));
        slot.builder_id = builder.instance_id();
    }
    return slot.graph.get();
}

// Disables libomp dynamic-thread-count adjustment so OMP regions get
// the full width configured via OMP_NUM_THREADS (i.e. phasic.config
// cpu_threads). Logs the resulting omp_get_max_threads() once so we
// can verify fan-out at runtime via PHASIC_LOG_LEVEL=DEBUG.
static void ensure_omp_full_width_once() {
#ifdef PHASIC_HAVE_OPENMP
    static std::once_flag flag;
    std::call_once(flag, []() {
        omp_set_dynamic(0);
        const int max_threads = omp_get_max_threads();
        omp_set_num_threads(max_threads);
        PTD_LOG_DEBUG(
            "phasic FFI OMP: dynamic disabled, max_threads=%d "
            "(from OMP_NUM_THREADS / phasic.config cpu_threads)",
            max_threads
        );
    });
#endif
}

ffi::Error ComputePmfFfiImpl(
    std::string_view structure_json,
    int32_t granularity,
    bool discrete,
    ffi::Buffer<ffi::F64> theta,
    ffi::Buffer<ffi::F64> times,
    ffi::ResultBuffer<ffi::F64> result
) {
    try {
        // JSON is now passed as string_view attribute (static, not batched by vmap)
        std::string json_str(structure_json);

        // Look up or create GraphBuilder in thread-local cache
        std::shared_ptr<GraphBuilder> builder;
        try {
            builder = cached_builder(json_str);
        } catch (const std::exception& e) {
            return ffi::Error::InvalidArgument(
                std::string("Failed to parse JSON structure: ") + e.what()
            );
        }

        // Discreteness: per-call flag OR the graph's own is_discrete (serialize).
        bool is_disc = discrete || builder->is_discrete();

        // Extract buffer dimensions
        // NOTE: With vmap, buffers may have batch dimension added
        // theta: 1D (n_params,) OR 2D (batch, n_params)
        // times: 1D (n_times,) OR 2D (1, n_times) when not mapped OR (batch, n_times) when mapped
        auto theta_dims = theta.dimensions();
        auto times_dims = times.dimensions();

        size_t theta_len, n_times;
        size_t theta_batch_size = 1;
        size_t times_batch_size = 1;

        if (theta_dims.size() == 1) {
            // No batch dimension
            theta_len = theta_dims[0];
        } else if (theta_dims.size() == 2) {
            // Batched (from vmap): shape is (batch, n_params)
            theta_batch_size = theta_dims[0];
            theta_len = theta_dims[1];
        } else {
            return ffi::Error::InvalidArgument("theta must be 1D or 2D array");
        }

        if (times_dims.size() == 1) {
            // No batch dimension
            n_times = times_dims[0];
        } else if (times_dims.size() == 2) {
            // Batched OR singleton batch: shape is (batch, n_times)
            times_batch_size = times_dims[0];
            n_times = times_dims[1];
        } else {
            return ffi::Error::InvalidArgument("times must be 1D or 2D array");
        }

        // Get raw data pointers
        const double* theta_data = theta.typed_data();
        const double* times_data = times.typed_data();
        double* result_data = result->typed_data();

        {   // review 8 M1: operand batches are 1 or the batch
            ffi::Error e = ptd_ffi_check_batch_sizes(
                "compute_pmf", {{"theta", theta_batch_size}, {"times", times_batch_size}});
            if (e.failure()) return e;
        }
        {   // phase 0c, D-11: never write past the declared result
            const size_t nb = (theta_batch_size > 1 || times_batch_size > 1)
                ? std::max(theta_batch_size, times_batch_size) : 1;
            ffi::Error e = ptd_ffi_check_result_size(
                "compute_pmf", "result", result->element_count(), nb, n_times);
            if (e.failure()) return e;
        }

        // Check if batched (from vmap)
        if (theta_batch_size > 1 || times_batch_size > 1) {
            // BATCHED: Process multiple theta/times combinations
            size_t batch_size = std::max(theta_batch_size, times_batch_size);

            // Under vmap_method="expand_dims" an unmapped operand arrives with a
            // size-1 leading axis and must be BROADCAST across the batch — it is
            // NOT expanded to the full batch size. Either operand may be the
            // broadcast one, so guard both; indexing the size-1 operand as
            // data + b*len for b>0 would read past its single row.
            bool times_is_broadcast = (times_batch_size == 1 && batch_size > 1);
            bool theta_is_broadcast = (theta_batch_size == 1 && batch_size > 1);
            if (theta_batch_size > 1 && times_batch_size > 1
                    && theta_batch_size != times_batch_size) {
                return ffi::Error::InvalidArgument(
                    "Batch sizes must match: theta=" + std::to_string(theta_batch_size)
                    + " times=" + std::to_string(times_batch_size));
            }

            // Process each batch element in parallel using OpenMP.
            // The body is wrapped: an exception escaping this structured block
            // would call std::terminate. See BatchError.
            BatchError berr;
            #pragma omp parallel for if(batch_size > 1)
            for (size_t b = 0; b < batch_size; b++) {
                // Get result pointer for this batch
                double* result_b = result_data + (b * n_times);
                try {
                    // Build graph for this batch element
                    const double* theta_b = theta_is_broadcast ? theta_data
                                                                : (theta_data + (b * theta_len));
                    Graph g = builder->build(theta_b, theta_len);

                    // Get times for this batch (either indexed or broadcast)
                    const double* times_b = times_is_broadcast ? times_data : (times_data + (b * n_times));

                    // Compute PMF/PDF (is_disc = per-call discrete OR the graph's
                    // own is_discrete, propagated via serialize)
                    if (is_disc) {
                        for (size_t i = 0; i < n_times; i++) {
                            int jump_count = static_cast<int>(times_b[i]);
                            result_b[i] = g.dph_pmf(jump_count);
                        }
                    } else {
                        for (size_t i = 0; i < n_times; i++) {
                            result_b[i] = g.pdf(times_b[i], granularity);
                        }
                    }
                } catch (const std::exception& e) {
                    berr.record(e);
                    for (size_t i = 0; i < n_times; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                } catch (...) {
                    berr.record_unknown();
                    for (size_t i = 0; i < n_times; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
            if (berr.seen) {
                return ffi::Error::InvalidArgument(berr.message());
            }
        } else {
            // NOT BATCHED: theta shape (n_params,), times shape (n_times,)
            Graph g = builder->build(theta_data, theta_len);

            if (is_disc) {
                for (size_t i = 0; i < n_times; i++) {
                    int jump_count = static_cast<int>(times_data[i]);
                    result_data[i] = g.dph_pmf(jump_count);
                }
            } else {
                for (size_t i = 0; i < n_times; i++) {
                    result_data[i] = g.pdf(times_data[i], granularity);
                }
            }
        }

        return ffi::Error::Success();

    } catch (const std::exception& e) {
        // Capture C++ exceptions and return as FFI error
        PTD_LOG_ERROR("ComputePmfFfiImpl exception: %s", e.what());
        return ffi::Error::Internal(e.what());
    }
}

// ComputeMomentsFfiImpl: vmap-aware wrapper for moments computation
ffi::Error ComputeMomentsFfiImpl(
    std::string_view structure_json,
    ffi::Buffer<ffi::F64> theta,
    int32_t nr_moments,
    ffi::ResultBuffer<ffi::F64> result
) {
    try {
        // JSON is passed as string_view attribute (static, not batched by vmap)
        std::string json_str(structure_json);

        // Look up or create GraphBuilder in thread-local cache
        std::shared_ptr<GraphBuilder> builder;
        try {
            builder = cached_builder(json_str);
        } catch (const std::exception& e) {
            return ffi::Error::InvalidArgument(
                std::string("Failed to parse JSON structure: ") + e.what()
            );
        }

        // Extract buffer dimensions
        // NOTE: With vmap, theta may have batch dimension added
        // theta: 1D (n_params,) OR 2D (batch, n_params)
        auto theta_dims = theta.dimensions();

        size_t theta_len;
        size_t theta_batch_size = 1;

        if (theta_dims.size() == 1) {
            // No batch dimension
            theta_len = theta_dims[0];
        } else if (theta_dims.size() == 2) {
            // Batched (from vmap): shape is (batch, n_params)
            theta_batch_size = theta_dims[0];
            theta_len = theta_dims[1];
        } else {
            return ffi::Error::InvalidArgument("theta must be 1D or 2D array");
        }

        // Get raw data pointers
        const double* theta_data = theta.typed_data();
        double* result_data = result->typed_data();

        // Empty rewards vector (standard moments)
        std::vector<double> rewards_vec;

        {   // phase 0c, D-11: never write past the declared result
            ffi::Error e = ptd_ffi_check_result_size(
                "compute_moments", "result", result->element_count(),
                theta_batch_size > 1 ? theta_batch_size : 1,
                static_cast<size_t>(nr_moments));
            if (e.failure()) return e;
        }

        // Check if batched (from vmap)
        if (theta_batch_size > 1) {
            // BATCHED: Process multiple theta values
            // Process each batch element in parallel using OpenMP
            // Body wrapped: an exception escaping an OpenMP structured block
            // calls std::terminate. See BatchError.
            BatchError berr;
            #pragma omp parallel for if(theta_batch_size > 1)
            for (size_t b = 0; b < theta_batch_size; b++) {
                // Get result pointer for this batch
                double* result_b = result_data + (b * nr_moments);
                try {
                // Build graph for this batch element
                const double* theta_b = theta_data + (b * theta_len);
                Graph g = builder->build(theta_b, theta_len);

                // Compute moments (discrete correction for a DPH)
                std::vector<double> moments_vec = builder->compute_moments_impl(g, nr_moments, rewards_vec);
                if (builder->is_discrete()) GraphBuilder::continuous_to_discrete_moments(moments_vec);

                // Copy to output buffer
                for (int i = 0; i < nr_moments; i++) {
                    result_b[i] = moments_vec[i];
                }
                } catch (const std::exception& e) {
                    berr.record(e);
                    for (int i = 0; i < nr_moments; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                } catch (...) {
                    berr.record_unknown();
                    for (int i = 0; i < nr_moments; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
            if (berr.seen) {
                return ffi::Error::InvalidArgument(berr.message());
            }
        } else {
            // NOT BATCHED: theta shape (n_params,)
            Graph g = builder->build(theta_data, theta_len);

            // Compute moments (discrete correction for a DPH)
            std::vector<double> moments_vec = builder->compute_moments_impl(g, nr_moments, rewards_vec);
            if (builder->is_discrete()) GraphBuilder::continuous_to_discrete_moments(moments_vec);

            // Copy to output buffer
            for (int i = 0; i < nr_moments; i++) {
                result_data[i] = moments_vec[i];
            }
        }

        return ffi::Error::Success();

    } catch (const std::exception& e) {
        // Capture C++ exceptions and return as FFI error
        PTD_LOG_ERROR("ComputeMomentsFfiImpl exception: %s", e.what());
        return ffi::Error::Internal(e.what());
    }
}

ffi::Error ComputePmfAndMomentsFfiImpl(
    std::string_view structure_json,
    int32_t nr_moments,
    int32_t granularity,
    bool discrete,
    ffi::Buffer<ffi::F64> theta,
    ffi::Buffer<ffi::F64> times,
    ffi::Buffer<ffi::F64> rewards,
    ffi::ResultBuffer<ffi::F64> pmf_result,
    ffi::ResultBuffer<ffi::F64> moments_result
) {
    // Convert string_view to string (direct conversion, no buffer extraction needed)
    std::string json_str(structure_json);

    // Look up or create GraphBuilder in thread-local cache
    std::shared_ptr<GraphBuilder> builder;
    try {
        builder = cached_builder(json_str);
    } catch (const std::exception& e) {
        return ffi::Error::InvalidArgument(
            std::string("Failed to parse JSON structure: ") + e.what()
        );
    }

    // Discreteness: per-call flag OR the graph's own is_discrete (propagated
    // via serialize). A DPH must read dph_pmf and apply the discrete moment
    // correction.
    bool is_disc = discrete || builder->is_discrete();

    // Extract buffer dimensions
    // With vmap, buffers may have batch dimension added
    // theta: 1D (n_params,) OR 2D (batch, n_params)
    // times: 1D (n_times,) OR 2D (1, n_times) when not mapped OR (batch, n_times) when mapped
    auto theta_dims = theta.dimensions();
    auto times_dims = times.dimensions();

    size_t theta_len, n_times;
    size_t theta_batch_size = 1;
    size_t times_batch_size = 1;

    if (theta_dims.size() == 1) {
        // No batch dimension
        theta_len = theta_dims[0];
    } else if (theta_dims.size() == 2) {
        // Batched (from vmap): shape is (batch, n_params)
        theta_batch_size = theta_dims[0];
        theta_len = theta_dims[1];
    } else {
        return ffi::Error::InvalidArgument("theta must be 1D or 2D array");
    }

    if (times_dims.size() == 1) {
        // No batch dimension
        n_times = times_dims[0];
    } else if (times_dims.size() == 2) {
        // Batched OR singleton batch: shape is (batch, n_times)
        times_batch_size = times_dims[0];
        n_times = times_dims[1];
    } else {
        return ffi::Error::InvalidArgument("times must be 1D or 2D array");
    }

    // Extract rewards dimensions (always n_vertices, or 0 for standard moments)
    auto rewards_dims = rewards.dimensions();
    size_t n_rewards = 0;
    size_t rewards_batch_size = 1;

    if (rewards_dims.size() == 1) {
        // No batch dimension: shape is (n_rewards,)
        n_rewards = rewards_dims[0];
    } else if (rewards_dims.size() == 2) {
        // Batched: shape is (batch, n_rewards)
        rewards_batch_size = rewards_dims[0];
        n_rewards = rewards_dims[1];
    } else if (rewards_dims.size() != 0) {
        return ffi::Error::InvalidArgument("rewards must be 0D, 1D, or 2D array");
    }

    // Get raw data pointers
    const double* theta_data = theta.typed_data();
    const double* times_data = times.typed_data();
    const double* rewards_data = rewards.typed_data();
    double* pmf_data = pmf_result->typed_data();
    double* moments_data = moments_result->typed_data();

    // Review 7 M1: the batch comes from theta, times OR rewards. jax.vmap over
    // rewards alone delivers theta (1,P), times (1,n), rewards (B,V); with
    // the batch read from theta and times only, the handler wrote row 0 of a
    // (B, ...) result and left the other rows unwritten, with no error. Every
    // operand with a batch above 1 must agree; one of size 1 is broadcast.
    const size_t batch_size = std::max(theta_batch_size,
                                       std::max(times_batch_size, rewards_batch_size));
    {   // review 8 M1: a batch of 0 next to one above 0 is refused too
        ffi::Error e = ptd_ffi_check_batch_sizes(
            "compute_pmf_and_moments",
            {{"theta", theta_batch_size}, {"times", times_batch_size},
             {"rewards", rewards_batch_size}});
        if (e.failure()) return e;
    }

    {   // phase 0c, D-11 (exact since review 7 M1): the declared results must
        // hold exactly what this call writes, before anything is written.
        ffi::Error e = ptd_ffi_check_result_size_exact(
            "compute_pmf_and_moments", "pmf", pmf_result->element_count(), batch_size, n_times);
        if (e.failure()) return e;
        e = ptd_ffi_check_result_size_exact(
            "compute_pmf_and_moments", "moments", moments_result->element_count(), batch_size,
            static_cast<size_t>(nr_moments));
        if (e.failure()) return e;
    }

    // Check if batched (from vmap, or a direct batched call)
    if (batch_size > 1) {
        // BATCHED: Process multiple theta/times/rewards combinations

        // Guard both operands for vmap "expand_dims" broadcast (see
        // ComputePmfFfiImpl); indexing a size-1 operand as data + b*len
        // for b>0 would over-read it.
        bool times_is_broadcast = (times_batch_size == 1 && batch_size > 1);
        bool theta_is_broadcast = (theta_batch_size == 1 && batch_size > 1);

        // Process each batch element in parallel using OpenMP.
        //
        // This loop already had a per-element try/catch (which is why it did
        // not abort), but the catch SWALLOWED the error: it NaN-filled the
        // moments buffer, left the PMF buffer untouched (a plausible-looking
        // 0.0 row), and the handler returned Success(). A throwing particle
        // therefore silently poisoned the batch. Now record via BatchError and
        // re-raise after the loop -- fail loudly, never silently. See BatchError.
        BatchError berr;
        #pragma omp parallel for if(batch_size > 1)
        for (size_t b = 0; b < batch_size; b++) {
            double* pmf_b = pmf_data + (b * n_times);
            double* moments_b = moments_data + (b * nr_moments);
            try {
                // Build graph for this batch element
                const double* theta_b = theta_is_broadcast ? theta_data
                                                            : (theta_data + (b * theta_len));
                Graph g = builder->build(theta_b, theta_len);

                // Get times for this batch (either indexed or broadcast)
                const double* times_b = times_is_broadcast ? times_data : (times_data + (b * n_times));

                // Extract this element's reward vector (if any) BEFORE computing
                // the PMF. Rewards reweight the graph, so BOTH the PMF and the
                // moments must be read from the reward-transformed graph --
                // mirroring the pybind compute_pmf_and_moments path
                // (graph_builder.cpp). Previously the FFI computed the PMF on
                // the untransformed g and fed real rewards to the continuous
                // moment path, so with rewards the PMF was linearised and (for a
                // DPH) the moments were ~2-5% off (F-007 / Q7.1).
                std::vector<double> rewards_vec;
                if (n_rewards > 0) {
                    const double* rewards_b = (rewards_batch_size > 1)
                        ? (rewards_data + (b * n_rewards))
                        : rewards_data;
                    rewards_vec.assign(rewards_b, rewards_b + n_rewards);
                }

                // A native discrete graph is validated before the moments: the pmf
                // loop (which validates through dph_pmf) is skipped for empty times
                // (bug4-discrete-rowsum-plan.md §2.3, test 9c).
                if (is_disc && !g.c_graph()->was_dph
                    && ptd_dph_validate_row_sums(g.c_graph()) != 0) {
                    PTD_THROW_AND_CLEAR();
                }

                std::vector<double> moments_vec;
                if (!rewards_vec.empty()) {
                    // Reward-transform once; PMF and moments both read from it.
                    // Moments then take EMPTY rewards -- g_transformed already
                    // carries them. A DPH uses the integer transform.
                    Graph g_transformed = is_disc
                        ? g.reward_transform_discrete(GraphBuilder::rewards_to_int_or_throw(rewards_vec))
                        : g.reward_transform(rewards_vec);
                    if (is_disc) {
                        for (size_t i = 0; i < n_times; i++) {
                            int jump_count = static_cast<int>(times_b[i]);
                            pmf_b[i] = g_transformed.dph_pmf(jump_count);
                        }
                    } else {
                        for (size_t i = 0; i < n_times; i++) {
                            pmf_b[i] = g_transformed.pdf(times_b[i], granularity);
                        }
                    }
                    moments_vec = builder->compute_moments_impl(g_transformed, nr_moments, std::vector<double>());
                } else {
                    if (is_disc) {
                        for (size_t i = 0; i < n_times; i++) {
                            int jump_count = static_cast<int>(times_b[i]);
                            pmf_b[i] = g.dph_pmf(jump_count);
                        }
                    } else {
                        for (size_t i = 0; i < n_times; i++) {
                            pmf_b[i] = g.pdf(times_b[i], granularity);
                        }
                    }
                    moments_vec = builder->compute_moments_impl(g, nr_moments, std::vector<double>());
                }
                if (is_disc) GraphBuilder::continuous_to_discrete_moments(moments_vec);

                // Copy moments to output buffer
                for (int i = 0; i < nr_moments; i++) {
                    moments_b[i] = moments_vec[i];
                }
            } catch (const std::exception& e) {
                berr.record(e);
                for (size_t i = 0; i < n_times; i++) pmf_b[i] =
                    std::numeric_limits<double>::quiet_NaN();
                for (int i = 0; i < nr_moments; i++) moments_b[i] =
                    std::numeric_limits<double>::quiet_NaN();
            } catch (...) {
                berr.record_unknown();
                for (size_t i = 0; i < n_times; i++) pmf_b[i] =
                    std::numeric_limits<double>::quiet_NaN();
                for (int i = 0; i < nr_moments; i++) moments_b[i] =
                    std::numeric_limits<double>::quiet_NaN();
            }
        }
        if (berr.seen) {
            return ffi::Error::InvalidArgument(berr.message());
        }
    } else {
        // NOT BATCHED: theta shape (n_params,), times shape (n_times,)
        try {
            Graph g = builder->build(theta_data, theta_len);

            // Extract the reward vector (if any) BEFORE computing the PMF: both
            // the PMF and the moments must read from the reward-transformed
            // graph, mirroring pybind compute_pmf_and_moments (F-007 / Q7.1).
            std::vector<double> rewards_vec;
            if (n_rewards > 0) {
                rewards_vec.assign(rewards_data, rewards_data + n_rewards);
            }

            // A native discrete graph is validated before the moments: the pmf
            // loop (which validates through dph_pmf) is skipped for empty times
            // (bug4-discrete-rowsum-plan.md §2.3, test 9c).
            if (is_disc && !g.c_graph()->was_dph
                && ptd_dph_validate_row_sums(g.c_graph()) != 0) {
                PTD_THROW_AND_CLEAR();
            }

            std::vector<double> moments_vec;
            if (!rewards_vec.empty()) {
                Graph g_transformed = is_disc
                    ? g.reward_transform_discrete(GraphBuilder::rewards_to_int_or_throw(rewards_vec))
                    : g.reward_transform(rewards_vec);
                if (is_disc) {
                    for (size_t i = 0; i < n_times; i++) {
                        int jump_count = static_cast<int>(times_data[i]);
                        pmf_data[i] = g_transformed.dph_pmf(jump_count);
                    }
                } else {
                    for (size_t i = 0; i < n_times; i++) {
                        pmf_data[i] = g_transformed.pdf(times_data[i], granularity);
                    }
                }
                moments_vec = builder->compute_moments_impl(g_transformed, nr_moments, std::vector<double>());
            } else {
                if (is_disc) {
                    for (size_t i = 0; i < n_times; i++) {
                        int jump_count = static_cast<int>(times_data[i]);
                        pmf_data[i] = g.dph_pmf(jump_count);
                    }
                } else {
                    for (size_t i = 0; i < n_times; i++) {
                        pmf_data[i] = g.pdf(times_data[i], granularity);
                    }
                }
                moments_vec = builder->compute_moments_impl(g, nr_moments, std::vector<double>());
            }
            if (is_disc) GraphBuilder::continuous_to_discrete_moments(moments_vec);

            // Copy moments to output buffer
            for (int i = 0; i < nr_moments; i++) {
                moments_data[i] = moments_vec[i];
            }

            return ffi::Error::Success();

        } catch (const std::exception& e) {
            return ffi::Error::Internal(e.what());
        }
    }

    return ffi::Error::Success();
}

ffi::Error ComputePmfMultivariateFfiImpl(
    std::string_view structure_json,
    int32_t granularity,
    bool discrete,
    bool compute_joint,
    ffi::Buffer<ffi::F64> theta,
    ffi::Buffer<ffi::F64> times,
    ffi::Buffer<ffi::F64> rewards,
    ffi::ResultBuffer<ffi::F64> result
) {
    try {
        // Validate compute_joint mode
        if (compute_joint) {
            return ffi::Error::InvalidArgument(
                "Joint PDF computation not yet implemented. "
                "Use compute_joint=false for independent feature PDFs (sparse mode)."
            );
        }

        // JSON is passed as string_view attribute (static, not batched by vmap)
        std::string json_str(structure_json);

        // Look up or create GraphBuilder in thread-local cache
        std::shared_ptr<GraphBuilder> builder;
        try {
            builder = cached_builder(json_str);
        } catch (const std::exception& e) {
            return ffi::Error::InvalidArgument(
                std::string("Failed to parse JSON structure: ") + e.what()
            );
        }

        // Discreteness: per-call flag OR the graph's own is_discrete (serialize).
        // A DPH uses the discrete reward transform (integer rewards) and dph_pmf.
        bool is_disc = discrete || builder->is_discrete();

        // Extract buffer dimensions
        // With vmap, buffers may have batch dimension added
        // theta: 1D (n_params,) OR 2D (batch, n_params)
        // times: 2D (n_times, n_features) OR 3D (batch, n_times, n_features)
        // rewards: 2D (n_vertices, n_features) OR 3D (batch, n_vertices, n_features)
        auto theta_dims = theta.dimensions();
        auto times_dims = times.dimensions();
        auto rewards_dims = rewards.dimensions();

        size_t theta_len;
        size_t theta_batch_size = 1;
        size_t n_times, n_features;
        size_t times_batch_size = 1;
        size_t n_vertices, n_features_rewards;
        size_t rewards_batch_size = 1;

        // Parse theta dimensions
        if (theta_dims.size() == 1) {
            theta_len = theta_dims[0];
        } else if (theta_dims.size() == 2) {
            theta_batch_size = theta_dims[0];
            theta_len = theta_dims[1];
        } else {
            return ffi::Error::InvalidArgument("theta must be 1D or 2D array");
        }

        // Parse times dimensions
        if (times_dims.size() == 2) {
            n_times = times_dims[0];
            n_features = times_dims[1];
        } else if (times_dims.size() == 3) {
            times_batch_size = times_dims[0];
            n_times = times_dims[1];
            n_features = times_dims[2];
        } else {
            return ffi::Error::InvalidArgument("times must be 2D or 3D array");
        }

        // Parse rewards dimensions
        if (rewards_dims.size() == 2) {
            n_vertices = rewards_dims[0];
            n_features_rewards = rewards_dims[1];
        } else if (rewards_dims.size() == 3) {
            rewards_batch_size = rewards_dims[0];
            n_vertices = rewards_dims[1];
            n_features_rewards = rewards_dims[2];
        } else {
            return ffi::Error::InvalidArgument("rewards must be 2D or 3D array");
        }

        // Validate dimensions
        if (n_features != n_features_rewards) {
            return ffi::Error::InvalidArgument(
                "times and rewards must have same number of features (dimension 1/2)"
            );
        }

        if (n_vertices != static_cast<size_t>(builder->vertices_length())) {
            return ffi::Error::InvalidArgument(
                "rewards must have n_vertices rows"
            );
        }

        // Get raw data pointers
        const double* theta_data = theta.typed_data();
        const double* times_data = times.typed_data();
        const double* rewards_data = rewards.typed_data();
        double* result_data = result->typed_data();

        {   // review 8 M1: operand batches are 1 or the batch
            ffi::Error e = ptd_ffi_check_batch_sizes(
                "compute_pmf_multivariate",
                {{"theta", theta_batch_size}, {"times", times_batch_size},
                 {"rewards", rewards_batch_size}});
            if (e.failure()) return e;
        }
        {   // phase 0c, D-11: never write past the declared result
            const size_t nb = (theta_batch_size > 1 || times_batch_size > 1 || rewards_batch_size > 1)
                ? std::max({theta_batch_size, times_batch_size, rewards_batch_size}) : 1;
            ffi::Error e = ptd_ffi_check_result_size(
                "compute_pmf_multivariate", "result", result->element_count(), nb,
                n_times * n_features);
            if (e.failure()) return e;
        }

        // Check if batched (from vmap)
        if (theta_batch_size > 1 || times_batch_size > 1 || rewards_batch_size > 1) {
            // BATCHED: Process multiple parameter combinations
            size_t batch_size = std::max({theta_batch_size, times_batch_size, rewards_batch_size});

            bool times_is_broadcast = (times_batch_size == 1 && batch_size > 1);
            bool rewards_is_broadcast = (rewards_batch_size == 1 && batch_size > 1);
            bool theta_is_broadcast = (theta_batch_size == 1 && batch_size > 1);
            // Any operand with a leading axis > 1 must match the batch size;
            // otherwise indexing it as data + b*len over-reads (see
            // ComputePmfFfiImpl).
            if ((theta_batch_size > 1 && theta_batch_size != batch_size)
                    || (times_batch_size > 1 && times_batch_size != batch_size)
                    || (rewards_batch_size > 1 && rewards_batch_size != batch_size)) {
                return ffi::Error::InvalidArgument(
                    "Batch sizes must match: theta=" + std::to_string(theta_batch_size)
                    + " times=" + std::to_string(times_batch_size)
                    + " rewards=" + std::to_string(rewards_batch_size));
            }

            // Process each batch element in parallel using OpenMP
            // Same silent-swallow bug as ComputePmfAndMomentsFfiImpl: the
            // pre-existing catch NaN-filled and the handler returned Success(),
            // so a throwing particle silently poisoned the batch. Record via
            // BatchError and re-raise after the loop. See BatchError.
            BatchError berr;
            #pragma omp parallel for if(batch_size > 1)
            for (size_t b = 0; b < batch_size; b++) {
                double* result_b = result_data + (b * n_times * n_features);
                try {
                    // Build graph for this batch element
                    const double* theta_b = theta_is_broadcast ? theta_data
                                                               : (theta_data + (b * theta_len));
                    Graph g = builder->build(theta_b, theta_len);

                    // A native discrete graph is validated before the feature
                    // loop, as in the 1-D handlers (refactor phase 0c, D-6 (a)).
                    if (is_disc && !g.c_graph()->was_dph
                        && ptd_dph_validate_row_sums(g.c_graph()) != 0) {
                        PTD_THROW_AND_CLEAR();
                    }

                    // Get times/rewards for this batch (either indexed or broadcast)
                    const double* times_b = times_is_broadcast
                        ? times_data
                        : (times_data + (b * n_times * n_features));
                    const double* rewards_b = rewards_is_broadcast
                        ? rewards_data
                        : (rewards_data + (b * n_vertices * n_features));

                    // Process each feature dimension independently (sparse mode)
                    for (size_t j = 0; j < n_features; j++) {
                        // Extract reward vector for feature j
                        std::vector<double> rewards_vec(n_vertices);
                        for (size_t v = 0; v < n_vertices; v++) {
                            rewards_vec[v] = rewards_b[v * n_features + j];
                        }

                        // Transform graph with these rewards (discrete for a DPH)
                        Graph g_transformed = is_disc
                            ? g.reward_transform_discrete(GraphBuilder::rewards_to_int_or_throw(rewards_vec))
                            : g.reward_transform(rewards_vec);

                        // Compute PDF for all time points in this feature
                        for (size_t i = 0; i < n_times; i++) {
                            double time_ij = times_b[i * n_features + j];

                            // Sparse mode: zero observation → zero PDF
                            if (time_ij == 0.0) {
                                result_b[i * n_features + j] = 0.0;
                                continue;
                            }

                            // Compute PDF/PMF
                            if (is_disc) {
                                int jump_count = static_cast<int>(time_ij);
                                result_b[i * n_features + j] = g_transformed.dph_pmf(jump_count);
                            } else {
                                result_b[i * n_features + j] = g_transformed.pdf(time_ij, granularity);
                            }
                        }
                    }
                } catch (const std::exception& e) {
                    berr.record(e);
                    for (size_t i = 0; i < n_times * n_features; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                } catch (...) {
                    berr.record_unknown();
                    for (size_t i = 0; i < n_times * n_features; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
            if (berr.seen) {
                return ffi::Error::InvalidArgument(berr.message());
            }
        } else {
            // NOT BATCHED: theta shape (n_params,), times shape (n_times, n_features)
            Graph g = builder->build(theta_data, theta_len);

            // A native discrete graph is validated before the feature loop,
            // as in the 1-D handlers (refactor phase 0c, D-6 (a)).
            if (is_disc && !g.c_graph()->was_dph
                && ptd_dph_validate_row_sums(g.c_graph()) != 0) {
                PTD_THROW_AND_CLEAR();
            }

            // Process each feature dimension independently (sparse mode)
            for (size_t j = 0; j < n_features; j++) {
                // Extract reward vector for feature j (column j of rewards)
                std::vector<double> rewards_vec(n_vertices);
                for (size_t v = 0; v < n_vertices; v++) {
                    rewards_vec[v] = rewards_data[v * n_features + j];
                }

                // Transform graph with these rewards (discrete for a DPH)
                Graph g_transformed = is_disc
                    ? g.reward_transform_discrete(GraphBuilder::rewards_to_int_or_throw(rewards_vec))
                    : g.reward_transform(rewards_vec);

                // Compute PDF for all time points in this feature
                for (size_t i = 0; i < n_times; i++) {
                    double time_ij = times_data[i * n_features + j];

                    // Sparse mode: zero observation → zero PDF
                    if (time_ij == 0.0) {
                        result_data[i * n_features + j] = 0.0;
                        continue;
                    }

                    // Compute PDF/PMF
                    if (is_disc) {
                        int jump_count = static_cast<int>(time_ij);
                        result_data[i * n_features + j] = g_transformed.dph_pmf(jump_count);
                    } else {
                        result_data[i * n_features + j] = g_transformed.pdf(time_ij, granularity);
                    }
                }
            }
        }

        return ffi::Error::Success();

    } catch (const std::exception& e) {
        PTD_LOG_ERROR("ComputePmfMultivariateFfiImpl exception: %s", e.what());
        return ffi::Error::Internal(e.what());
    }
}

// ===========================================================================
// ComputeSojournTimesFfiImpl: vmap-aware wrapper for expected_sojourn_time_subset
// ===========================================================================

/**
 * FFI handler for computing expected sojourn times for subset of vertices.
 *
 * Supports vmap batching with OpenMP parallelization and thread-local caching.
 *
 * Inputs:
 *   - structure_json: Graph structure (string_view attribute, STATIC)
 *   - theta: Parameters, shape (n_params,) OR (batch, n_params) with vmap
 *   - indices: Vertex indices (int32), shape (k,) OR (batch, k) OR (1, k) with vmap
 *
 * Output:
 *   - sojourn_times: Expected sojourn times, shape (k,) OR (batch, k)
 */
ffi::Error ComputeSojournTimesFfiImpl(
    std::string_view structure_json,
    ffi::Buffer<ffi::F64> theta,
    ffi::Buffer<ffi::S32> indices,
    ffi::ResultBuffer<ffi::F64> result
) {
    try {
        std::string json_str(structure_json);

        // Thread-local cache lookup
        std::shared_ptr<GraphBuilder> builder;
        try {
            builder = cached_builder(json_str);
        } catch (const std::exception& e) {
            return ffi::Error::InvalidArgument(
                std::string("Failed to parse JSON: ") + e.what()
            );
        }

        // Parse dimensions (handle vmap batching)
        auto theta_dims = theta.dimensions();
        auto indices_dims = indices.dimensions();

        size_t theta_len, n_indices;
        size_t theta_batch_size = 1;
        size_t indices_batch_size = 1;

        if (theta_dims.size() == 1) {
            theta_len = theta_dims[0];
        } else if (theta_dims.size() == 2) {
            theta_batch_size = theta_dims[0];
            theta_len = theta_dims[1];
        } else {
            return ffi::Error::InvalidArgument("theta must be 1D or 2D");
        }

        if (indices_dims.size() == 1) {
            n_indices = indices_dims[0];
        } else if (indices_dims.size() == 2) {
            indices_batch_size = indices_dims[0];
            n_indices = indices_dims[1];
        } else {
            return ffi::Error::InvalidArgument("indices must be 1D or 2D");
        }

        const double* theta_data = theta.typed_data();
        const int32_t* indices_data = indices.typed_data();
        double* result_data = result->typed_data();

        // Batched computation
        if (theta_batch_size > 1 || indices_batch_size > 1) {
            size_t batch_size = std::max(theta_batch_size, indices_batch_size);
            bool indices_is_broadcast = (indices_batch_size == 1 && theta_batch_size > 1);

            if (!indices_is_broadcast && theta_batch_size != indices_batch_size) {
                return ffi::Error::InvalidArgument(
                    "Batch sizes must match: theta=" + std::to_string(theta_batch_size) +
                    ", indices=" + std::to_string(indices_batch_size)
                );
            }

            // Convert broadcast indices once
            std::vector<size_t> indices_vec(n_indices);
            if (indices_is_broadcast) {
                for (size_t i = 0; i < n_indices; i++) {
                    if (indices_data[i] < 0) {
                        return ffi::Error::InvalidArgument("Negative index not allowed");
                    }
                    indices_vec[i] = static_cast<size_t>(indices_data[i]);
                }
            }

            // OpenMP parallel processing. Cap the thread count at the
            // batch size — there's no point spawning more workers than
            // elements to process. Also cap at 4 threads for memory-
            // bound work: each batch element holds a per-thread Graph
            // + symbolic compute graph (~30 MB for a 5k-vertex graph)
            // and runs a tight memory-bound consumer loop. Empirically
            // on Apple Silicon, fanning out beyond ~4 threads triggers
            // L2/L3 contention and saturates the LPDDR bus, so
            // additional threads add no parallelism but pay
            // synchronization barrier cost. The 4-thread cap matches
            // the perf-core sweet spot measured on M1 Pro.
            int sojourn_num_threads = 1;
#ifdef PHASIC_HAVE_OPENMP
            sojourn_num_threads = omp_get_max_threads();
            if (sojourn_num_threads > 4) sojourn_num_threads = 4;
            if (static_cast<int>(batch_size) < sojourn_num_threads)
                sojourn_num_threads = static_cast<int>(batch_size);
            if (sojourn_num_threads < 1) sojourn_num_threads = 1;
#endif
            // Body wrapped: an exception escaping an OpenMP structured block
            // calls std::terminate. See BatchError.
            BatchError berr;
            #pragma omp parallel for if(batch_size > 1) num_threads(sojourn_num_threads)
            for (size_t b = 0; b < batch_size; b++) {
                try {
                const double* theta_b = theta_data + (b * theta_len);

                // Per-thread Graph reuse: build once on first use, then
                // mutate edge weights via update_weights on every later
                // batch element. The symbolic reward-compute graph
                // (parameterized_reward_compute_graph) is topology- and
                // coefficient-keyed, not theta-keyed, so it survives
                // update_weights, and the O(commands) replay path in
                // ptd_expected_sojourn_time_subset runs without an
                // O(n^3) symbolic rebuild on every batch element.
                // Mirrors the daisy-chain handler's reuse pattern.
                phasic::Graph* g_ptr = nullptr;
                {
                    g_ptr = per_thread_graph_for(*builder, theta_len);
                }
                phasic::Graph& g = *g_ptr;
                ptd_graph_update_weights(
                    g.c_graph(),
                    const_cast<double*>(theta_b),
                    theta_len,
                    /*use_log=*/false
                );

                std::vector<size_t> indices_b(n_indices);
                if (indices_is_broadcast) {
                    indices_b = indices_vec;
                } else {
                    const int32_t* indices_batch = indices_data + (b * n_indices);
                    for (size_t i = 0; i < n_indices; i++) {
                        if (indices_batch[i] < 0) {
                            double* result_b = result_data + (b * n_indices);
                            for (size_t j = 0; j < n_indices; j++) {
                                result_b[j] = std::numeric_limits<double>::quiet_NaN();
                            }
                            continue;
                        }
                        indices_b[i] = static_cast<size_t>(indices_batch[i]);
                    }
                }

                double* result_b = result_data + (b * n_indices);

                double* sojourn_ptr = ptd_expected_sojourn_time_subset(
                    g.c_graph(), indices_b.data(), n_indices
                );

                if (sojourn_ptr == NULL) {
                    for (size_t i = 0; i < n_indices; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                } else {
                    std::memcpy(result_b, sojourn_ptr, n_indices * sizeof(double));
                    free(sojourn_ptr);
                }
                } catch (const std::exception& e) {
                    berr.record(e);
                    double* result_b = result_data + (b * n_indices);
                    for (size_t i = 0; i < n_indices; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                } catch (...) {
                    berr.record_unknown();
                    double* result_b = result_data + (b * n_indices);
                    for (size_t i = 0; i < n_indices; i++) {
                        result_b[i] = std::numeric_limits<double>::quiet_NaN();
                    }
                }
            }
            if (berr.seen) {
                return ffi::Error::InvalidArgument(berr.message());
            }

        } else {
            // Not batched — same per-thread reuse as the batched branch.
            phasic::Graph* g_ptr = nullptr;
            {
                g_ptr = per_thread_graph_for(*builder, theta_len);
            }
            phasic::Graph& g = *g_ptr;
            ptd_graph_update_weights(
                g.c_graph(),
                const_cast<double*>(theta_data),
                theta_len,
                /*use_log=*/false
            );

            std::vector<size_t> indices_vec(n_indices);
            for (size_t i = 0; i < n_indices; i++) {
                if (indices_data[i] < 0) {
                    return ffi::Error::InvalidArgument(
                        "Negative index at position " + std::to_string(i)
                    );
                }
                indices_vec[i] = static_cast<size_t>(indices_data[i]);
            }

            double* sojourn_ptr = ptd_expected_sojourn_time_subset(
                g.c_graph(), indices_vec.data(), n_indices
            );

            if (sojourn_ptr == NULL) {
                return ffi::Error::Internal(
                    std::string("ptd_expected_sojourn_time_subset failed: ") + std::string((const char*)ptd_err)
                );
            }

            std::memcpy(result_data, sojourn_ptr, n_indices * sizeof(double));
            free(sojourn_ptr);
        }

        return ffi::Error::Success();

    } catch (const std::exception& e) {
        PTD_LOG_ERROR("ComputeSojournTimesFfiImpl exception: %s", e.what());
        return ffi::Error::Internal(e.what());
    }
}

// ===========================================================================
// BackwardProbabilitiesFfiImpl
// ===========================================================================

ffi::Error BackwardProbabilitiesFfiImpl(
    std::string_view structure_json,
    ffi::Buffer<ffi::F64> theta,
    ffi::Buffer<ffi::S32> target_vertices,
    ffi::ResultBuffer<ffi::F64> result
) {
    try {
        std::string json_str(structure_json);

        std::shared_ptr<GraphBuilder> builder;
        builder = cached_builder(json_str);

        // theta: (theta_len,) or (batch, theta_len) under vmap.
        auto theta_dims = theta.dimensions();
        size_t theta_batch_size = 1, theta_len;
        if (theta_dims.size() == 1) {
            theta_len = theta_dims[0];
        } else if (theta_dims.size() == 2) {
            theta_batch_size = theta_dims[0];
            theta_len = theta_dims[1];
        } else {
            return ffi::Error::InvalidArgument("theta must be 1D or 2D array");
        }

        // targets: (n_targets,) or (batch, n_targets).
        auto target_dims = target_vertices.dimensions();
        size_t n_targets = target_dims[target_dims.size() - 1];
        size_t target_batch_size = (target_dims.size() >= 2) ? target_dims[0] : 1;

        // result: (n_verts,) or (batch, n_verts). The last dim is the caller's
        // declared per-element vertex count; writes MUST be bounded by it.
        auto res_dims = result->dimensions();
        size_t result_batch = 1, n_verts_declared;
        if (res_dims.size() == 1) {
            n_verts_declared = res_dims[0];
        } else {
            result_batch = res_dims[0];
            n_verts_declared = res_dims[res_dims.size() - 1];
        }

        // phase 0c, D-11: the batch comes from the operands; a result with
        // a leading axis is checked against it below, never trusted to
        // widen it (a 1-D result with a 2-D theta used to be overrun). A
        // batched result with unbatched operands keeps the old broadcast.
        {   // review 8 M1: operand batches are 1 or the batch
            ffi::Error e = ptd_ffi_check_batch_sizes(
                "backward_probabilities",
                {{"theta", theta_batch_size}, {"targets", target_batch_size}});
            if (e.failure()) return e;
        }
        size_t batch_size = std::max(theta_batch_size, target_batch_size);
        if (batch_size == 1 && result_batch > 1) {
            batch_size = result_batch;
        }
        {
            ffi::Error e = ptd_ffi_check_result_size(
                "backward_probabilities", "result", result->element_count(),
                batch_size, n_verts_declared);
            if (e.failure()) return e;
        }
        bool theta_is_broadcast = (theta_batch_size == 1 && batch_size > 1);
        bool target_is_broadcast = (target_batch_size == 1 && batch_size > 1);
        if ((theta_batch_size > 1 && theta_batch_size != batch_size)
                || (target_batch_size > 1 && target_batch_size != batch_size)) {
            return ffi::Error::InvalidArgument(
                "Batch sizes must match: theta=" + std::to_string(theta_batch_size)
                + " targets=" + std::to_string(target_batch_size));
        }

        const double* theta_data = theta.typed_data();
        const int32_t* target_data = target_vertices.typed_data();
        double* result_data = result->typed_data();

        for (size_t b = 0; b < batch_size; b++) {
            const double* theta_b = theta_is_broadcast ? theta_data
                                                       : (theta_data + b * theta_len);
            const int32_t* target_b = target_is_broadcast ? target_data
                                                          : (target_data + b * n_targets);

            Graph g = builder->build(theta_b, theta_len);
            size_t n_verts = g.c_graph()->vertices_length;
            // Bound the write by the declared buffer length; a caller that
            // under-declares n_vertices would otherwise overrun the XLA buffer.
            if (n_verts != n_verts_declared) {
                return ffi::Error::InvalidArgument(
                    "backward_probabilities: result buffer has n_vertices="
                    + std::to_string(n_verts_declared)
                    + " but graph has " + std::to_string(n_verts));
            }

            std::vector<size_t> targets(n_targets);
            for (size_t i = 0; i < n_targets; i++) {
                targets[i] = static_cast<size_t>(target_b[i]);
            }

            double* h = ptd_backward_probabilities(g.c_graph(), targets.data(), n_targets);
            if (h == nullptr) {
                return ffi::Error::Internal(
                    "ptd_backward_probabilities returned NULL");
            }
            double* result_b = result_data + b * n_verts_declared;
            for (size_t i = 0; i < n_verts_declared; i++) {
                result_b[i] = h[i];
            }
            free(h);
        }

        return ffi::Error::Success();
    } catch (const std::exception& e) {
        return ffi::Error::Internal(
            std::string("BackwardProbabilitiesFfiImpl error: ") + e.what()
        );
    }
}

// ===========================================================================
// SamplePathConditionedFfiImpl
// ===========================================================================

ffi::Error SamplePathConditionedFfiImpl(
    std::string_view structure_json,
    int32_t max_length,
    ffi::Buffer<ffi::F64> theta,
    ffi::Buffer<ffi::S32> target_vertex,
    ffi::Buffer<ffi::S32> seed,
    ffi::ResultBuffer<ffi::S32> out_indices,
    ffi::ResultBuffer<ffi::F64> out_times
) {
    try {
        std::string json_str(structure_json);

        std::shared_ptr<GraphBuilder> builder;
        builder = cached_builder(json_str);

        // Parse dimensions for vmap batching
        auto theta_dims = theta.dimensions();
        auto target_dims = target_vertex.dimensions();
        auto seed_dims = seed.dimensions();

        size_t theta_len = theta_dims[theta_dims.size() - 1];
        size_t ml = static_cast<size_t>(max_length);

        const double* theta_data = theta.typed_data();
        const int32_t* target_data = target_vertex.typed_data();
        const int32_t* seed_data = seed.typed_data();
        int32_t* indices_out = out_indices->typed_data();
        double* times_out = out_times->typed_data();

        // Determine batch sizes per buffer (handle broadcasting)
        size_t theta_batch = (theta_dims.size() == 2) ? theta_dims[0] : 1;
        size_t target_batch = (target_dims.size() == 2) ? target_dims[0] : 1;
        size_t seed_batch = (seed_dims.size() == 2) ? seed_dims[0] : 1;
        size_t batch_size = std::max({theta_batch, target_batch, seed_batch});

        {   // review 8 M1: this handler compared no batch sizes at all
            ffi::Error e = ptd_ffi_check_batch_sizes(
                "sample_path_conditioned",
                {{"theta", theta_batch}, {"targets", target_batch}, {"seed", seed_batch}});
            if (e.failure()) return e;
        }
        {   // phase 0c, D-11: never write past either declared result
            ffi::Error e = ptd_ffi_check_result_size(
                "sample_path_conditioned", "indices", out_indices->element_count(),
                batch_size, ml);
            if (e.failure()) return e;
            e = ptd_ffi_check_result_size(
                "sample_path_conditioned", "times", out_times->element_count(),
                batch_size, ml);
            if (e.failure()) return e;
        }

        if (batch_size > 1) {
            bool theta_is_broadcast = (theta_batch <= 1);

            if (theta_is_broadcast) {
                // Optimized: build graph ONCE, cache backward probs per unique target
                Graph g = builder->build(theta_data, theta_len);

                // Precompute backward probs for each unique target vertex
                std::unordered_map<int32_t, double*> bp_cache;
                for (size_t b = 0; b < batch_size; b++) {
                    int32_t tv = target_data[target_batch > 1 ? b : 0];
                    if (bp_cache.find(tv) == bp_cache.end()) {
                        size_t target_sz = static_cast<size_t>(tv);
                        bp_cache[tv] = ptd_backward_probabilities(
                            g.c_graph(), &target_sz, 1
                        );
                    }
                }

                // Sample all paths in parallel (graph and bp_cache are read-only).
                // Body wrapped: an exception escaping an OpenMP structured block
                // calls std::terminate. See BatchError.
                BatchError berr;
                #pragma omp parallel for if(batch_size > 4)
                for (size_t b = 0; b < batch_size; b++) {
                    try {
                        int32_t tv = target_data[target_batch > 1 ? b : 0];
                        unsigned int rng_seed = static_cast<unsigned int>(
                            seed_data[seed_batch > 1 ? b : 0]
                        );
                        ptd_random_sample_path_conditioned_fixed(
                            g.c_graph(), bp_cache[tv], ml, rng_seed,
                            indices_out + b * ml, times_out + b * ml
                        );
                    } catch (const std::exception& e) {
                        berr.record(e);
                        for (int i = 0; i < ml; i++) {
                            indices_out[b * ml + i] = -1;
                            times_out[b * ml + i] =
                                std::numeric_limits<double>::quiet_NaN();
                        }
                    } catch (...) {
                        berr.record_unknown();
                        for (int i = 0; i < ml; i++) {
                            indices_out[b * ml + i] = -1;
                            times_out[b * ml + i] =
                                std::numeric_limits<double>::quiet_NaN();
                        }
                    }
                }

                // Free cached backward probs
                for (auto& [key, ptr] : bp_cache) {
                    free(ptr);
                }
                if (berr.seen) {
                    return ffi::Error::InvalidArgument(berr.message());
                }
            } else {
                // Theta varies per batch element: build graph per element.
                // Body wrapped: build() throws (bad theta length; non-positive
                // 'log' product; negative 'formula' weight) and an exception
                // escaping an OpenMP structured block calls std::terminate.
                // See BatchError.
                BatchError berr;
                #pragma omp parallel for if(batch_size > 4)
                for (size_t b = 0; b < batch_size; b++) {
                    try {
                        std::shared_ptr<GraphBuilder> local_builder = cached_builder(json_str);

                        const double* theta_b = theta_data + b * theta_len;
                        int32_t tv = target_data[target_batch > 1 ? b : 0];
                        unsigned int rng_seed = static_cast<unsigned int>(
                            seed_data[seed_batch > 1 ? b : 0]
                        );

                        Graph g = local_builder->build(theta_b, theta_len);
                        size_t target_sz = static_cast<size_t>(tv);
                        double* h = ptd_backward_probabilities(
                            g.c_graph(), &target_sz, 1
                        );

                        ptd_random_sample_path_conditioned_fixed(
                            g.c_graph(), h, ml, rng_seed,
                            indices_out + b * ml, times_out + b * ml
                        );
                        free(h);
                    } catch (const std::exception& e) {
                        berr.record(e);
                        for (int i = 0; i < ml; i++) {
                            indices_out[b * ml + i] = -1;
                            times_out[b * ml + i] =
                                std::numeric_limits<double>::quiet_NaN();
                        }
                    } catch (...) {
                        berr.record_unknown();
                        for (int i = 0; i < ml; i++) {
                            indices_out[b * ml + i] = -1;
                            times_out[b * ml + i] =
                                std::numeric_limits<double>::quiet_NaN();
                        }
                    }
                }
                if (berr.seen) {
                    return ffi::Error::InvalidArgument(berr.message());
                }
            }
        } else {
            // Single sample (no batch)
            int32_t target_v = target_data[0];
            unsigned int rng_seed = static_cast<unsigned int>(seed_data[0]);

            Graph g = builder->build(theta_data, theta_len);
            size_t target_sz = static_cast<size_t>(target_v);
            double* h = ptd_backward_probabilities(g.c_graph(), &target_sz, 1);

            ptd_random_sample_path_conditioned_fixed(
                g.c_graph(), h, ml, rng_seed, indices_out, times_out
            );
            free(h);
        }

        return ffi::Error::Success();
    } catch (const std::exception& e) {
        return ffi::Error::Internal(
            std::string("SamplePathConditionedFfiImpl error: ") + e.what()
        );
    }
}

// ===========================================================================
// Negative-rate guard (shared by both daisy-chain handlers)
// ===========================================================================
//
// A transition rate cannot be negative. When theta drives an edge weight below
// zero, NOTHING downstream complains: ptd_graph_update_weights accepts it, and
// the elimination / uniformization solvers happily run on it and return
// negative "probabilities". Those then invert and explode any gradient built on
// top (an FD backward that probes theta_i - eps below zero was observed to flip
// the gradient's sign and inflate it by ~12 orders of magnitude), and only
// surface much later as an opaque NaN. Fail loudly at the source instead.
//
// The tolerance absorbs round-off in the coefficient dot product; edge weights
// come from small-integer coefficients times theta, so genuine round-off is
// ~1e-19. A weight past this bound is a sign error, not noise. Exactly-zero
// weights are legal (they simply remove the edge) and must NOT trip the guard.
constexpr double kMinEdgeWeight = -1e-12;

// Most negative edge weight in the graph, or 0.0 if none is negative.
static double most_negative_edge_weight(struct ptd_graph* g) {
    double worst = 0.0;
    for (size_t i = 0; i < g->vertices_length; ++i) {
        struct ptd_vertex* v = g->vertices[i];
        for (size_t j = 0; j < v->edges_length; ++j) {
            const double w = v->edges[j]->weight;
            if (w < worst) worst = w;
        }
    }
    return worst;
}

// ===========================================================================
// DaisyChainJointProbsFfiImpl: full daisy-chain joint-probs in C
// ===========================================================================
//
// Performs the full daisy chain end-to-end inside the FFI handler so the
// SVGD loop crosses the Python↔C boundary exactly once per forward (matching
// the vanilla joint-prob path's perf characteristics). Mirrors the structural
// pattern of ComputeSojournTimesFfiImpl: thread-local builder cache, OpenMP-
// parallel vmap loop, fresh Graph per batch element (each batch element
// receives different theta/IPV so a per-epoch persistent graph would buy
// nothing here).
//
// Daisy-chain metadata (epoch_dts, t_eval, n_epochs, ipv_target_indices,
// t_aux_keys, t_aux_values, t_vertex_indices) is encoded into the
// structure_json under a top-level "_daisy_chain" object. GraphBuilder
// silently ignores unknown JSON fields, so the same JSON is reused for both
// graph construction and metadata extraction.

ffi::Error DaisyChainJointProbsFfiImpl(
    std::string_view structure_json,
    ffi::Buffer<ffi::F64> theta,
    ffi::Buffer<ffi::F64> initial_ipv,
    ffi::ResultBuffer<ffi::F64> result
) {
    try {
        ensure_omp_full_width_once();

        std::string json_str(structure_json);

        // Thread-local GraphBuilder cache lookup (mirrors
        // ComputeSojournTimesFfiImpl).
        std::shared_ptr<GraphBuilder> builder;
        try {
            builder = cached_builder(json_str);
        } catch (const std::exception& e) {
            return ffi::Error::InvalidArgument(
                std::string("Failed to parse JSON: ") + e.what()
            );
        }

        // Look up cached daisy-chain metadata (parsed JSON + topology-
        // only lookup tables: aux_set, t_to_aux, collapsed_pos). On
        // first call for this builder, parse the JSON, build a
        // throwaway Graph to read n_vertices, then populate the cache.
        std::shared_ptr<const DaisyChainMeta> meta;
        {
            std::lock_guard<std::mutex> lock(daisy_chain_meta_init_mutex);
            auto meta_it = daisy_chain_meta_cache.find(json_str);
            if (meta_it != daisy_chain_meta_cache.end()) {
                meta = meta_it->second;
            } else {
                auto m = std::make_shared<DaisyChainMeta>();
                nlohmann::json j;
                try {
                    j = nlohmann::json::parse(json_str);
                } catch (const std::exception& e) {
                    return ffi::Error::InvalidArgument(
                        std::string("Failed to re-parse JSON for daisy-chain metadata: ") + e.what()
                    );
                }
                if (!j.contains("_daisy_chain")) {
                    return ffi::Error::InvalidArgument(
                        "structure_json must contain a top-level \"_daisy_chain\" "
                        "object with daisy-chain metadata."
                    );
                }
                const auto& dc = j["_daisy_chain"];
                m->n_epochs            = dc.at("n_epochs").get<int>();
                m->param_length        = dc.at("param_length").get<int>();
                m->t_eval              = dc.at("t_eval").get<double>();
                // Granularity is optional for backwards compatibility — older
                // callers built JSON without this field. Default 0 = auto.
                m->granularity         = dc.contains("granularity")
                                         ? dc.at("granularity").get<int>() : 0;
                m->epoch_dts           = dc.at("epoch_dts").get<std::vector<double>>();
                m->ipv_target_indices  = dc.at("ipv_target_indices").get<std::vector<int>>();
                m->t_aux_keys          = dc.at("t_aux_keys").get<std::vector<int>>();
                m->t_aux_values        = dc.at("t_aux_values").get<std::vector<int>>();
                m->t_vertex_indices    = dc.at("t_vertex_indices").get<std::vector<int>>();

                if (m->n_epochs < 1) {
                    return ffi::Error::InvalidArgument("n_epochs must be >= 1");
                }
                if (static_cast<int>(m->epoch_dts.size()) != m->n_epochs - 1) {
                    return ffi::Error::InvalidArgument(
                        "epoch_dts must have length n_epochs - 1"
                    );
                }
                if (m->t_aux_keys.size() != m->t_aux_values.size()) {
                    return ffi::Error::InvalidArgument(
                        "_t_aux_map keys and values must have the same length"
                    );
                }

                // aux_set + t_to_aux are pure topology — independent of
                // graph instance. Compute now from the parsed JSON.
                m->aux_set.reserve(m->t_aux_values.size());
                for (int v : m->t_aux_values) m->aux_set.insert(v);
                m->t_to_aux.reserve(m->t_aux_keys.size());
                for (size_t k = 0; k < m->t_aux_keys.size(); ++k) {
                    m->t_to_aux[m->t_aux_keys[k]] = m->t_aux_values[k];
                }

                // collapsed_pos requires n_vertices, which is only
                // available from a built Graph. Build a single
                // throwaway here (small one-time cost; subsequent
                // calls reuse the cached metadata).
                std::vector<double> dummy_theta(m->param_length, 1.0);
                phasic::Graph probe = builder->build(
                    dummy_theta.data(), static_cast<size_t>(m->param_length)
                );
                m->n_vertices = probe.vertices_length();
                m->collapsed_pos.assign(m->n_vertices, -1);
                int rank = 0;
                for (size_t i = 0; i < m->n_vertices; ++i) {
                    if (m->aux_set.count(static_cast<int>(i))) continue;
                    m->collapsed_pos[i] = rank++;
                }
                m->n_collapsed = static_cast<size_t>(rank);

                daisy_chain_meta_cache[json_str] = m;
                meta = m;
            }
        }

        const int n_epochs       = meta->n_epochs;
        const int param_length   = meta->param_length;
        const double t_eval      = meta->t_eval;
        const int granularity    = meta->granularity;
        const auto& epoch_dts          = meta->epoch_dts;
        const auto& ipv_target_indices = meta->ipv_target_indices;
        const auto& t_vertex_indices   = meta->t_vertex_indices;
        const auto& aux_set            = meta->aux_set;
        const auto& t_to_aux           = meta->t_to_aux;
        const auto& collapsed_pos      = meta->collapsed_pos;
        const size_t n_vertices  = meta->n_vertices;
        const size_t n_collapsed = meta->n_collapsed;
        const size_t n_ipv       = ipv_target_indices.size();
        const size_t n_t         = t_vertex_indices.size();

        // Parse dimensions (handle vmap batching; mirrors
        // ComputeSojournTimesFfiImpl).
        auto theta_dims = theta.dimensions();
        auto ipv_dims = initial_ipv.dimensions();

        size_t theta_len, ipv_len;
        size_t theta_batch_size = 1;
        size_t ipv_batch_size = 1;

        if (theta_dims.size() == 1) {
            theta_len = theta_dims[0];
        } else if (theta_dims.size() == 2) {
            theta_batch_size = theta_dims[0];
            theta_len = theta_dims[1];
        } else {
            return ffi::Error::InvalidArgument("theta must be 1D or 2D");
        }
        if (ipv_dims.size() == 1) {
            ipv_len = ipv_dims[0];
        } else if (ipv_dims.size() == 2) {
            ipv_batch_size = ipv_dims[0];
            ipv_len = ipv_dims[1];
        } else {
            return ffi::Error::InvalidArgument("initial_ipv must be 1D or 2D");
        }

        if (theta_len != static_cast<size_t>(n_epochs * param_length)) {
            return ffi::Error::InvalidArgument(
                "theta length must equal n_epochs * param_length"
            );
        }
        if (ipv_len != n_ipv) {
            return ffi::Error::InvalidArgument(
                "initial_ipv length must equal len(ipv_target_indices)"
            );
        }

        const double* theta_data = theta.typed_data();
        const double* ipv_data = initial_ipv.typed_data();
        double* result_data = result->typed_data();

        // Phase 0d, OI-152 (as review 8 M1 for the other handlers): the old
        // check compared only sizes above 1, so a batch of 0 next to one above
        // 0 read an empty buffer (segfault, probe 2026-12-14).
        {
            ffi::Error e = ptd_ffi_check_batch_sizes(
                "daisy_chain_joint_probs",
                {{"theta", theta_batch_size}, {"initial_ipv", ipv_batch_size}});
            if (e.failure()) return e;
        }
        const size_t batch_size = std::max(theta_batch_size, ipv_batch_size);
        {
            ffi::Error e = ptd_ffi_check_result_size(
                "daisy_chain_joint_probs", "result", result->element_count(),
                batch_size, n_t);
            if (e.failure()) return e;
        }

#ifdef PHASIC_HAVE_OPENMP
        PTD_LOG_DEBUG(
            "DaisyChainJointProbsFfiImpl: batch_size=%zu, "
            "omp_get_max_threads()=%d",
            batch_size, omp_get_max_threads()
        );
#else
        PTD_LOG_DEBUG(
            "DaisyChainJointProbsFfiImpl: batch_size=%zu, OpenMP disabled",
            batch_size
        );
#endif

        // Negative-rate detection, shared across the OpenMP batch loop. We
        // cannot return from inside the loop, so record and report after it.
        bool neg_rate_seen = false;
        double neg_rate_worst = 0.0;

        // Per-batch daisy chain. OpenMP parallelises over batch
        // elements; each thread reuses a persistent Graph across
        // batch elements via update_weights (no per-iter alloc).
        #pragma omp parallel for if(batch_size > 1)
        for (size_t b = 0; b < batch_size; ++b) {
            const double* theta_b =
                (theta_batch_size > 1) ? theta_data + b * theta_len : theta_data;
            const double* ipv_b_in =
                (ipv_batch_size > 1) ? ipv_data + b * ipv_len : ipv_data;
            double* result_b = result_data + b * n_t;

            // Per-thread Graph reuse: each OMP thread builds its
            // Graph once on first use, then reuses via update_weights
            // (in-place edge-weight mutation, zero alloc) and
            // update_ipv on every subsequent batch element. The
            // initial build uses dummy theta — every batch element
            // overwrites via update_weights inside the per-epoch
            // loop, so initial values are irrelevant beyond
            // satisfying the length check.
            phasic::Graph* g_ptr = nullptr;
            {
                g_ptr = per_thread_graph_for(
                    *builder, static_cast<size_t>(param_length));
            }
            phasic::Graph& g = *g_ptr;

            // Working IPV (length n_ipv) — initialised to user's
            // initial_ipv, then overwritten between epochs.
            std::vector<double> ipv_work(ipv_b_in, ipv_b_in + n_ipv);

            // Iterate epochs 0 .. n_epochs - 1.
            for (int epoch = 0; epoch < n_epochs; ++epoch) {
                const double* theta_epoch = theta_b + epoch * param_length;

                // Set IPV and theta on the graph. Both update_ipv and
                // update_weights bump weight_version, so the cached
                // ph_context_markov gets rebuilt on the next
                // stop_probability call.
                ptd_graph_update_ipv(
                    g.c_graph(), ipv_work.data(), n_ipv
                );
                if (ptd_err[0] != '\0') {
                    PTD_LOG_ERROR(
                        "DaisyChainJointProbsFfiImpl: ptd_graph_update_ipv "
                        "failed at epoch %d: %s", epoch, (const char*)ptd_err
                    );
                    ptd_err[0] = '\0';
                    for (size_t k = 0; k < n_t; ++k) {
                        result_b[k] = std::numeric_limits<double>::quiet_NaN();
                    }
                    goto next_batch;
                }

                ptd_graph_update_weights(
                    g.c_graph(),
                    const_cast<double*>(theta_epoch),
                    static_cast<size_t>(param_length),
                    /*use_log=*/false
                );
                if (ptd_err[0] != '\0') {
                    PTD_LOG_ERROR(
                        "DaisyChainJointProbsFfiImpl: ptd_graph_update_weights "
                        "failed at epoch %d: %s", epoch, (const char*)ptd_err
                    );
                    ptd_err[0] = '\0';
                    for (size_t k = 0; k < n_t; ++k) {
                        result_b[k] = std::numeric_limits<double>::quiet_NaN();
                    }
                    goto next_batch;
                }

                // Rates must be >= 0. See most_negative_edge_weight: the
                // solvers below would otherwise run on a negative rate and
                // return negative "probabilities" without complaint.
                {
                    const double worst_w =
                        most_negative_edge_weight(g.c_graph());
                    if (worst_w < kMinEdgeWeight) {
                        #pragma omp critical(daisy_neg_rate)
                        {
                            neg_rate_seen = true;
                            if (worst_w < neg_rate_worst)
                                neg_rate_worst = worst_w;
                        }
                        for (size_t k = 0; k < n_t; ++k) {
                            result_b[k] =
                                std::numeric_limits<double>::quiet_NaN();
                        }
                        goto next_batch;
                    }
                }

                // Decide which time to evaluate stop_probability at.
                const double t_step =
                    (epoch < n_epochs - 1) ? epoch_dts[epoch] : t_eval;

                std::vector<double> raw;
                try {
                    raw = g.stop_probability(t_step, granularity);
                } catch (const std::exception& e) {
                    PTD_LOG_ERROR(
                        "DaisyChainJointProbsFfiImpl: stop_probability "
                        "failed at epoch %d (t=%g): %s",
                        epoch, t_step, e.what()
                    );
                    for (size_t k = 0; k < n_t; ++k) {
                        result_b[k] = std::numeric_limits<double>::quiet_NaN();
                    }
                    goto next_batch;
                }
                if (raw.size() != n_vertices) {
                    PTD_LOG_ERROR(
                        "DaisyChainJointProbsFfiImpl: stop_probability "
                        "returned size %zu, expected %zu",
                        raw.size(), n_vertices
                    );
                    for (size_t k = 0; k < n_t; ++k) {
                        result_b[k] = std::numeric_limits<double>::quiet_NaN();
                    }
                    goto next_batch;
                }

                // Collapse t-aux pairs into (n_collapsed,) vector.
                // collapsed[collapsed_pos[v]] = raw[v] +
                //     raw[t_to_aux[v]] (if v is a t-vertex).
                std::vector<double> collapsed(n_collapsed, 0.0);
                for (size_t v = 0; v < n_vertices; ++v) {
                    if (aux_set.count(static_cast<int>(v))) continue;
                    double p = raw[v];
                    auto it_aux = t_to_aux.find(static_cast<int>(v));
                    if (it_aux != t_to_aux.end()) {
                        p += raw[static_cast<size_t>(it_aux->second)];
                    }
                    collapsed[collapsed_pos[v]] = p;
                }

                if (epoch < n_epochs - 1) {
                    // Project collapsed → next-epoch IPV by indexing at
                    // ipv_target_indices' collapsed positions.
                    for (size_t k = 0; k < n_ipv; ++k) {
                        int v_idx = ipv_target_indices[k];
                        ipv_work[k] = collapsed[collapsed_pos[v_idx]];
                    }
                } else {
                    // Final epoch: write joint-probs at t-vertex
                    // collapsed positions to the result buffer.
                    for (size_t k = 0; k < n_t; ++k) {
                        int v_idx = t_vertex_indices[k];
                        result_b[k] = collapsed[collapsed_pos[v_idx]];
                    }
                }
            }
            continue;
            next_batch:;  // jump target on per-batch error
        }

        if (neg_rate_seen) {
            return ffi::Error::InvalidArgument(
                "DaisyChainJointProbsFfiImpl: theta produced a NEGATIVE "
                "transition rate (most negative edge weight: " +
                std::to_string(neg_rate_worst) +
                "). A rate cannot be negative -- the solver's output would "
                "not be a probability distribution. Under 'linear' weights "
                "this means some theta component went below zero."
            );
        }

        return ffi::Error::Success();
    } catch (const std::exception& e) {
        PTD_LOG_ERROR("DaisyChainJointProbsFfiImpl exception: %s", e.what());
        return ffi::Error::Internal(e.what());
    }
}

// ===========================================================================
// DaisyChainSojournFfiImpl: daisy chain with a granularity-free FINAL-epoch read.
//
// Intermediate epochs (0 .. n_epochs-2) use the JSP stop_probability handoff
// (identical to DaisyChainJointProbsFfiImpl). The FINAL epoch runs to
// absorption (t -> inf), where the joint probability is exactly
//   joint_prob[t-state v] = r_v * expected_sojourn(v) * handoff_mass
// read off the NO-TRAPPING "sojourn" graph via graph elimination -- exact,
// granularity-free, and with no finite-t_eval truncation. Avoids the dominant
// long-time stop_probability(t_eval) forward solve while keeping OpenMP
// particle-batching. (r_v = the t-vertex exit rate = the mutation slot
// theta_final[param_length-1]; handoff_mass = sum of the final-epoch handoff
// IPV, which expected_sojourn normalises to unit mass.)
// ===========================================================================
ffi::Error DaisyChainSojournFfiImpl(
    std::string_view structure_json,          // JSP graph + _daisy_chain (+ sojourn fields)
    std::string_view sojourn_structure_json,  // no-trapping sojourn graph
    ffi::Buffer<ffi::F64> theta,              // (n_epochs*param_length,) or (B, ...)
    ffi::Buffer<ffi::F64> initial_ipv,        // (n_ipv,) or (B, n_ipv)
    ffi::ResultBuffer<ffi::F64> result        // (n_t,) or (B, n_t)
) {
    try {
        ensure_omp_full_width_once();
        std::string jsp_json(structure_json);
        std::string soj_json(sojourn_structure_json);

        // Builders (thread-local cache, keyed by JSON string).
        std::shared_ptr<GraphBuilder> jsp_builder, soj_builder;
        {
            // Both builders are held here, so caching the second cannot
            // destroy the first even at capacity 1.
            try { jsp_builder = cached_builder(jsp_json); }
            catch (const std::exception& e) { return ffi::Error::InvalidArgument(std::string("Failed to parse JSP JSON: ") + e.what()); }
            try { soj_builder = cached_builder(soj_json); }
            catch (const std::exception& e) { return ffi::Error::InvalidArgument(std::string("Failed to parse sojourn JSON: ") + e.what()); }
        }

        // Parse metadata from the JSP JSON's _daisy_chain block.
        nlohmann::json j;
        try { j = nlohmann::json::parse(jsp_json); }
        catch (const std::exception& e) { return ffi::Error::InvalidArgument(std::string("re-parse JSP JSON: ") + e.what()); }
        if (!j.contains("_daisy_chain"))
            return ffi::Error::InvalidArgument("structure_json must contain a _daisy_chain object");
        const auto& dc = j["_daisy_chain"];
        const int n_epochs     = dc.at("n_epochs").get<int>();
        const int param_length = dc.at("param_length").get<int>();
        const int granularity  = dc.contains("granularity") ? dc.at("granularity").get<int>() : 0;
        const auto epoch_dts          = dc.at("epoch_dts").get<std::vector<double>>();
        const auto ipv_target_indices = dc.at("ipv_target_indices").get<std::vector<int>>();
        const auto t_aux_keys         = dc.at("t_aux_keys").get<std::vector<int>>();
        const auto t_aux_values       = dc.at("t_aux_values").get<std::vector<int>>();
        const auto sojourn_jsp_gather = dc.at("sojourn_jsp_gather").get<std::vector<int>>();
        const auto sojourn_t_indices  = dc.at("sojourn_t_indices").get<std::vector<int>>();

        if (n_epochs < 1) return ffi::Error::InvalidArgument("n_epochs must be >= 1");
        if (static_cast<int>(epoch_dts.size()) != n_epochs - 1)
            return ffi::Error::InvalidArgument("epoch_dts must have length n_epochs - 1");

        const size_t n_ipv         = ipv_target_indices.size();
        const size_t sojourn_n_ipv = sojourn_jsp_gather.size();
        const size_t n_t           = sojourn_t_indices.size();

        std::unordered_set<int> aux_set(t_aux_values.begin(), t_aux_values.end());
        std::unordered_map<int,int> t_to_aux;
        for (size_t k = 0; k < t_aux_keys.size(); ++k) t_to_aux[t_aux_keys[k]] = t_aux_values[k];

        // JSP n_vertices + collapsed_pos (one probe build for topology).
        size_t jsp_n_vertices;
        {
            std::vector<double> dummy(param_length, 1.0);
            phasic::Graph probe = jsp_builder->build(dummy.data(), static_cast<size_t>(param_length));
            jsp_n_vertices = probe.vertices_length();
        }
        // Probe soj_builder too, OUTSIDE the OpenMP region below. Its only build
        // (a unit-weight topology build, per-thread cached) sits inside the
        // parallel-for at ~1960; if that build throws -- e.g. a 'log'/'formula'
        // sojourn graph with a non-positive unit-weight product -- the exception
        // would escape the structured block and std::terminate. Forcing the
        // throw here (inside the function-level try/catch) makes it a catchable
        // ffi::Error instead. The build is a topology-only probe, so the result
        // is discarded.
        {
            std::vector<double> dummy(param_length, 1.0);
            (void) soj_builder->build(dummy.data(), static_cast<size_t>(param_length));
        }
        std::vector<int> collapsed_pos(jsp_n_vertices, -1);
        { int rank = 0; for (size_t i = 0; i < jsp_n_vertices; ++i) { if (aux_set.count(static_cast<int>(i))) continue; collapsed_pos[i] = rank++; } }

        // Dimensions (vmap batching).
        auto theta_dims = theta.dimensions();
        auto ipv_dims = initial_ipv.dimensions();
        size_t theta_len, ipv_len, theta_bs = 1, ipv_bs = 1;
        if (theta_dims.size() == 1) theta_len = theta_dims[0];
        else if (theta_dims.size() == 2) { theta_bs = theta_dims[0]; theta_len = theta_dims[1]; }
        else return ffi::Error::InvalidArgument("theta must be 1D or 2D");
        if (ipv_dims.size() == 1) ipv_len = ipv_dims[0];
        else if (ipv_dims.size() == 2) { ipv_bs = ipv_dims[0]; ipv_len = ipv_dims[1]; }
        else return ffi::Error::InvalidArgument("initial_ipv must be 1D or 2D");
        if (theta_len != static_cast<size_t>(n_epochs * param_length))
            return ffi::Error::InvalidArgument("theta length must equal n_epochs * param_length");
        if (ipv_len != n_ipv)
            return ffi::Error::InvalidArgument("initial_ipv length must equal len(ipv_target_indices)");

        const double* theta_data = theta.typed_data();
        const double* ipv_data = initial_ipv.typed_data();
        double* result_data = result->typed_data();
        // Phase 0d, OI-152: this handler compared no batch sizes, so theta 2
        // rows with initial_ipv 3 wrote 3 rows into a 2-row result (heap
        // corruption), theta 3 with ipv 2 read past ipv (a NaN row, no error)
        // and a batch of 0 read an empty buffer (segfault); probe 2026-12-14.
        {
            ffi::Error e = ptd_ffi_check_batch_sizes(
                "daisy_chain_sojourn",
                {{"theta", theta_bs}, {"initial_ipv", ipv_bs}});
            if (e.failure()) return e;
        }
        const size_t batch_size = std::max(theta_bs, ipv_bs);
        {
            ffi::Error e = ptd_ffi_check_result_size(
                "daisy_chain_sojourn", "result", result->element_count(),
                batch_size, n_t);
            if (e.failure()) return e;
        }

        // Negative-rate detection, shared across the OpenMP batch loop. We
        // cannot return from inside the loop, so record and report after it.
        bool neg_rate_seen = false;
        double neg_rate_worst = 0.0;

        #pragma omp parallel for if(batch_size > 1)
        for (size_t b = 0; b < batch_size; ++b) {
            const double* theta_b = (theta_bs > 1) ? theta_data + b * theta_len : theta_data;
            const double* ipv_b_in = (ipv_bs > 1) ? ipv_data + b * ipv_len : ipv_data;
            double* result_b = result_data + b * n_t;

            phasic::Graph* gj = nullptr;
            phasic::Graph* gs = nullptr;
            {
                gj = per_thread_graph_for(
                    *jsp_builder, static_cast<size_t>(param_length));
            }
            {
                gs = per_thread_graph_for(
                    *soj_builder, static_cast<size_t>(param_length));
            }

            std::vector<double> ipv_work(ipv_b_in, ipv_b_in + n_ipv);
            bool failed = false;

            // Intermediate epochs on the JSP graph (stop_probability handoff).
            for (int epoch = 0; epoch < n_epochs - 1; ++epoch) {
                const double* theta_e = theta_b + epoch * param_length;
                ptd_graph_update_ipv(gj->c_graph(), ipv_work.data(), n_ipv);
                ptd_graph_update_weights(gj->c_graph(), const_cast<double*>(theta_e), static_cast<size_t>(param_length), false);
                // Rates must be >= 0; see most_negative_edge_weight.
                {
                    const double worst_w = most_negative_edge_weight(gj->c_graph());
                    if (worst_w < kMinEdgeWeight) {
                        #pragma omp critical(daisy_neg_rate)
                        {
                            neg_rate_seen = true;
                            if (worst_w < neg_rate_worst) neg_rate_worst = worst_w;
                        }
                        failed = true;
                        break;
                    }
                }
                std::vector<double> raw;
                try { raw = gj->stop_probability(epoch_dts[epoch], granularity); }
                catch (const std::exception& e) { failed = true; break; }
                if (raw.size() != jsp_n_vertices) { failed = true; break; }
                std::vector<double> collapsed(jsp_n_vertices, 0.0);
                for (size_t v = 0; v < jsp_n_vertices; ++v) {
                    if (aux_set.count(static_cast<int>(v))) continue;
                    double p = raw[v];
                    auto it = t_to_aux.find(static_cast<int>(v));
                    if (it != t_to_aux.end()) p += raw[static_cast<size_t>(it->second)];
                    collapsed[collapsed_pos[v]] = p;
                }
                for (size_t k = 0; k < n_ipv; ++k)
                    ipv_work[k] = collapsed[collapsed_pos[ipv_target_indices[k]]];
            }

            if (failed) {
                for (size_t k = 0; k < n_t; ++k) result_b[k] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }

            // Final epoch: granularity-free sojourn read on the no-trapping graph.
            const double* theta_final = theta_b + (n_epochs - 1) * param_length;
            std::vector<double> sojourn_ipv(sojourn_n_ipv, 0.0);
            double handoff_mass = 0.0;
            for (size_t k = 0; k < sojourn_n_ipv; ++k) {
                double m = ipv_work[static_cast<size_t>(sojourn_jsp_gather[k])];
                sojourn_ipv[k] = m;
                handoff_mass += m;
            }
            ptd_graph_update_ipv(gs->c_graph(), sojourn_ipv.data(), sojourn_n_ipv);
            ptd_graph_update_weights(gs->c_graph(), const_cast<double*>(theta_final), static_cast<size_t>(param_length), false);
            // Rates must be >= 0; see most_negative_edge_weight. The final
            // epoch's elimination read is just as happy to run on a negative
            // rate as the stop_probability solve above.
            {
                const double worst_w = most_negative_edge_weight(gs->c_graph());
                if (worst_w < kMinEdgeWeight) {
                    #pragma omp critical(daisy_neg_rate)
                    {
                        neg_rate_seen = true;
                        if (worst_w < neg_rate_worst) neg_rate_worst = worst_w;
                    }
                    for (size_t k = 0; k < n_t; ++k)
                        result_b[k] = std::numeric_limits<double>::quiet_NaN();
                    continue;
                }
            }
            std::vector<size_t> idx(n_t);
            for (size_t k = 0; k < n_t; ++k) idx[k] = static_cast<size_t>(sojourn_t_indices[k]);
            double* soj = ptd_expected_sojourn_time_subset(gs->c_graph(), idx.data(), n_t);
            if (soj == NULL) {
                for (size_t k = 0; k < n_t; ++k) result_b[k] = std::numeric_limits<double>::quiet_NaN();
                continue;
            }
            // r_v = the t-vertex's total exit rate to absorbing vertices, read
            // per-vertex from the live (updated) graph. No assumption that the
            // exit rate equals any particular theta slot, so this is correct for
            // any joint_prob_graph construction, not just the standard one where
            // the exit edge is the mutation-slot coefficient.
            struct ptd_graph* cg = gs->c_graph();
            for (size_t k = 0; k < n_t; ++k) {
                struct ptd_vertex* tv = cg->vertices[idx[k]];
                double r_v = 0.0;
                for (size_t e = 0; e < tv->edges_length; ++e) {
                    struct ptd_edge* ed = tv->edges[e];
                    if (ed->to->edges_length == 0) r_v += ed->weight;
                }
                result_b[k] = r_v * soj[k] * handoff_mass;
            }
            free(soj);
        }

        if (neg_rate_seen) {
            return ffi::Error::InvalidArgument(
                "DaisyChainSojournFfiImpl: theta produced a NEGATIVE "
                "transition rate (most negative edge weight: " +
                std::to_string(neg_rate_worst) +
                "). A rate cannot be negative -- the solver's output would "
                "not be a probability distribution. Under 'linear' weights "
                "this means some theta component went below zero."
            );
        }

        return ffi::Error::Success();
    } catch (const std::exception& e) {
        PTD_LOG_ERROR("DaisyChainSojournFfiImpl exception: %s", e.what());
        return ffi::Error::Internal(e.what());
    }
}

} // namespace ffi_handlers

// Export binding creation functions for Python-side FFI registration
// These create the handler functions on-demand when called from Python
// Following the pattern from XLA_FFI_DEFINE_HANDLER in api.h
XLA_FFI_Handler* CreateComputePmfHandler() {
    // Create a static function pointer using the pattern from XLA_FFI_DEFINE_HANDLER
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")  // JSON as STATIC attribute (not batched)
            .Attr<int32_t>("granularity")
            .Attr<bool>("discrete")
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // theta (batched by vmap)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // times (batched by vmap)
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()    // result
            .To(ffi_handlers::ComputePmfFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateComputeMomentsHandler() {
    // Create a static function pointer using the pattern from XLA_FFI_DEFINE_HANDLER
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")  // JSON as STATIC attribute (not batched)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // theta (batched by vmap)
            .Attr<int32_t>("nr_moments")
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()    // moments
            .To(ffi_handlers::ComputeMomentsFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateComputePmfAndMomentsHandler() {
    // Create a static function pointer using the pattern from XLA_FFI_DEFINE_HANDLER
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")  // JSON as STATIC attribute (not batched)
            .Attr<int32_t>("nr_moments")
            .Attr<int32_t>("granularity")
            .Attr<bool>("discrete")
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // theta (batched by vmap)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // times (batched by vmap)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // rewards (batched by vmap)
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()  // pmf_result
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()  // moments_result
            .To(ffi_handlers::ComputePmfAndMomentsFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateComputePmfMultivariateHandler() {
    // Create a static function pointer using the pattern from XLA_FFI_DEFINE_HANDLER
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")  // JSON as STATIC attribute (not batched)
            .Attr<int32_t>("granularity")
            .Attr<bool>("discrete")
            .Attr<bool>("compute_joint")
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // theta (batched by vmap)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // times (batched by vmap, 2D or 3D)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // rewards (batched by vmap, 2D or 3D)
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()  // result (2D or 3D)
            .To(ffi_handlers::ComputePmfMultivariateFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateComputeSojournTimesHandler() {
    // Create a static function pointer using the pattern from XLA_FFI_DEFINE_HANDLER
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")  // JSON as STATIC attribute (not batched)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // theta (batched by vmap)
            .Arg<xla::ffi::Buffer<xla::ffi::S32>>()    // indices (int32, batched by vmap)
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()    // result (sojourn times)
            .To(ffi_handlers::ComputeSojournTimesFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateBackwardProbabilitiesHandler() {
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // theta
            .Arg<xla::ffi::Buffer<xla::ffi::S32>>()    // target_vertices
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()    // backward_probs
            .To(ffi_handlers::BackwardProbabilitiesFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateSamplePathConditionedHandler() {
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")
            .Attr<int32_t>("max_length")
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // theta
            .Arg<xla::ffi::Buffer<xla::ffi::S32>>()    // target_vertex
            .Arg<xla::ffi::Buffer<xla::ffi::S32>>()    // seed
            .Ret<xla::ffi::Buffer<xla::ffi::S32>>()    // vertex_indices
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()    // entry_times
            .To(ffi_handlers::SamplePathConditionedFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateDaisyChainJointProbsHandler() {
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")  // graph + _daisy_chain metadata (STATIC)
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // theta (n_epochs * param_length,) - BATCHED
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()    // initial_ipv (n_ipv,) - BATCHED
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()    // result (n_t_vertices,)
            .To(ffi_handlers::DaisyChainJointProbsFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

XLA_FFI_Handler* CreateDaisyChainSojournHandler() {
    static constexpr XLA_FFI_Handler* handler = +[](XLA_FFI_CallFrame* call_frame) {
        static auto* bound_handler = xla::ffi::Ffi::Bind()
            .Attr<std::string_view>("structure_json")          // JSP graph + _daisy_chain (+ sojourn fields) STATIC
            .Attr<std::string_view>("sojourn_structure_json")  // no-trapping sojourn graph STATIC
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()            // theta (n_epochs * param_length,) - BATCHED
            .Arg<xla::ffi::Buffer<xla::ffi::F64>>()            // initial_ipv (n_ipv,) - BATCHED
            .Ret<xla::ffi::Buffer<xla::ffi::F64>>()            // result (n_t_vertices,)
            .To(ffi_handlers::DaisyChainSojournFfiImpl)
            .release();
        return bound_handler->Call(call_frame);
    };
    return handler;
}

// ---- Model-memory control (ticket T11; phasic.configure /
// phasic.clear_model_memory / phasic.model_memory_info) ----

size_t model_memory_capacity() {
    return ffi_handlers::model_memory_capacity_now();
}

void set_model_memory_capacity(size_t capacity) {
    if (capacity < 1) {
        throw std::invalid_argument("model memory cache size must be >= 1");
    }
    {
        std::lock_guard<std::mutex> lock(ffi_handlers::g_capacity_mutex);
        ffi_handlers::g_capacity_error.clear();
        ffi_handlers::g_model_capacity.store(capacity, std::memory_order_relaxed);
    }
    // Shrink now: models beyond the new capacity leave the list, and each
    // thread drops their builders on its next call.
    ffi_handlers::ModelLru& L = ffi_handlers::model_lru();
    std::lock_guard<std::mutex> lock(L.mutex);
    bool evicted = false;
    while (L.last_used.size() > capacity) {
        auto victim = std::min_element(
            L.last_used.begin(), L.last_used.end(),
            [](const auto& a, const auto& b) { return a.second < b.second; });
        L.last_used.erase(victim);
        evicted = true;
    }
    if (evicted) ffi_handlers::g_lru_generation.fetch_add(1, std::memory_order_relaxed);
}

void clear_model_memory() {
    {
        ffi_handlers::ModelLru& L = ffi_handlers::model_lru();
        std::lock_guard<std::mutex> lock(L.mutex);
        L.last_used.clear();
    }
    ffi_handlers::g_lru_generation.fetch_add(1, std::memory_order_relaxed);
    model_memory::request_clear();
    {
        std::lock_guard<std::mutex> lock(ffi_handlers::daisy_chain_meta_init_mutex);
        ffi_handlers::daisy_chain_meta_cache.clear();
    }
    // The calling thread drops its builders now (destroying them); every
    // other thread on its next call.
    ffi_handlers::prune_thread_builders();
    ffi_handlers::sweep_thread_ffi_slots();
    model_memory::sweep_thread_persistent_graphs();
#ifdef PHASIC_HAVE_OPENMP
    // Make every OpenMP pool thread sweep now: their per-thread graphs are
    // most of the memory, and an idle worker would otherwise keep them
    // until a later batched call. Only graphs of destroyed builders go.
    // Pool threads can hold builders of their own (SamplePathConditioned
    // caches one per worker): all drop theirs first, then all sweep.
    #pragma omp parallel
    {
        ffi_handlers::prune_thread_builders();
        #pragma omp barrier
        ffi_handlers::sweep_thread_ffi_slots();
        model_memory::sweep_thread_persistent_graphs();
    }
#endif
}

ModelMemoryInfo model_memory_info() {
    ModelMemoryInfo info;
    info.capacity = model_memory_capacity();
    {
        ffi_handlers::ModelLru& L = ffi_handlers::model_lru();
        std::lock_guard<std::mutex> lock(L.mutex);
        info.models = L.last_used.size();
    }
    info.live_builders = model_memory::live_builder_count();
    info.cached_graphs = model_memory::cached_graph_count();
    return info;
}

} // namespace parameterized
} // namespace phasic

// IMPORTANT: Do NOT register FFI handlers as global symbols!
// The XLA_FFI_DEFINE_HANDLER_SYMBOL macro creates static global objects that get
// constructed during library load, BEFORE JAX is initialized. This corrupts XLA's
// FFI registry and causes bus errors when JAX tries to allocate memory.
//
// Instead, FFI handlers should be registered explicitly from Python after JAX is
// fully initialized, using jax.extend.ffi.register_ffi_target().
//
// If you need auto-registration, move these to a separate shared library that's
// only loaded after JAX initialization.

// // DISABLED - causes memory corruption when library loads before JAX init
// XLA_FFI_DEFINE_HANDLER_SYMBOL(
//     PtdComputePmf, phasic::parameterized::ffi_handlers::ComputePmfFfiImpl,
//     xla::ffi::Ffi::Bind()
//         .Arg<xla::ffi::Buffer<xla::ffi::U8>>()   // structure_json
//         .Attr<int32_t>("granularity")
//         .Attr<bool>("discrete")
//         .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // theta
//         .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // times
//         .Ret<xla::ffi::Buffer<xla::ffi::F64>>()  // result
// );
//
// XLA_FFI_DEFINE_HANDLER_SYMBOL(
//     PtdComputePmfAndMoments, phasic::parameterized::ffi_handlers::ComputePmfAndMomentsFfiImpl,
//     xla::ffi::Ffi::Bind()
//         .Arg<xla::ffi::Buffer<xla::ffi::U8>>()   // structure_json
//         .Attr<int32_t>("granularity")
//         .Attr<bool>("discrete")
//         .Attr<int32_t>("nr_moments")
//         .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // theta
//         .Arg<xla::ffi::Buffer<xla::ffi::F64>>()  // times
//         .Ret<xla::ffi::Buffer<xla::ffi::F64>>()  // pmf_result
//         .Ret<xla::ffi::Buffer<xla::ffi::F64>>()  // moments_result
// );
