#include <pybind11/iostream.h>
#include <pybind11/pybind11.h>
#include <pybind11/stl.h>
#include <pybind11/operators.h>
#include <pybind11/eigen.h>
#include <pybind11/numpy.h>
#include <pybind11/functional.h>

// FIXME: Had to:
// cd ~/miniconda3/envs/phasetype/include
// ln -s eigen3/Eigen
// #include <eigen3/Eigen/Core>
#include <Eigen/Core>

#include "phasiccpp.h"
#include "parameterized/graph_builder.hpp"

// Include C API for hash functions and logging
extern "C" {
#include "../../api/c/phasic_hash.h"
#include "../../src/c/phasic_log.h"
}

// Only include FFI headers if XLA FFI is available
#ifdef HAVE_XLA_FFI
#include "parameterized/graph_builder_ffi.hpp"

// No static symbols needed - we'll create handlers on-demand via functions
#endif

#include <deque>
#include <memory>
#include <sstream>
#include <stdexcept>
#include <vector>
#include <fstream>
#include <cstdlib>

// Platform-specific dynamic library loading headers
#ifdef _WIN32
    #include <windows.h>
    // Windows uses _popen and _pclose instead of popen and pclose
    #define popen _popen
    #define pclose _pclose
#else
    #include <dlfcn.h>
#endif

namespace py = pybind11;

// Refactor phase 0d (decision D19): load_cpp_builder is disabled until phase 12
// (OI-089, OI-116). The same text is _LOAD_CPP_BUILDER_DISABLED in
// src/phasic/__init__.py; tests/pytest/test_load_cpp_builder_disabled.py checks
// that the two are equal.
static const char* const kLoadCppBuilderDisabled =
    "load_cpp_builder is disabled until refactor phase 12 (user C++ models, OI-089): it loaded a library from a predictable /tmp path and passed graph structs between two compiled copies of phasic, which can corrupt memory. For C++ models use Graph.pmf_from_cpp(cpp_file), which compiles and evaluates the model inside its own library.";
using std::deque;
using std::vector;
using std::tuple;
using std::deque;
using std::endl;


///////////////////////////////////////////////////////
// Jax interface
#include <cstdint>
#include <cstring>
#include <vector>
#include <cmath>
#include <thread>
#include <mutex>
#include <cassert>
#include <iostream>
#include <iomanip>


///////////////////////////////////////////////////////

using namespace pybind11::literals; // to bring in the `_a` literal

static void set_c_seed() {
  py::object random = py::module_::import("random");//.attr("randint");
  py::object obj = random.attr("randint")(0, 1000000);
  unsigned int i = (unsigned int) obj.cast<int>();
  srand(i);
  // py::print(i);
}


// (the recursive `int fac` overflowed from 13!; replaced by
// phasic_factorial in phasiccpp.h -- refactor phase 0c, OI-088, D-1 (a))


template<pybind11::return_value_policy Policy = pybind11::return_value_policy::reference_internal, typename Iterator, typename Sentinel, typename ValueType = typename pybind11::detail::iterator_access<Iterator>::result_type, typename ...Extra>
pybind11::typing::Iterator<ValueType> make_iterator(Iterator first, Sentinel last, Extra&&... extra);

/* Bind MatrixXd (or some other Eigen type) to Python */
// typedef Eigen::MatrixXd Matrix;
typedef Eigen::MatrixXd dMatrix;

typedef dMatrix::Scalar dScalar;
//  constexpr bool rowMajor = dMatrix::Flags & Eigen::RowMajorBit;

/* Bind MatrixXd (or some other Eigen type) to Python */
// typedef Eigen::MatrixXd Matrix;
typedef Eigen::MatrixXi iMatrix;

typedef iMatrix::Scalar iScalar;
constexpr bool rowMajor = iMatrix::Flags & Eigen::RowMajorBit;


struct matrix_representation {
    iMatrix states;
    dMatrix SIM;
    std::vector<double> IPV;
    std::vector<int> indices;
};


matrix_representation* _graph_as_matrix(phasic::Graph graph) {

    ::ptd_phase_type_distribution *dist = ::ptd_graph_as_phase_type_distribution(graph.c_graph());

    int nr_vertices = graph.vertices_length();

    int rows = dist->length;
    int cols = dist->length;
    dMatrix SIM = dMatrix(rows, cols);
    std::vector<double> IPV(dist->length);

    for (size_t i = 0; i < dist->length; ++i) {
        IPV[i] = dist->initial_probability_vector[i];

        for (size_t j = 0; j < dist->length; ++j) {
            SIM(i, j) = dist->sub_intensity_matrix[i][j];
        }
    }

    size_t state_length = graph.state_length();

    rows = dist->length;
    cols = state_length;
    iMatrix states = iMatrix(rows, cols);
    for (size_t i = 0; i < dist->length; i++) {      
        for (size_t j = 0; j < state_length; j++) {
            states(i, j) = dist->vertices[i]->state[j];
        }
    }

    std::vector<int> indices(dist->length);
    for (size_t i = 0; i < dist->length; i++) {
        indices[i] = dist->vertices[i]->index + 1;
    }

    struct matrix_representation *matrix_rep = new matrix_representation();
    matrix_rep->states = states;
    matrix_rep->SIM = SIM;
    matrix_rep->IPV = IPV;
    matrix_rep->indices = indices;

    ::ptd_phase_type_distribution_destroy(dist);
    return matrix_rep;
}


class MatrixRepresentation {
    private:

    public:
        iMatrix states;
        dMatrix sim;
        std::vector<double> ipv;
        std::vector<int> indices;

        MatrixRepresentation(phasic::Graph graph) {
            struct matrix_representation *rep = _graph_as_matrix(graph);
            this->states = rep->states;
            this->sim = rep->SIM;
            this->ipv = rep->IPV;
            this->indices = rep->indices;
            delete rep;  // Clean up the allocated memory
        }

        // // pybind11 factory function
        // static MatrixRepresentation init_factory(phasic::Graph graph) {
        //     return MatrixRepresentation(graph);
        // }

        ~MatrixRepresentation() {
        }
};


iMatrix _states(phasic::Graph &graph) {

      std::vector<phasic::Vertex> ver = graph.vertices();

      int rows = ver.size();
      int cols = graph.state_length();
      iMatrix states = iMatrix(rows, cols);

      for (size_t i = 0; i < ver.size(); i++) {
          for (size_t j = 0; j < graph.state_length(); j++) {
              states(i, j) = ver[i].state()[j];
          }
      }

      return states;
  }

  


// Utility function for use in both moments dph_expectation and dph_variance lambda functions
std::vector<double> _moments(phasic::Graph &graph, int power, const std::vector<double> &rewards = vector<double>()) {

      if (!rewards.empty() && (int) rewards.size() != (int) graph.c_graph()->vertices_length) {
          char message[1024];

          snprintf(
                  message,
                  1024,
                  "Failed: Rewards must match the number of vertices. Expected %i, got %i",
                  (int) graph.c_graph()->vertices_length,
                  (int) rewards.size()
          );

          throw std::runtime_error(
                  message
          );
      }

      if (power <= 0) {
          char message[1024];

          snprintf(
                  message,
                  1024,
                  "Failed: power must be a strictly positive integer. Got %i",
                  power
          );

          throw std::runtime_error(
                  message
          );
      }

      std::vector<double> res(power);
      std::vector<double> rewards2 = graph.expected_waiting_time(rewards);
      std::vector<double> rewards3(rewards2.size());
      res[0] = rewards2[0];

      std::vector<double> rw = rewards;

      // if (!rewards.empty()) {
      //     rw = as<std::vector<double> >(rewards);
      // }

      for (int i = 1; i < power; i++) {
          if (!rewards.empty()) {
              for (int j = 0; j < (int) rewards2.size(); j++) {
                  rewards3[j] = rewards2[j] * rw[j];
              }
          } else {
              rewards3 = rewards2;
          }

          rewards2 = graph.expected_waiting_time(rewards3);
          res[i] = phasic_factorial(i + 1) * rewards2[0];
      }

      return res;

  }
  


double _expectation(
  phasic::Graph &graph, 
  const std::vector<double> &rewards = vector<double>()) {

  return _moments(graph, 1, rewards)[0];
}



double _variance(
  phasic::Graph &graph, 
  const std::vector<double> &rewards = vector<double>()) {

    std::vector<double> exp = graph.expected_waiting_time(rewards);
    std::vector<double> second;

    if (rewards.empty()) {
        second = graph.expected_waiting_time(exp);
    } else {
        std::vector<double> new_rewards(exp.size());
        std::vector<double> rw = rewards;

        for (int i = 0; i < (int) exp.size(); i++) {
            new_rewards[i] = exp[i] * rw[i];
        }

        second = graph.expected_waiting_time(new_rewards);
    }

    return (2 * second[0] - exp[0] * exp[0]);    

}

double _covariance(phasic::Graph &graph, 
  const std::vector<double> &rewards1 = vector<double>(),
  const std::vector<double> &rewards2 = vector<double>()) {

    std::vector<double> exp1 = graph.expected_waiting_time(rewards1);
    std::vector<double> exp2 = graph.expected_waiting_time(rewards2);


    std::vector<double> new_rewards(exp1.size());


    for (int i = 0; i < exp1.size(); i++) {
      new_rewards[i] = exp1[i] * rewards2[i];
    }

    std::vector<double> second1 = graph.expected_waiting_time(new_rewards);


    for (int i = 0; i < exp1.size(); i++) {
        new_rewards[i] = exp2[i] * rewards1[i];
    }

    std::vector<double> second2 = graph.expected_waiting_time(new_rewards);

    return (second1[0] + second2[0] - exp1[0] * exp2[0]);    

}

// Native discrete graphs (was_dph == false): the row sums ARE the model
// (the remainder is the stay probability), so an invalid row raises before
// any elimination read-out. Graphs from discretize()/joint_prob_graph
// (was_dph == true) may hold un-normalised rows the elimination does not
// depend on, and are not validated here (bug4-discrete-rowsum-plan.md §2.3).
static void _validate_native_dph(phasic::Graph &graph) {
    struct ptd_graph *g = graph.c_graph();
    if (!g->was_dph && ptd_dph_validate_row_sums(g) != 0) {
        PTD_THROW_AND_CLEAR();
    }
}

double _expectation_discrete(
  phasic::Graph &graph, 
  const std::vector<double> &rewards = vector<double>()) {
    _validate_native_dph(graph);
    return _moments(graph, 1, rewards)[0];
}

double _variance_discrete(
  phasic::Graph &graph, 
  const std::vector<double> &rewards = vector<double>()) {
    _validate_native_dph(graph);

    if (!rewards.empty() && (int) rewards.size() != (int) graph.c_graph()->vertices_length) {
      char message[1024];

      snprintf(
              message,
              1024,
              "Failed: Rewards must match the number of vertices. Expected %i, got %i",
              (int) graph.c_graph()->vertices_length,
              (int) rewards.size()
      );

      throw std::runtime_error(
              message
      );
  }
  if (rewards.empty()) {
      std::vector<double> m = _moments(graph, 2);

      // DPH variance from the continuous waiting-time moments. The continuous
      // 2nd moment overcounts by E[N] (U=(I-P)^-1 commutes with P), so the
      // discrete raw 2nd moment is m[1]-m[0], and Var[N] = E[N^2]-E[N]^2
      // = m[1] - m[0] - m[0]*m[0]. (The rewards branch below already does this.)
      return m[1] - m[0] - m[0] * m[0];
  } else {
      // std::vector<double> rw = as<std::vector<double> >(rewards);
      std::vector<double> sq_rewards(rewards.size());

      for (int i = 0; i < (int)rewards.size(); i++) {
          sq_rewards[i] = rewards[i] * rewards[i];
      }

      std::vector<double> momentsr = _moments(graph, 2, rewards);
      std::vector<double> momentsrr = _moments(graph, 1, sq_rewards);

      return momentsr[1] - momentsr[0] * momentsr[0] - momentsrr[0];
    }

}

double _covariance_discrete(phasic::Graph &graph, 
  const std::vector<double> &rewards1 = vector<double>(),
  const std::vector<double> &rewards2 = vector<double>()) {
    _validate_native_dph(graph);

    std::vector<double> rw1(rewards1);
    std::vector<double> rw2(rewards2);
    std::vector<double> sq_rewards(rw1.size());

    for (int i = 0; i < (int)rw1.size(); i++) {
        sq_rewards[i] = rw1[i] * rw2[i];
    }

    std::vector<double> rw1to2(rw1.size());
    std::vector<double> rw2to1(rw2.size());
    std::vector<double> exp1 = graph.expected_waiting_time(rewards1);
    std::vector<double> exp2 = graph.expected_waiting_time(rewards2);

    for (int i = 0; i < (int)rw1.size(); i++) {
        rw1to2[i] = exp1[i] * rw2[i];
        rw2to1[i] = exp2[i] * rw1[i];
    }

    return graph.expected_waiting_time(rw1to2)[0] +
              _moments(graph, 1, sq_rewards)[0] - 
              _moments(graph, 1, rewards1)[0] *
              _moments(graph, 1, rewards2)[0];

}



  phasic::Graph build_state_space_callback_tuples(    
      // const std::function< std::vector<const std::tuple<const py::array_t<int>, long double> > (const py::array_t<int> &state)> &callback) { 
      const std::function<std::vector<py::object> (const py::array_t<int> &state)> &callback) { 

      // Owned by a unique_ptr and moved out at the end (OI-178): `new` plus
      // `return *graph` copied the Graph, the copy shared the reference-counted
      // rf_graph, and the heap object was never deleted, so every graph built
      // from a callback (and every partial graph on an exception) leaked.
      std::unique_ptr<phasic::Graph> graph;

      // IPV from callback with no state argument
      std::vector<py::object> children = callback(py::array_t<int>());

      for (const auto child : children) {

        std::tuple<py::array_t<int>, long double> tup = child.cast<std::tuple<py::array_t<int>, long double> >();

        py::array_t<int> a = std::get<0>(tup);
        py::buffer_info buf = a.request();
        if (buf.ndim != 1)
          throw std::runtime_error("Number of dimensions must be one");
        int *ptr = static_cast<int *>(buf.ptr);
        std::vector<int> child_state(ptr, ptr + buf.shape[0]);

        long double weight = std::get<1>(tup);

        if (!graph) {
          graph.reset(new phasic::Graph(child_state.size()));
        }
        phasic::Vertex child_vertex = graph->find_or_create_vertex(child_state);
        graph->starting_vertex().add_edge(child_vertex, weight);
      }

        if (!graph)
          throw std::runtime_error(
              "the state-space callback returned no starting states (called with an empty state)");

        int index = 1;
        while (index < graph->vertices_length()) {

          phasic::Vertex this_vertex = graph->vertex_at(index);

          auto a = new std::vector<int>(graph->vertex_at(index).state());
          auto capsule = py::capsule(a, [](void *a) { delete reinterpret_cast<std::vector<int>*>(a); });
          py::array_t<int> this_state = py::array(a->size(), a->data(), capsule);

          std::vector<py::object> children = callback(this_state);

          for (auto child : children) {

            std::tuple<py::array_t<int>, long double> tup = child.cast<std::tuple<py::array_t<int>, long double> >();
            py::array_t<int> a = std::get<0>(tup);
            py::buffer_info buf = a.request();
            if (buf.ndim != 1)
              throw std::runtime_error("Number of dimensions must be one");
            int *ptr = static_cast<int *>(buf.ptr);
            std::vector<int> child_state(ptr, ptr + buf.shape[0]);
            long double weight = std::get<1>(tup);

            phasic::Vertex child_vertex = graph->find_or_create_vertex(child_state);
            // if (child.size() == 3) {
            //   std::vector<double> edge_params = child[2].cast<std::vector<double> >();
            //   this_vertex.add_edge_parameterized(child_vertex, weight, edge_params);
            // } else {
              this_vertex.add_edge(child_vertex, weight);
            // }
          }
          ++index;
        }
      return std::move(*graph);
  }

  // Parameterized version: callback returns tuples of (state, weight, edge_state)
  phasic::Graph build_state_space_callback_tuples_parameterized(
      const std::function<std::vector<py::object> (const py::array_t<int> &state)> &callback,
      py::object param_length_obj = py::none()) {

      // Owned by a unique_ptr and moved out at the end (OI-178): `new` plus
      // `return *graph` copied the Graph, the copy shared the reference-counted
      // rf_graph, and the heap object was never deleted, so every graph built
      // from a callback (and every partial graph on an exception) leaked.
      std::unique_ptr<phasic::Graph> graph;
      size_t explicit_param_length = 0;
      bool has_explicit_param_length = false;

      // Extract param_length if provided
      if (!param_length_obj.is_none()) {
          explicit_param_length = param_length_obj.cast<size_t>();
          has_explicit_param_length = true;
      }

      // IPV from callback with no state argument
      std::vector<py::object> children = callback(py::array_t<int>());

      for (const auto child : children) {

        std::tuple<py::array_t<int>, long double, std::vector<double>> tup =
            child.cast<std::tuple<py::array_t<int>, long double, std::vector<double>> >();

        py::array_t<int> a = std::get<0>(tup);
        py::buffer_info buf = a.request();
        if (buf.ndim != 1)
          throw std::runtime_error("Number of dimensions must be one");
        int *ptr = static_cast<int *>(buf.ptr);
        std::vector<int> child_state(ptr, ptr + buf.shape[0]);

        long double weight = std::get<1>(tup);
        std::vector<double> edge_state = std::get<2>(tup);

        if (!graph) {
          graph.reset(new phasic::Graph(child_state.size()));

          // Set explicit param_length if provided (before adding any edges)
          if (has_explicit_param_length) {
              graph->set_param_length(explicit_param_length);
          }
        }
        phasic::Vertex child_vertex = graph->find_or_create_vertex(child_state);

        // Starting edges: use add_edge() if coefficients empty, add_edge_parameterized() otherwise
        if (edge_state.empty()) {
            graph->starting_vertex().add_edge(child_vertex, weight);
        } else {
            graph->starting_vertex().add_edge_parameterized(child_vertex, weight, edge_state);
        }
      }

        if (!graph)
          throw std::runtime_error(
              "the state-space callback returned no starting states (called with an empty state)");

        int index = 1;
        while (index < graph->vertices_length()) {

          phasic::Vertex this_vertex = graph->vertex_at(index);

          auto a = new std::vector<int>(graph->vertex_at(index).state());
          auto capsule = py::capsule(a, [](void *a) { delete reinterpret_cast<std::vector<int>*>(a); });
          py::array_t<int> this_state = py::array(a->size(), a->data(), capsule);

          std::vector<py::object> children = callback(this_state);

          for (auto child : children) {

            std::tuple<py::array_t<int>, long double, std::vector<double>> tup =
                child.cast<std::tuple<py::array_t<int>, long double, std::vector<double>> >();

            py::array_t<int> a = std::get<0>(tup);
            py::buffer_info buf = a.request();
            if (buf.ndim != 1)
              throw std::runtime_error("Number of dimensions must be one");
            int *ptr = static_cast<int *>(buf.ptr);
            std::vector<int> child_state(ptr, ptr + buf.shape[0]);

            long double weight = std::get<1>(tup);
            std::vector<double> edge_state = std::get<2>(tup);

            phasic::Vertex child_vertex = graph->find_or_create_vertex(child_state);

            // Use add_edge() if coefficients empty, add_edge_parameterized() otherwise
            if (edge_state.empty()) {
                this_vertex.add_edge(child_vertex, weight);
            } else {
                this_vertex.add_edge_parameterized(child_vertex, weight, edge_state);
            }
          }
          ++index;
        }
      return std::move(*graph);
  }

  // Extend version: continues visiting vertices starting from current vertices_length()
  void extend_state_space_callback_tuples(
      phasic::Graph *graph,
      const std::function<std::vector<py::object> (const py::array_t<int> &state)> &callback,
      int vertex_index = 1) {

      if (!graph) {
        throw std::runtime_error("Graph pointer is null");
      }

      // Start from current position (don't re-visit already processed vertices)
      int index = vertex_index;
      while (index < graph->vertices_length()) {

        phasic::Vertex this_vertex = graph->vertex_at(index);

        auto a = new std::vector<int>(graph->vertex_at(index).state());
        auto capsule = py::capsule(a, [](void *a) { delete reinterpret_cast<std::vector<int>*>(a); });
        py::array_t<int> this_state = py::array(a->size(), a->data(), capsule);

        std::vector<py::object> children = callback(this_state);

        for (auto child : children) {

          std::tuple<py::array_t<int>, long double> tup = child.cast<std::tuple<py::array_t<int>, long double> >();
          py::array_t<int> a = std::get<0>(tup);
          py::buffer_info buf = a.request();
          if (buf.ndim != 1)
            throw std::runtime_error("Number of dimensions must be one");
          int *ptr = static_cast<int *>(buf.ptr);
          std::vector<int> child_state(ptr, ptr + buf.shape[0]);
          long double weight = std::get<1>(tup);

          phasic::Vertex child_vertex = graph->find_or_create_vertex(child_state);
          this_vertex.add_edge(child_vertex, weight);
        }
        ++index;
      }
  }

  // Parameterized extend version
  void extend_state_space_callback_tuples_parameterized(
      phasic::Graph *graph,
      const std::function<std::vector<py::object> (const py::array_t<int> &state)> &callback,
      int vertex_index = 1) {

      if (!graph) {
        throw std::runtime_error("Graph pointer is null");
      }

      // Start from current position (don't re-visit already processed vertices)
      int index = vertex_index;
      while (index < graph->vertices_length()) {

        phasic::Vertex this_vertex = graph->vertex_at(index);

        auto a = new std::vector<int>(graph->vertex_at(index).state());
        auto capsule = py::capsule(a, [](void *a) { delete reinterpret_cast<std::vector<int>*>(a); });
        py::array_t<int> this_state = py::array(a->size(), a->data(), capsule);

        std::vector<py::object> children = callback(this_state);

        for (auto child : children) {

          // Handle both list [state, [coeffs]] and tuple (state, weight, coeffs) formats
          py::array_t<int> state_array;
          long double weight = 0.0;
          std::vector<double> edge_state;

          if (py::isinstance<py::list>(child)) {
              // List format: [state, [coeffs]]
              py::list child_list = child.cast<py::list>();
              if (child_list.size() != 2) {
                  throw std::runtime_error("List format must be [state, [coeffs]]");
              }
              state_array = child_list[0].cast<py::array_t<int>>();
              edge_state = child_list[1].cast<std::vector<double>>();
          } else if (py::isinstance<py::tuple>(child)) {
              // Tuple format: (state, weight, coeffs)
              std::tuple<py::array_t<int>, long double, std::vector<double>> tup =
                  child.cast<std::tuple<py::array_t<int>, long double, std::vector<double>> >();
              state_array = std::get<0>(tup);
              weight = std::get<1>(tup);
              edge_state = std::get<2>(tup);
          } else {
              throw std::runtime_error("Child must be list [state, [coeffs]] or tuple (state, weight, coeffs)");
          }

          py::buffer_info buf = state_array.request();
          if (buf.ndim != 1)
            throw std::runtime_error("Number of dimensions must be one");
          int *ptr = static_cast<int *>(buf.ptr);
          std::vector<int> child_state(ptr, ptr + buf.shape[0]);

          phasic::Vertex child_vertex = graph->find_or_create_vertex(child_state);

          // Use add_edge() if coefficients empty, add_edge_parameterized() otherwise
          if (edge_state.empty()) {
              this_vertex.add_edge(child_vertex, weight);
          } else {
              this_vertex.add_edge_parameterized(child_vertex, weight, edge_state);
          }
        }
        ++index;
      }
  }

    
  

bool is_number(const py::object& obj) {
    // Leaked on purpose (pybind11's recommendation for cached Python
    // objects): a function-local static py::object would DECREF from its
    // destructor at process exit, after Py_Finalize and without the GIL.
    static py::object& np_number =
        *new py::object(py::module_::import("numpy").attr("number"));
    return py::isinstance<py::float_>(obj) || 
           py::isinstance<py::int_>(obj) ||
           py::isinstance(obj, np_number);
}


// SCC synthetic-graph metadata wrapper. Owns a
// ptd_scc_synthetic_metadata*; the destructor frees the C struct.
// Defined at file scope so it can be referenced from any pybind
// lambda (otherwise lambdas defined before the SCCVertex binding
// block can't see it).
struct SccSyntheticMetadataPy {
    struct ptd_scc_synthetic_metadata *meta;
    SccSyntheticMetadataPy() : meta(nullptr) {}
    ~SccSyntheticMetadataPy() {
        if (meta) ptd_scc_synthetic_metadata_destroy(meta);
    }
    SccSyntheticMetadataPy(const SccSyntheticMetadataPy&) = delete;
    SccSyntheticMetadataPy& operator=(const SccSyntheticMetadataPy&) = delete;
};


PYBIND11_MODULE(phasic_pybind, m) {

  ///////////////////////////////////////////////////////
  // for jax interface
  m.def("jax_graph_method_pmf", []() {}); // No-op: only used for symbol registration

  ///////////////////////////////////////////////////////


  m.doc() = "These are the docs";

  py::class_<iMatrix>(m, "iMatrix", py::buffer_protocol())

    .def(py::init([](py::buffer b) {
        typedef Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic> Strides;

        /* Request a buffer descriptor from Python */
        py::buffer_info info = b.request();

        /* Some basic validation checks ... */
        if (info.format != py::format_descriptor<iScalar>::format())
            throw std::runtime_error("Incompatible format: expected a double array!");

        if (info.ndim != 2)
            throw std::runtime_error("Incompatible buffer dimension!");

        auto strides = Strides(
            info.strides[rowMajor ? 0 : 1] / (py::ssize_t)sizeof(iScalar),
            info.strides[rowMajor ? 1 : 0] / (py::ssize_t)sizeof(iScalar));

        auto map = Eigen::Map<iMatrix, 0, Strides>(
            static_cast<iScalar *>(info.ptr), info.shape[0], info.shape[1], strides);

        return iMatrix(map);
    }))

    .def_buffer([](iMatrix &m) -> py::buffer_info {
    return py::buffer_info(
        m.data(),                                /* Pointer to buffer */
        sizeof(iScalar),                          /* Size of one scalar */
        py::format_descriptor<iScalar>::format(), /* Python struct-style format descriptor */
        2,                                       /* Number of dimensions */
        { m.rows(), m.cols() },                  /* Buffer dimensions */
        { sizeof(iScalar) * (rowMajor ? m.cols() : 1),
          sizeof(iScalar) * (rowMajor ? 1 : m.rows()) }
                                                 /* Strides (in bytes) for each index */
    );
   })
  ;

  py::class_<dMatrix>(m, "dMatrix", py::buffer_protocol())

    .def(py::init([](py::buffer b) {
        typedef Eigen::Stride<Eigen::Dynamic, Eigen::Dynamic> Strides;

        /* Request a buffer descriptor from Python */
        py::buffer_info info = b.request();

        /* Some basic validation checks ... */
        if (info.format != py::format_descriptor<dScalar>::format())
            throw std::runtime_error("Incompatible format: expected a double array!");

        if (info.ndim != 2)
            throw std::runtime_error("Incompatible buffer dimension!");

        auto strides = Strides(
            info.strides[rowMajor ? 0 : 1] / (py::ssize_t)sizeof(dScalar),
            info.strides[rowMajor ? 1 : 0] / (py::ssize_t)sizeof(dScalar));

        auto map = Eigen::Map<dMatrix, 0, Strides>(
            static_cast<dScalar *>(info.ptr), info.shape[0], info.shape[1], strides);

        return dMatrix(map);
    }))

    .def_buffer([](dMatrix &m) -> py::buffer_info {
    return py::buffer_info(
        m.data(),                                /* Pointer to buffer */
        sizeof(dScalar),                          /* Size of one scalar */
        py::format_descriptor<dScalar>::format(), /* Python struct-style format descriptor */
        2,                                       /* Number of dimensions */
        { m.rows(), m.cols() },                  /* Buffer dimensions */
        { sizeof(dScalar) * (rowMajor ? m.cols() : 1),
          sizeof(dScalar) * (rowMajor ? 1 : m.rows()) }
                                                 /* Strides (in bytes) for each index */
    );
   })
  ;

    
  py::class_<MatrixRepresentation>(m, "MatrixRepresentation", R"delim(
      Matrix representation of phase-type distribution
      )delim")
      
    // .def(py::init(&MatrixRepresentation::init_factory))
      
    .def(py::init<const MatrixRepresentation>(), py::arg("graph"), R"delim(
Construct MatrixRepresentation from a Graph object.

Parameters
----------
graph : Graph
    The phase-type graph to convert to matrix representation.
      )delim")

    .def_readwrite("states", &MatrixRepresentation::states, R"delim(
State matrix where each row represents a vertex state.

Returns
-------
ndarray
    Integer matrix of size (n_vertices, state_length).
      )delim")
      
    .def_readwrite("sim", &MatrixRepresentation::sim, R"delim(
Sub-intensity matrix of the phase-type distribution.

Returns
-------
ndarray
    Float matrix of size (n_vertices, n_vertices) representing transition rates.
      )delim")
    .def_readwrite("ipv", &MatrixRepresentation::ipv, R"delim(
Initial probability vector of the phase-type distribution.

Returns
-------
list of float
    Vector of length n_vertices with initial probabilities.
      )delim")
    .def_readwrite("indices", &MatrixRepresentation::indices, R"delim(
Vertex indices mapping matrix rows to graph vertices.

Returns
-------
list of int
    Vector of length n_vertices with 1-indexed vertex numbers.
      )delim")
  ;            

    
  py::class_<phasic::Graph>(m, "Graph")

    .def(py::init<int>(), py::arg("state_length"))


  

    .def(py::init<struct ::ptd_graph* >(), py::arg("ptd_graph"))

    .def(py::init<struct ::ptd_graph*, struct ::ptd_avl_tree* >(), py::arg("ptd_graph"), py::arg("ptd_avl_tree"))
      
    .def(py::init<const phasic::Graph>(), py::arg("o"))

    .def(py::init<struct ::ptd_graph*, struct ::ptd_avl_tree* >(), py::arg("ptd_graph"), py::arg("ptd_avl_tree"))
    
    ///////////////////////////////////////////////////////
    // for jax interface
    .def("pointer", [](phasic::Graph* self) -> uintptr_t {
        return reinterpret_cast<uintptr_t>(self);
    }, R"delim(
Get memory address of the Graph object as an integer.

Used internally for JAX FFI integration.

Returns
-------
int
    Memory address as unsigned integer.
      )delim")
    ///////////////////////////////////////////////////////


    .def(py::init(&build_state_space_callback_tuples),
      py::arg("callback_tuples"))

    .def(py::init(&build_state_space_callback_tuples_parameterized),
      py::arg("callback_tuples_parameterized"),
      py::arg("param_length") = py::none())


    .def("create_vertex", static_cast<phasic::Vertex (phasic::Graph::*)(std::vector<int>)>(&phasic::Graph::create_vertex), py::arg("state"), 
      py::return_value_policy::copy, R"delim(
      
      Warning: the function find_or_create_vertex() should be preferred. 
      This function will *not* update the lookup tree, so find_vertex() will *not* return it.
      Creates a vertex matching `state`. Creates the vertex and adds it to the graph object. 

      Parameters
      ----------
      state : list of int or ndarray
          An integer sequence defining the state represented by the new vertex.

      Returns
      -------
      Vertex
          The newly inserted vertex in the graph.
      )delim")


    .def("find_vertex", static_cast<phasic::Vertex (phasic::Graph::*)(std::vector<int>)>(&phasic::Graph::find_vertex), py::arg("state"), 
      py::return_value_policy::copy, R"delim(
      Finds a vertex matching the `state` parameter.

      Parameters
      ----------
      state : list of int or ndarray
          An integer sequence defining the state represented by the new vertex.

      Returns
      -------
      Vertex
          The found vertex in the graph or None.
      )delim")
      
    .def("vertex_exists", static_cast<bool (phasic::Graph::*)(std::vector<int>)>(&phasic::Graph::vertex_exists), py::arg("state"),
      py::return_value_policy::reference_internal, R"delim(
Check if a vertex with the given state exists in the graph.

Parameters
----------
state : list of int
    Integer sequence defining the state to search for.

Returns
-------
bool
    True if vertex exists, False otherwise.
      )delim")
      
    .def("find_or_create_vertex", static_cast<phasic::Vertex (phasic::Graph::*)(std::vector<int>)>(&phasic::Graph::find_or_create_vertex), py::arg("state"), 
      py::return_value_policy::copy, R"delim(
      Finds a vertex matching the `state` parameter. If no such vertex exists, it creates the vertex and adds it to the graph object instead.

      Parameters
      ----------
      state : list of int or ndarray
          An integer sequence defining the state represented by the new vertex.

      Returns
      -------
      Vertex
          The newly found or inserted vertex in the graph.

      Examples
      --------
      ```
      graph = Graph(4)
      graph.find_or_create_vertex([1,2,1,0])
      ````
      )delim")
      
    .def("focv", static_cast<phasic::Vertex (phasic::Graph::*)(std::vector<int>)>(&phasic::Graph::find_or_create_vertex), py::arg("state"), 
      py::return_value_policy::copy, R"delim(
      Alias for find_or_create_vertex
      )delim")      

    .def("starting_vertex", &phasic::Graph::starting_vertex, 
      py::return_value_policy::copy, R"delim(
      Returns the special starting vertex of the graph. The starting vertex is always added at graph creation and always has index 0.

      Returns
      -------
      Vertex
          The starting vertex.
      )delim")
      
    .def("vertices", &phasic::Graph::vertices_p,
      py::return_value_policy::reference_internal, R"delim(
      Returns all vertices that have been added to the graph from either calling `find_or_create_vertex` or `create_vertex`.
      The first vertex in the list is *always* the starting vertex.

      Returns
      -------
      List
          A list of references to all vertices in the graph.

      Examples
      --------
      graph = Graph(4)
      vertex_a = graph.find_or_create_vertex([1,2,1,0])
      vertex_b = graph.find_or_create_vertex([2,0,1,0])
      graph.vertices()[0] == graph.starting_vertex()
      graph.vertices()[1] == graph.vertex_at(1)
      graph.vertices_length() == 3
      )delim")      

    .def("vertex_at", &phasic::Graph::vertex_at_p, py::arg("index"),
      py::return_value_policy::reference_internal, R"delim(
      Returns a vertex at a particular index. This method is much faster than `Graph.vertices()[i]`.

      Parameters
      ----------
      index : int
          The index of the vertex to find.

      Returns
      -------
      Vertex
          A reference to the vertex at index `index` in the graph.
        )delim")

    .def("vertex_at",[](phasic::Graph &graph, double index) {
      return graph.vertex_at_p((int) index);

    }, py::return_value_policy::reference_internal, R"delim(
Get vertex at given index (float overload).

Parameters
----------
index : float
    Vertex index (will be cast to int).

Returns
-------
Vertex
    The vertex at the given index.
      )delim")

    .def("vertices_length", &phasic::Graph::vertices_length,
      py::return_value_policy::reference_internal, R"delim(
      Returns the number of vertices in the graph. This method is much faster than `len(Graph.vertices())`.

      Returns
      -------
      int
          The number of vertices.
      )delim")

    .def("edges_length", &phasic::Graph::edges_length,
      py::return_value_policy::reference_internal, R"delim(
      Returns the total number of edges in the graph across all vertices.

      Returns
      -------
      int
          The total number of edges.
      )delim")

    .def("parameterized", &phasic::Graph::parameterized,
      py::return_value_policy::reference_internal, R"delim(
      Returns whether the graph is parameterized (has parameterized edges).

      Returns
      -------
      bool
          True if the graph has parameterized edges, False otherwise.
      )delim")

    .def("states", &_states,
      py::return_value_policy::copy, R"delim(
      Returns a matrix where each row is the state of the vertex at that index.

      Returns
      -------
      int
         A matrix of size vertices_length() where the rows match the state of the vertex at that index
      )delim")

    .def("__repr__",
      [](phasic::Graph &g) {
          return "<Graph (" + std::to_string(g.vertices_length()) + " vertices)>";
      }, py::return_value_policy::move,
      R"delim(
String representation of the Graph object.

Returns
-------
str
    String in format "<Graph (N vertices)>".
      )delim")

    .def("param_length",
      [](phasic::Graph &g) {
          return g.c_graph()->param_length;
      }, R"delim(
      Get the parameter length of the graph (number of coefficients per edge).

      Returns 0 if no edges have been added yet, otherwise returns the coefficient
      length set by the first add_edge() call.

      Returns
      -------
      int
          Number of parameters/coefficients per edge
      )delim")

    .def("_has_param_compute_graph_cache",
      [](phasic::Graph &g) {
          return g.c_graph()->parameterized_reward_compute_graph != NULL;
      }, R"delim(
      Test-only introspection: whether the C-level
      parameterized_reward_compute_graph (symbolic elimination cache)
      is currently populated. Used by Stage A0 regression tests to
      verify the cache survives update_weights() calls.

      Not part of the public API; behaviour may change.

      Returns
      -------
      bool
          True if the symbolic elimination cache is populated.
      )delim")

    .def("_save_param_compute_graph",
      [](phasic::Graph &g, const std::string &path) {
          if (g.c_graph()->parameterized_reward_compute_graph == NULL) {
              throw std::runtime_error(
                      "no parameterized_reward_compute_graph to save; "
                      "call expected_waiting_time/etc. first to populate it");
          }
          int rc = ptd_save_parameterized_reward_compute_graph(
                  path.c_str(),
                  g.c_graph()->parameterized_reward_compute_graph,
                  g.c_graph());
          if (rc != 0) {
              throw std::runtime_error(
                      std::string("save failed: ") + (const char *)ptd_err);
          }
      }, R"delim(
      Test-only: save the C-level parameterized_reward_compute_graph
      to a file via ptd_save_parameterized_reward_compute_graph. Stage
      A2 verification only; not part of the public API.
      )delim")

    .def("_load_param_compute_graph",
      [](phasic::Graph &g, const std::string &path) {
          struct ptd_desc_reward_compute_parameterized *loaded =
                  ptd_load_parameterized_reward_compute_graph(
                          path.c_str(), g.c_graph());
          if (loaded == NULL) {
              std::string msg((const char *)ptd_err);
              // Clear ptd_err so subsequent calls (add_edge, etc.)
              // don't misread our error as theirs.
              ptd_err[0] = '\0';
              throw std::runtime_error(
                      std::string("load failed or cache miss: ") + msg);
          }
          // Replace any existing cache.
          if (g.c_graph()->parameterized_reward_compute_graph != NULL) {
              ptd_parameterized_reward_compute_graph_destroy(
                      g.c_graph()->parameterized_reward_compute_graph);
          }
          g.c_graph()->parameterized_reward_compute_graph = loaded;
          // Also clear the concrete reward_compute_graph so the next
          // forward call rebuilds it from the loaded symbolic graph
          // rather than reusing whatever was there before.
          if (g.c_graph()->reward_compute_graph != NULL) {
              free(g.c_graph()->reward_compute_graph->commands);
              free(g.c_graph()->reward_compute_graph);
              g.c_graph()->reward_compute_graph = NULL;
          }
      }, R"delim(
      Test-only: load a saved parameterized_reward_compute_graph from
      a file and install it on this graph. Stage A2 verification only;
      not part of the public API.
      )delim")

    .def("_dump_param_compute_commands",
      [](phasic::Graph &g) {
          // WP-5 experiment helper: dump the symbolic command list
          // as a list of dicts, one per command. Returns enough
          // information to compare command streams across
          // monolithic vs per-SCC eliminations.
          py::list result;
          struct ptd_desc_reward_compute_parameterized *prc =
              g.c_graph()->parameterized_reward_compute_graph;
          if (prc == NULL) {
              return result;
          }
          for (size_t i = 0; i < prc->length; ++i) {
              const struct ptd_comp_graph_parameterized *cmd = &prc->commands[i];
              py::dict d;
              d["i"] = i;
              d["type"] = cmd->type;
              d["from"] = cmd->from;
              d["to"] = cmd->to;
              d["multiplier"] = cmd->multiplier;
              d["fromT_is_null"] = (cmd->fromT == NULL);
              d["toT_is_null"] = (cmd->toT == NULL);
              d["multiplierptr_is_null"] = (cmd->multiplierptr == NULL);
              // Distinguish whether a non-null pointer points into
              // the mem buffer or to a vertex edge weight. We can't
              // give exact addresses across the C/Python boundary,
              // but we can give "is it a known edge weight" by
              // scanning the graph's edges.
              auto classify = [&](double *p) -> std::string {
                  if (p == NULL) return "null";
                  for (size_t v = 0; v < g.c_graph()->vertices_length; ++v) {
                      struct ptd_vertex *vert = g.c_graph()->vertices[v];
                      for (size_t e = 0; e < vert->edges_length; ++e) {
                          if (p == &vert->edges[e]->weight) {
                              return "edge_v" + std::to_string(v)
                                   + "_e" + std::to_string(e);
                          }
                      }
                  }
                  return "mem";
              };
              d["fromT_kind"] = classify(cmd->fromT);
              d["toT_kind"] = classify(cmd->toT);
              d["multiplierptr_kind"] = classify(cmd->multiplierptr);
              result.append(d);
          }
          return result;
      }, R"delim(
      WP-5 experiment helper: dump the parameterised PRC's
      command list as a list of dicts. Each dict has type, from,
      to, multiplier, and pointer-classification info. Used to
      compare monolithic vs per-SCC command streams.
      )delim")

    .def("_save_param_compute_graph_ex",
      [](phasic::Graph &g, const std::string &path,
         std::vector<size_t> external_anchor_offsets) {
          // Test-only WP-3 helper: save the graph's
          // parameterized_reward_compute_graph (already populated by
          // a prior elimination call) as a rev-2 file. The anchor
          // identification here is intentionally indirect — callers
          // pass a list of doubles-offsets into the internal mem
          // chain; we resolve those to live double* and pass them
          // as external_anchors. This avoids exposing raw double*
          // pointers across the C/Python boundary.
          //
          // For the typical WP-3 test path (synthetic graph + its
          // anchors collected via ptd_scc_collect_external_anchors),
          // a higher-level Python helper builds the synthetic graph
          // and passes its placeholder coefficient slots through
          // _save_synthetic_param_compute_graph below.
          (void)g; (void)path; (void)external_anchor_offsets;
          throw std::runtime_error(
                  "_save_param_compute_graph_ex: use "
                  "_save_synthetic_param_compute_graph instead "
                  "(needs the synthetic graph for anchor collection)");
      }, R"delim(
      Test-only stub. Use _save_synthetic_param_compute_graph
      (defined separately on the SCCVertex) for the WP-3 path.
      )delim")

    .def("_save_synthetic_param_compute_graph_ex",
      [](phasic::Graph &g, const std::string &path,
         py::object meta_obj) {
          // Save the graph's parameterized_reward_compute_graph as
          // a rev-2 file, treating placeholder edges (Type A,
          // Type C, and phantom) as EXTERNAL anchors. Used by
          // WP-3 tests on a synthetic graph.
          //
          // Caller passes the SCCSyntheticMetadata so we can
          // identify per-channel placeholder slots; pass None to
          // save without EXTERNAL anchors (only useful for
          // structures that have none, e.g. SCC0 with no
          // upstream-connecting / downstream-connecting).
          if (g.c_graph()->parameterized_reward_compute_graph == NULL) {
              throw std::runtime_error(
                      "no parameterized_reward_compute_graph; call "
                      "expected_waiting_time first");
          }
          const struct ptd_scc_synthetic_metadata *meta_c = nullptr;
          if (!meta_obj.is_none()) {
              const auto& wrap = meta_obj.cast<const SccSyntheticMetadataPy&>();
              meta_c = wrap.meta;
          }
          size_t n_anchors = 0;
          double **anchors = ptd_scc_collect_external_anchors(
                  g.c_graph(), meta_c, &n_anchors);
          if (n_anchors == 0) {
              // No EXTERNAL anchors — just write a rev-1 file.
              int rc = ptd_save_parameterized_reward_compute_graph(
                      path.c_str(),
                      g.c_graph()->parameterized_reward_compute_graph,
                      g.c_graph());
              free(anchors);
              if (rc != 0) {
                  throw std::runtime_error(
                          std::string("save failed: ") + (const char *)ptd_err);
              }
              return n_anchors;
          }
          int rc = ptd_save_parameterized_reward_compute_graph_ex(
                  path.c_str(),
                  g.c_graph()->parameterized_reward_compute_graph,
                  g.c_graph(),
                  (const double *const *)anchors,
                  n_anchors);
          free(anchors);
          if (rc != 0) {
              throw std::runtime_error(
                      std::string("save_ex failed: ") + (const char *)ptd_err);
          }
          return n_anchors;
      }, py::arg("path"), py::arg("meta") = py::none(), R"delim(
      WP-3 test helper: save this synthetic graph's
      parameterized_reward_compute_graph as a rev-2 file with
      EXTERNAL pointers anchoring the placeholder edges. Pass the
      SCCSyntheticMetadata so per-channel anchors can be located;
      pass None to save without EXTERNAL anchors. Returns the
      number of anchors written.
      )delim")

    .def("_load_synthetic_param_compute_graph_ex",
      [](phasic::Graph &g, const std::string &path,
         std::vector<double> external_table) {
          // Load a rev-2 file and install it on this graph,
          // resolving EXTERNAL pointers against external_table.
          //
          // Note: external_table is copied here and held by the
          // returned compute graph for as long as it lives. To
          // satisfy this with a Python-managed std::vector, we
          // allocate a heap copy keyed off the graph identity and
          // leak it for now (test-only helper; real composition
          // path in WP-5 will manage the table lifetime properly).
          double *table_copy = NULL;
          if (!external_table.empty()) {
              table_copy = (double *)malloc(external_table.size() * sizeof(double));
              if (table_copy == NULL) {
                  throw std::runtime_error("oom for external_table copy");
              }
              memcpy(table_copy, external_table.data(),
                     external_table.size() * sizeof(double));
          }
          struct ptd_desc_reward_compute_parameterized *loaded =
                  ptd_load_parameterized_reward_compute_graph_ex(
                          path.c_str(), g.c_graph(),
                          table_copy, external_table.size());
          if (loaded == NULL) {
              std::string msg((const char *)ptd_err);
              ptd_err[0] = '\0';
              free(table_copy);
              throw std::runtime_error(
                      std::string("load_ex failed or cache miss: ") + msg);
          }
          // Replace any existing cache.
          if (g.c_graph()->parameterized_reward_compute_graph != NULL) {
              ptd_parameterized_reward_compute_graph_destroy(
                      g.c_graph()->parameterized_reward_compute_graph);
          }
          g.c_graph()->parameterized_reward_compute_graph = loaded;
          // table_copy is leaked deliberately for this test helper;
          // real WP-5 composer manages the lifetime properly.
          if (g.c_graph()->reward_compute_graph != NULL) {
              free(g.c_graph()->reward_compute_graph->commands);
              free(g.c_graph()->reward_compute_graph);
              g.c_graph()->reward_compute_graph = NULL;
          }
      }, R"delim(
      WP-3 test helper: load a rev-2 file and install it on this
      graph, resolving EXTERNAL pointers against the supplied
      external_table list. table_copy is leaked deliberately; this
      is a test-only helper.
      )delim")

    .def("is_parameterized",
      [](phasic::Graph &g) {
          return g.c_graph()->parameterized;
      }, R"delim(
      Check if this graph uses parameterized edges (param_length > 1).

      Returns
      -------
      bool
          True if param_length > 1, False otherwise
      )delim")

    .def("set_was_dph",
      [](phasic::Graph &g, bool value) {
          // Flag any previously-built compute graphs as invalidated on
          // the false→true transition. ptd_precompute_reward_compute_graph
          // consumes this flag once and clears it so we don't pay an
          // O(n^3) rebuild on every subsequent call.
          if (value && !g.c_graph()->was_dph) {
              g.c_graph()->dph_compute_invalidated = true;
          }
          g.c_graph()->was_dph = value;
      }, py::arg("value"), R"delim(
      Set the was_dph flag to indicate this is a discrete phase-type distribution.

      This is used internally to enable auto-normalization in update_weights().

      Parameters
      ----------
      value : bool
          True if this is a discrete phase-type distribution
      )delim")

    .def("_set_synthetic",
      [](phasic::Graph &g, bool value) {
          g.c_graph()->synthetic = value;
      }, py::arg("value"), R"delim(
      Mark this graph as a synthetic SCC graph (D1-E2 guard).

      Synthetic SCC graphs carry PLACEHOLDER coefficients on their
      Type-A/phantom edges, so the B3 exact-gradient cores decline on
      them (contracting placeholders as real dw/dtheta yields
      plausible-but-wrong Jacobians). ptd_scc_build_synthetic_graph
      sets the marker at creation and ptd_clone_graph propagates it,
      but the marker is NOT serialized -- so a graph reconstructed
      from a serialized synth (phasic.distributed_scc
      .deserialize_scc_synth, the SLURM per-SCC worker path) must
      re-apply it explicitly. That is this setter's only caller.

      Parameters
      ----------
      value : bool
          True if this graph is (a reconstruction of) a synthetic SCC graph
      )delim")

    .def("_discretize",
      [](phasic::Graph &g, std::function<double(const std::vector<int>&)> rate_fn,
         bool skip_existing, bool input_is_discrete, const std::string &weight_mode) {
          phasic::DiscretizeResult r = g.discretize(rate_fn, skip_existing,
                                                    input_is_discrete, weight_mode);
          return py::make_tuple(r.graph, r.rewards);
      }, py::arg("rate"), py::arg("skip_existing") = false,
         py::arg("input_is_discrete") = false, py::arg("weight_mode") = "linear", R"delim(
      Internal: C++ discretize with a per-state rate callback (receives the
      state as a list of ints, returns one float). Returns (graph, rewards).
      Use ``Graph.discretize``.
      )delim")

    .def("_discretize",
      [](phasic::Graph &g, double rate, bool skip_existing, bool input_is_discrete,
         const std::string &weight_mode) {
          phasic::DiscretizeResult r = g.discretize(rate, skip_existing,
                                                    input_is_discrete, weight_mode);
          return py::make_tuple(r.graph, r.rewards);
      }, py::arg("rate"), py::arg("skip_existing") = false,
         py::arg("input_is_discrete") = false, py::arg("weight_mode") = "linear", R"delim(
      Internal: C++ discretize with a fixed rate. Returns (graph, rewards).
      Use ``Graph.discretize``.
      )delim")

    .def_static("_discretize_check_rate", &phasic::Graph::discretize_check_rate,
      py::arg("rate"), R"delim(
      Internal: discretize's fixed-rate check (finite and > 0); ValueError.
      )delim")

    .def("_theta_layout",
      [](phasic::Graph &g, bool plain) {
          py::list out;
          for (const phasic::ParameterSlot &p : g.theta_layout(plain)) {
              py::dict d;
              d["index"] = p.index;
              d["name"] = p.name;
              d["kind"] = p.kind;
              d["epoch"] = p.epoch < 0 ? py::object(py::none()) : py::object(py::int_(p.epoch));
              out.append(d);
          }
          return out;
      }, py::arg("plain") = false, R"delim(
      Internal: the theta layout as a list of dicts (index, name, kind,
      epoch). Use the ``Graph.theta_layout`` property.
      )delim")

    .def("_set_parameter_name", &phasic::Graph::set_parameter_name,
      py::arg("index"), py::arg("name"), R"delim(
      Internal: name slot ``index`` of theta. Use ``Graph.set_parameter_name``.
      )delim")

    .def("_append_theta_block", &phasic::Graph::append_theta_block,
      py::arg("name"), py::arg("kind"), py::arg("count"), py::arg("epoch") = -1, R"delim(
      Internal: record ``count`` slots appended at the end of theta by a
      layout-widening operation.
      )delim")

    .def("_widen_layout", &phasic::Graph::widen_layout,
      py::arg("extra_state_dims") = 0, py::arg("extra_coeff_slots") = 0, R"delim(
      Internal: copy of this graph with a wider state and/or coefficient layout.

      Appends ``extra_state_dims`` zero entries to every vertex state and
      ``extra_coeff_slots`` zero slots to every coefficient-carrying edge.
      Keeps vertex indices, duplicate states (never merged), edge order,
      coefficient-less constant edges, ``is_aux`` and ``was_dph``; resets
      parameterized edge weights to their value at theta = 1 and drops the
      weight formula. Refuses synthetic SCC graphs (ValueError). Use
      ``Graph._rebuild_with_wider_layout``, which also carries the Python
      attributes; the operations (discretize, add_epoch) do the checks.

      Returns
      -------
      Graph
      )delim")

    .def("_is_synthetic",
      [](phasic::Graph &g) -> bool {
          return g.c_graph()->synthetic;
      }, R"delim(
      True if this graph is marked as a synthetic SCC graph (D1-E2 guard).

      Read-only counterpart of ``_set_synthetic``. Used by Python code that
      rebuilds a graph (e.g. layout widening) to refuse synthetic graphs
      instead of silently dropping the marker.

      Returns
      -------
      bool
      )delim")

    .def("get_was_dph",
      [](phasic::Graph &g) {
          return g.c_graph()->was_dph;
      }, R"delim(
      Get the was_dph flag indicating if this is a discrete phase-type distribution.

      Returns
      -------
      bool
          True if this is marked as a discrete phase-type distribution
      )delim")

    .def("set_dyn_ordering",
      [](phasic::Graph &g, bool value) {
          g.c_graph()->use_dyn_ordering = value;
      }, py::arg("value"),
      R"delim(
      Enable or disable dynamic minimum-degree elimination ordering.

      When enabled, graph elimination uses dynamic minimum-degree ordering
      within each SCC, which can dramatically reduce fill-in for graphs with
      heterogeneous vertex degree (e.g., ARG models, island models).

      Parameters
      ----------
      value : bool
          True to enable dynamic ordering, False for default (discovery) ordering
      )delim")

    .def("get_dyn_ordering",
      [](phasic::Graph &g) {
          return g.c_graph()->use_dyn_ordering;
      }, R"delim(
      Get whether dynamic minimum-degree elimination ordering is enabled.

      Returns
      -------
      bool
          True if dynamic ordering is enabled
      )delim")

    .def("set_param_length",
      [](phasic::Graph& self, size_t param_length) {
          self.set_param_length(param_length);
      },
      py::arg("param_length"),
      R"delim(
    Set the number of model parameters before adding edges.

    This allows edges to have more coefficients than the number of model
    parameters (θ). Only the first param_length coefficients will be used
    for computing edge weights.

    Parameters
    ----------
    param_length : int
        Number of model parameters (must be > 0)

    Raises
    ------
    RuntimeError
        If called after edges have been added, or if param_length is 0

    Examples
    --------
    >>> g = Graph(2)
    >>> g.set_param_length(2)  # Model has 2 parameters
    >>> v1 = g.find_or_create_vertex([1, 0])
    >>> g.starting_vertex().add_edge(v1, [c1, c2, c3])  # 3 coefficients OK
    >>> g.update_weights([1.5, 2.0])  # Uses c1*1.5 + c2*2.0, ignores c3
      )delim")

    .def("_set_weight_tape",
      [](phasic::Graph& self, std::vector<int> ops, std::vector<double> consts,
         size_t stack_depth, size_t n_theta, size_t n_coeff) {
          // Install a compiled weight-formula tape on the live graph so the
          // direct update_weights()/pdf() paths evaluate the formula in C.
          // (Internal; driven by Graph.weight_formula in Python.)
          struct ptd_weight_tape *tape = ptd_weight_tape_create(
              ops.empty() ? nullptr : ops.data(), ops.size(),
              consts.empty() ? nullptr : consts.data(), consts.size(),
              stack_depth, n_theta, n_coeff);
          if (tape == nullptr) {
              throw std::runtime_error("failed to allocate weight_formula tape");
          }
          ptd_graph_set_weight_tape(self.c_graph(), tape);
      },
      py::arg("ops"), py::arg("consts"), py::arg("stack_depth"),
      py::arg("n_theta"), py::arg("n_coeff"),
      "Install a compiled weight-formula tape on the live graph (internal).")

    .def("_clear_weight_tape",
      [](phasic::Graph& self) {
          ptd_graph_set_weight_tape(self.c_graph(), nullptr);
      },
      "Clear any installed weight-formula tape on the live graph (internal).")

    .def("update_weights",
      [](phasic::Graph& self, std::vector<double> params, bool log) {
          self.update_weights_parameterized(params, log);
      },
      py::arg("params"),
      py::arg("log") = false,
      R"delim(
    Updates all edge weights using the provided parameter vector.

    For parameterized graphs, computes new edge weights via:
        - If log=False (default): edge.weight = dot(edge.coefficients, params)
                                  = c₁*θ₁ + c₂*θ₂ + ... + cₙ*θₙ
        - If log=True:            edge.weight = exp(sum(log(cᵢ*θᵢ)))
                                  = (c₁*θ₁) * (c₂*θ₂) * ... * (cₙ*θₙ)

    The log=True mode computes products in log-space for numerical stability.
    All (cᵢ*θᵢ) products must be positive when log=True.

    Parameters
    ----------
    params : list of float or ndarray
        Parameter vector θ
    log : bool, optional
        If True, compute weights as products in log-space.
        If False (default), compute as linear combinations.
        Default: False

    Examples
    --------
    # Standard linear combination (default)
    graph = Graph(2)
    v1 = graph.find_or_create_vertex([1, 0])
    v2 = graph.find_or_create_vertex([0, 1])
    v1.add_edge(v2, [2.0, 3.0])  # coefficients

    graph.update_weights([1.0, 2.0])
    print(v1.edges()[0].weight())  # => 2.0*1.0 + 3.0*2.0 = 8.0

    # Product in log-space
    graph.update_weights([1.0, 2.0], log=True)
    print(v1.edges()[0].weight())  # => (2.0*1.0) * (3.0*2.0) = 12.0

    Raises
    ------
    RuntimeError
        If log=True and any (coefficient * parameter) product is non-positive
      )delim")

    .def("update_weights",
        [](phasic::Graph& self, std::vector<double> params, py::function callback) {
            // Wrap Python callback in std::function
            auto cpp_callback = [callback](
                const std::vector<double>& theta,
                const std::vector<double>& coeffs
            ) -> double {
                // Convert to numpy arrays for Python
                py::array_t<double> theta_arr(theta.size(), theta.data());
                py::array_t<double> coeffs_arr(coeffs.size(), coeffs.data());

                // Call Python function
                py::object result = callback(theta_arr, coeffs_arr);
                return result.cast<double>();
            };

            self.update_weights_parameterized(params, cpp_callback);
        },
        py::arg("params"),
        py::arg("callback"),
        R"delim(
    Update edge weights using a custom callback function.

    This method provides maximum flexibility for weight computation by allowing
    you to define custom logic for computing edge weights from parameter and
    coefficient vectors.

    Parameters
    ----------
    params : array-like
        Parameter vector θ (theta)
    callback : callable
        Function with signature callback(theta, coefficients) -> float
        that computes the edge weight from parameter and coefficient vectors.

        The callback receives:
        - theta: numpy array of parameter values (same as params)
        - coefficients: numpy array of edge coefficients

        The callback must return a positive float value for the edge weight.

    Examples
    --------
    # PSMC-style multiplicative weights with NaN skipping
    import numpy as np

    def psmc_weight(theta, coeffs):
        '''Multiply non-NaN (coeff * theta) values'''
        weight = 1.0
        for c, t in zip(coeffs, theta):
            if not np.isnan(c):
                weight *= c * t
        return weight

    g = Graph(1)
    v1 = g.create_vertex([1])
    v2 = g.create_vertex([2])
    v1.add_edge(v2, [1.0, np.nan, 0.5])  # [epoch_rec_prob, unused, coal_rate]

    # Compute: weight = (1.0*0.1) * (0.5*2.0) = 0.1
    g.update_weights([0.1, 999, 2.0], callback=psmc_weight)
    print(v1.edges()[0].weight())  # => 0.1

    # Custom exponential weight function
    def exp_weight(theta, coeffs):
        return np.exp(np.dot(coeffs, theta))

    g.update_weights([1.0, 2.0], callback=exp_weight)

    # Weight with saturation
    def saturating_weight(theta, coeffs):
        linear = np.dot(coeffs, theta)
        return linear / (1.0 + linear)  # Saturates at 1.0

    g.update_weights([1.0, 2.0], callback=saturating_weight)

    Raises
    ------
    RuntimeError
        If callback returns a non-positive weight value
    RuntimeError
        If graph is not parameterized (has constant edges)
    RuntimeError
        If parameter length doesn't match graph expectations

    Notes
    -----
    The callback is called once for each parameterized edge in the graph.
    For performance-critical applications with simple weight computations,
    consider using the built-in log=True/False modes instead.

    See Also
    --------
    update_weights : Built-in linear (log=False) and multiplicative (log=True) modes
      )delim")

    .def("update_ipv",
        [](phasic::Graph& self, std::vector<double> ipv) {
            self.update_ipv(ipv);
        },
        py::arg("ipv"),
        R"delim(
    Set the initial probability vector (IPV) after graph construction.

    Updates only the starting-vertex edge weights. The k-th entry of `ipv` is
    written to the k-th starting-vertex edge in construction order.

    IPV is a property of the model, not an inference parameter — `update_ipv`
    is intended for one-shot user setup or for daisy-chain epoch propagation,
    not for sweeping by SVGD. The symbolic compute graph cache survives this
    call (Stage A0 invariant), so subsequent forward computations
    (`expectation`, `pdf`, `compute_pmf`, ...) reuse the cached elimination.

    Parameters
    ----------
    ipv : array-like
        New IPV edge weights. Length must equal the number of starting-vertex
        edges.

    Raises
    ------
    RuntimeError
        If `ipv` length does not match the number of starting-vertex edges,
        or if any entry is NaN or Inf.
      )delim")

    .def("update_parameterized_weights",
        [](phasic::Graph& self, std::vector<double> params) {
            // Issue deprecation warning
            py::module_ warnings = py::module_::import("warnings");
            py::object DeprecationWarning = py::module_::import("builtins").attr("DeprecationWarning");
            warnings.attr("warn")(
                "update_parameterized_weights() is deprecated. Use update_weights() instead.",
                DeprecationWarning
            );

            // Call the underlying method
            self.update_weights_parameterized(params);
        },
        py::arg("rewards"),
        R"delim(
    DEPRECATED: Use update_weights() instead.

    Updates all parameterized edges of the graph by given scalars. Given a vector of scalars,
    computes a new weight of the parameterized edges in the graph by a simple inner product of
    the edge state vector and the scalar vector.

    Parameters
    ----------
    scalars : list of int or ndarray
        A numeric vector of multiplies for the edge states.

    Examples
    --------
    graph = Graph(4)
    v1 = graph.find_or_create_vertex([1, 2, 1, 0])
    v2 = graph.find_or_create_vertex([2, 0, 1, 0])
    graph.starting_vertex().add_edge(v1, 5)
    v1.add_edge(v2, [5, 2])
    graph.starting_vertex().edges()[0].weight()  # => 5
    v1.edges()[0].weight() # => 0
    graph.update_weights([9, 7])
    graph.starting_vertex().edges()[0].weight() # => 5
    v1.edges()[0].weight() # => 59
      )delim")

    .def("moments", &_moments,
      py::arg("power"), py::arg("rewards")=std::vector<double>(), 
      py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), 
      R"delim(
      Computes the first `power` moments of the phase-type distribution. This function invokes 
      `Graph.expected_waiting_times()` consecutively to find the first moments, given by the `power` argument.

      Parameters
      ----------
      power : int
          The number of moments to compute.
      rewards : list of int or ndarray, optional
          Rewards to apply to the phase-type distribution.

      Returns
      -------
      Array
          Array of the first `power` moments. The first entry is the first moment (mean).

      Examples
      --------
      >>> graph = Graph(4)
      >>> v1 = graph.create_vertex([1,2,3,4])
      >>> v2 = graph.create_vertex([4,0,3,3])
      >>> a = graph.create_vertex([0,0,0,0])
      >>> graph.starting_vertex().add_edge(v1, 1)
      >>> v1.add_edge(v2, 4)
      >>> v2.add_edge(a, 10)
      >>> graph.moments(3)
      (0.350000 0.097500 0.025375)
      >>> graph.moments( 3, [0,2,1,0])
      (0.600 0.160 0.041)
   )delim")
    

    .def("expectation", &_expectation,
      py::arg("rewards")=std::vector<double>(), 
      py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), 
      R"delim(

      Computes the expectation (mean) of the phase-type distribution.

    This function invokes `expected_waiting_times()` and takes the first entry (from starting vertex).

    Parameters
    ----------
    rewards : list of float or ndarray, optional
        Optional rewards, which should be applied to the phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    float
        The expectation of the distribution.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.expectation() # => 0.35
    >>> graph.expectation( [0,2,1,0]) # => 0.6
    >>> ph = MatrixRepresentation(graph)
    >>> # This is a much faster version of
      )delim")      

    .def("variance", &_variance,
        py::arg("rewards")=std::vector<double>(), 
        py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), 
        R"delim(
    Computes the variance of the phase-type distribution.

    This function invokes `expected_waiting_times()` twice to find the first and second moment.

    Parameters
    ----------
    rewards : list of float or ndarray, optional
        Optional rewards, which should be applied to the phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    float
        The variance of the distribution.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.variance() # => 0.0725
    >>> graph.variance( [0,2,1,0]) # => 0.26
    >>> ph = MatrixRepresentation(graph)
    >>> # This is a much faster version of
      )delim")    

      .def("covariance", &_covariance,
        py::arg("rewards1")=std::vector<double>(), 
        py::arg("rewards2")=std::vector<double>(), 
        py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), 
        R"delim(
    Computes the covariance of the phase-type distribution.

    This function invokes `expected_waiting_times()` twice to find the first and second moments for two sets of rewards.

    Parameters
    ----------
    rewards1 : list of float or ndarray
        The first set of rewards, which should be applied to the phase-type distribution. Must have length equal to `vertices_length()`.
    rewards2 : list of float or ndarray
        The second set of rewards, which should be applied to the phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    float
        The covariance of the distribution.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.covariance( [0,2,1,0], [1,0,2,1]) # => 0.15
    >>> ph = MatrixRepresentation(graph)
    >>> # This is a much faster version of
         )delim")   


    .def("covariance_discrete", &_covariance_discrete,
          py::arg("rewards1")=std::vector<double>(), 
          py::arg("rewards2")=std::vector<double>(), 
          py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), 
          R"delim(
    Computes the covariance of the discrete phase-type distribution.

    This function invokes `dph_expected_waiting_times()` twice to find the first and second moments for two sets of rewards.

    Parameters
    ----------
    rewards1 : list of float or ndarray
        The first set of rewards, which should be applied to the discrete phase-type distribution. Must have length equal to `vertices_length()`.
    rewards2 : list of float or ndarray
        The second set of rewards, which should be applied to the discrete phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    float
        The covariance of the distribution.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.covariance_discrete( [0,2,1,0], [1,0,2,1]) # => 0.15
    >>> ph = MatrixRepresentation(graph)
    >>> # This is a much faster version of
         )delim")   
      


    .def("expected_waiting_time", &phasic::Graph::expected_waiting_time, py::arg("rewards")=std::vector<double>(), 
      py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), R"delim(
    Computes the expected waiting time of the phase-type distribution.

    This function computes the expected waiting time for the given rewards.

    Parameters
    ----------
    rewards : list of float or ndarray, optional
        Optional rewards, which should be applied to the phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    list of float or ndarray
        A numeric vector of the expected waiting times.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.expected_waiting_time() # => [0.35, 0.1, 0.05]
    >>> graph.expected_waiting_time([0,2,1,0]) # => [0.6, 0.2, 0.1]
      )delim")

#ifdef PHASIC_B3_VALIDATORS
    .def("_debug_fwdmode_grad", &phasic::Graph::debug_fwdmode_grad,
      py::call_guard<py::gil_scoped_release>(),
      "B3 de-risk: (E[T], forward-mode dE[T]/d(edge weight), central-diff) over the real tape.")
    .def("_debug_reverse_grad", &phasic::Graph::debug_reverse_grad,
      py::call_guard<py::gil_scoped_release>(),
      "B3 Batch-1: (E[T], reverse-mode theta-adjoint dE[T]/d(edge weight)) over the real _off tape.")
    .def("_moment0_grad_theta", &phasic::Graph::moment0_grad_theta,
      py::call_guard<py::gil_scoped_release>(),
      "B3 Batch-2: (E[T], exact d(E[T])/dtheta); empty grad vector => not applicable (FD fallback).")
#endif /* PHASIC_B3_VALIDATORS */
    .def("_moments_grad_theta", &phasic::Graph::moments_grad_theta, py::arg("nr_moments"),
      py::arg("rewards") = std::vector<double>(),
      py::call_guard<py::gil_scoped_release>(),
      "B3 Batch-3: exact moment-vector Jacobian d[m]/dtheta, flat row-major "
      "(nr_moments*param_length); empty => not applicable (FD fallback).")
    .def("_moments_grad_theta_dph", &phasic::Graph::moments_grad_theta_dph,
      py::arg("nr_moments"), py::arg("theta"),
      py::arg("rewards") = std::vector<double>(),
      py::call_guard<py::gil_scoped_release>(),
      "B3 discrete/was_dph: exact discrete moment-vector Jacobian "
      "d[discrete m]/dtheta, flat row-major (nr_moments*param_length); "
      "theta must match the values most recently passed to update_weights(); "
      "empty => not applicable (FD fallback).")
    .def("_moments_grad_theta_log", &phasic::Graph::moments_grad_theta_log,
      py::arg("nr_moments"), py::arg("theta"),
      py::arg("rewards") = std::vector<double>(),
      py::call_guard<py::gil_scoped_release>(),
      "B3 log-weight-mode: exact moment-vector Jacobian d[m]/dtheta for a "
      "continuous weight_mode='log' graph, flat row-major "
      "(nr_moments*param_length); theta must match the values most recently "
      "passed to update_weights(theta, log=True); empty => not applicable "
      "(FD fallback).")
    .def("_moments_grad_theta_formula", &phasic::Graph::moments_grad_theta_formula,
      py::arg("nr_moments"), py::arg("theta"),
      py::arg("rewards") = std::vector<double>(),
      py::call_guard<py::gil_scoped_release>(),
      "Batch B: exact moment-vector Jacobian d[m]/dtheta for a continuous "
      "weight_mode='formula' graph (reverse-mode autodiff over the "
      "weight-formula tape), flat row-major (nr_moments*param_length); "
      "theta must match the values most recently passed to "
      "update_weights(theta); empty => not applicable (FD fallback).")
    .def("_moments_binp_exit", &phasic::Graph::moments_binp_exit,
      py::arg("nr_moments"), py::arg("rewards") = std::vector<double>(),
      py::call_guard<py::gil_scoped_release>(),
      "Batch C: pre-contraction per-tape-input moment adjoint for "
      "weight_mode='callback' -- returns (binp K*ni flat, per-input "
      "coefficient vectors, per-input frozen flags) in tape-input order; "
      "weights must be current (update_weights(theta, callback=fn) "
      "first); empty binp => not applicable (FD fallback).")
    .def("_sojourn_grad_theta_subset", &phasic::Graph::sojourn_grad_theta_subset,
      py::arg("indices"),
      py::arg("skip_condition_gate") = false,
      py::call_guard<py::gil_scoped_release>(),
      "B3 joint-index: exact forward-mode sojourn-vector Jacobian "
      "d[sojourn(indices)]/dtheta for a continuous weight_mode='linear' "
      "graph (native DPH also supported; was_dph excluded), flat row-major "
      "(len(indices)*param_length); empty => not applicable (FD fallback). "
      "skip_condition_gate=True (Batch H, user decision 2026-08-13) skips "
      "ONLY the MPFR conditioning gate; every other decline stays live.")
    .def("expected_sojourn_time", &phasic::Graph::expected_sojourn_time,
      py::arg("indices") = std::vector<size_t>(),
      py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), R"delim(
    Compute expected sojourn time for all states or a subset.

    Computes the expected time spent in each state before absorption,
    starting from the initial state. This is equivalent to calling
    expectation() with unit reward vectors for each state, but much
    faster (10-100x speedup for graphs with 50+ vertices).

    When indices is provided, uses an n×k matrix instead of n×n,
    dramatically reducing memory usage for large graphs.

    Parameters
    ----------
    indices : list of int or ndarray, optional
        Vertex indices to compute sojourn times for. If not provided
        or empty, computes for all vertices.

    Returns
    -------
    list of float
        If indices is empty: Array where result[i] = expected time spent in state i.
        If indices provided: Array where result[i] = expected time spent in state indices[i].

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>>
    >>> # Compute for all vertices
    >>> all_sojourn = graph.expected_sojourn_time()
    >>>
    >>> # Compute for subset (memory-efficient for large graphs)
    >>> subset_sojourn = graph.expected_sojourn_time([1, 2])
    >>> # Memory: O(n×k) vs O(n²) for all vertices
    >>> # For n=183k, k=2k: 2.9 GB vs 268 GB!
      )delim")

    .def("sample",
      [](phasic::Graph &graph, int n, std::vector<double>rewards) {


        if (!rewards.empty() && (int) rewards.size() != (int) graph.c_graph()->vertices_length) {
            char message[1024];

            snprintf(
                    message,
                    1024,
                    "Failed: Rewards must match the number of vertices. Expected %i, got %i",
                    (int) graph.c_graph()->vertices_length,
                    (int) rewards.size()
            );

            throw std::runtime_error(
                    message
            );
        }
        std::vector<double> res(n);

        set_c_seed();

        for (int i = 0; i < n; i++) {
            if (rewards.empty()) {
                res[i] = (double) (graph.random_sample());
            } else {
                res[i] = (double) (graph.random_sample(rewards));
            }
        }

        return res;

      }, py::return_value_policy::move, py::arg("n")=1, py::arg("rewards")=std::vector<double>(), R"delim(
    Samples from the phase-type distribution.

    This function generates samples from the phase-type distribution, optionally using a set of rewards.

    Parameters
    ----------
    n : int, optional
        The number of samples to generate. Default is 1.
    rewards : list of float or ndarray, optional
        Optional rewards, which should be applied to the phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    list of float or ndarray
        A numeric vector of samples.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.sample( 5) # => [0.35, 0.1, 0.05, 0.2, 0.15]
    >>> graph.sample( 5, [0,2,1,0]) # => [0.6, 0.2, 0.1, 0.4, 0.3]
    )delim")


    .def("sample_path",
      [](phasic::Graph &graph, int n) {
        set_c_seed();
        py::list results;

        for (int i = 0; i < n; i++) {
            auto [indices, times] = graph.random_sample_path();

            size_t len = indices.size();
            py::array_t<long> py_indices(len);
            py::array_t<double> py_times(len);

            auto idx_buf = py_indices.mutable_unchecked<1>();
            auto time_buf = py_times.mutable_unchecked<1>();

            for (size_t j = 0; j < len; j++) {
                idx_buf(j) = (long) indices[j];
                time_buf(j) = times[j];
            }

            py::dict path;
            path["vertex_indices"] = py_indices;
            path["entry_times"] = py_times;
            results.append(path);
        }

        if (n == 1) {
            return py::cast<py::object>(results[0]);
        }
        return py::cast<py::object>(results);

      }, py::return_value_policy::move, py::arg("n")=1, R"delim(
    Samples a complete path through the Markov chain.

    Simulates the underlying Markov chain from the starting vertex until
    absorption, recording every vertex visited and the cumulative time
    at which each vertex was entered.

    Parameters
    ----------
    n : int, optional
        The number of paths to sample. Default is 1.

    Returns
    -------
    dict or list of dict
        If n=1, returns a single dict. If n>1, returns a list of dicts.
        Each dict has:
        - 'vertex_indices': numpy array of vertex indices visited
        - 'entry_times': numpy array of cumulative entry times
    )delim")


    .def("backward_probabilities",
      [](phasic::Graph &graph, std::vector<size_t> target_vertices) {
        auto result = graph.backward_probabilities(target_vertices);
        size_t len = result.size();
        py::array_t<double> py_result(len);
        auto buf = py_result.mutable_unchecked<1>();
        for (size_t i = 0; i < len; i++) {
            buf(i) = result[i];
        }
        return py_result;
      }, py::return_value_policy::move, py::arg("target_vertices"), R"delim(
    Compute backward probabilities: P(reach target | start at v) for each vertex.

    Parameters
    ----------
    target_vertices : list of int
        Indices of target terminal vertices.

    Returns
    -------
    numpy array
        Array of length vertices_length() with backward probability for each vertex.
    )delim")


    .def("sample_path_conditioned",
      [](phasic::Graph &graph, std::vector<double> backward_probs, int n) {
        set_c_seed();
        py::list results;

        for (int i = 0; i < n; i++) {
            auto [indices, times] = graph.random_sample_path_conditioned(backward_probs);

            size_t len = indices.size();
            py::array_t<long> py_indices(len);
            py::array_t<double> py_times(len);

            auto idx_buf = py_indices.mutable_unchecked<1>();
            auto time_buf = py_times.mutable_unchecked<1>();

            for (size_t j = 0; j < len; j++) {
                idx_buf(j) = (long) indices[j];
                time_buf(j) = times[j];
            }

            py::dict path;
            path["vertex_indices"] = py_indices;
            path["entry_times"] = py_times;
            results.append(path);
        }

        if (n == 1) {
            return py::cast<py::object>(results[0]);
        }
        return py::cast<py::object>(results);

      }, py::return_value_policy::move, py::arg("backward_probs"), py::arg("n")=1, R"delim(
    Sample path(s) conditioned on reaching a target terminal state.

    Uses guided forward sampling where the next state is chosen proportional
    to edge_weight * backward_prob[next_state], ensuring the path reaches
    the target.

    Parameters
    ----------
    backward_probs : numpy array
        Pre-computed backward probabilities from backward_probabilities().
    n : int, optional
        Number of paths to sample. Default is 1.

    Returns
    -------
    dict or list of dict
        Same format as sample_path().
    )delim")


    .def("sample_discrete",
      [](phasic::Graph &graph, int n, std::vector<double>rewards) {


        if (!rewards.empty() && (int) rewards.size() != (int) graph.c_graph()->vertices_length) {
            char message[1024];

            snprintf(
                    message,
                    1024,
                    "Failed: Rewards must match the number of vertices. Expected %i, got %i",
                    (int) graph.c_graph()->vertices_length,
                    (int) rewards.size()
            );

            throw std::runtime_error(
                    message
            );
        }
        std::vector<double> res(n);

        set_c_seed();

        for (int i = 0; i < n; i++) {
            if (rewards.empty()) {
                res[i] = (double) (graph.dph_random_sample_c(NULL));
            } else {
                res[i] = (double) (graph.dph_random_sample_c(&rewards[0]));
            }
        }

        return res;

      }, py::return_value_policy::move, py::arg("n")=1, py::arg("rewards")=std::vector<double>(), R"delim(
    Samples from the discrete phase-type distribution.

    This function generates samples from the discrete phase-type distribution, optionally using a set of rewards.

    Parameters
    ----------
    n : int, optional
        The number of samples to generate. Default is 1.
    rewards : list of float or ndarray, optional
        Optional rewards, which should be applied to the discrete phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    list of float or ndarray
        A numeric vector of samples.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.sample_discrete( 5) # => [0.35, 0.1, 0.05, 0.2, 0.15]
    >>> graph.sample_discrete( 5, [0,2,1,0]) # => [0.6, 0.2, 0.1, 0.4, 0.3]
    )delim")

    ///////////////////////////////////////////

    .def("sample_multivariate",
      [](phasic::Graph &graph, int n, dMatrix rewards) -> dMatrix  {

        if ((int) rewards.rows() != (int) graph.c_graph()->vertices_length) {
            char message[1024];
    
            snprintf(
                    message,
                    1024,
                    "Failed: Rewards rows must match the number of vertices. Expected %i, got %i",
                    (int) graph.c_graph()->vertices_length,
                    (int) rewards.rows()
            );
    
            throw std::runtime_error(
                    message
            );
        }
    
        double *vrewards = (double *) calloc(rewards.rows() * rewards.cols(), sizeof(double));
    
        size_t index = 0;
    
        for (int i = 0; i < rewards.rows(); i++) {
            for (int j = 0; j < rewards.cols(); j++) {
                vrewards[index] = rewards(i, j);
                index++;
            }
        }
    
        set_c_seed();

        dMatrix mat_res = dMatrix(rewards.cols(), n);
    
        for (int i = 0; i < n; i++) {
            long double *res = ptd_mph_random_sample(graph.c_graph(), vrewards, (size_t) rewards.cols());
    
            for (int j = 0; j < rewards.cols(); j++) {
                mat_res(j, i) = res[j];
            }
    
            free(res);
        }
    
        free(vrewards);
    
        return mat_res;

      }, py::return_value_policy::move, py::arg("n")=1, py::arg("rewards")=std::vector<double>(), R"delim(
    Samples from the multivariate phase-type distribution.

    This function generates samples from the multivariate phase-type distribution, using a set of rewards.

    Note: This is a low-level C++ binding. For the Python API, use Graph.sample() with 2D rewards.
    The Python API uses shape (n_features, n_vertices) which is transposed before calling this method.

    Parameters
    ----------
    n : int, optional
        The number of samples to generate. Default is 1.
    rewards : ndarray
        A matrix of rewards with shape (n_vertices, n_features).
        Each row corresponds to one vertex, each column to one marginal distribution.
        Note: Python API transposes from (n_features, n_vertices) to this format.

    Returns
    -------
    ndarray
        A matrix of samples with shape (n_features, n_samples).

    Examples
    --------
    >>> # Low-level C++ API (not recommended - use Python Graph.sample() instead)
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> # C++ expects (n_vertices=4, n_features=2) shape
    >>> rewards_cpp = np.array([[1,5], [2,6], [3,7], [4,8]])  # 4 vertices × 2 features
    >>> samples = graph.sample_multivariate(5, rewards_cpp)
    >>> # Returns (2, 5) matrix: 2 features × 5 samples
    )delim")

    
    ///////////////////////////////////////////


    .def("sample_multivariate_discrete",
      [](phasic::Graph &graph, int n, dMatrix rewards) -> dMatrix  {

        if ((int) rewards.rows() != (int) graph.c_graph()->vertices_length) {
          char message[1024];
  
          snprintf(
                  message,
                  1024,
                  "Failed: Rewards rows must match the number of vertices. Expected %i, got %i",
                  (int) graph.c_graph()->vertices_length,
                  (int) rewards.rows()
          );
  
          throw std::runtime_error(
                  message
          );
      }

    
    
        double *vrewards = (double *) calloc(rewards.rows() * rewards.cols(), sizeof(double));
    
        size_t index = 0;
    
        for (int i = 0; i < rewards.rows(); i++) {
            for (int j = 0; j < rewards.cols(); j++) {
                vrewards[index] = rewards(i, j);
                index++;
            }
        }
    
        set_c_seed();
    
        dMatrix mat_res = dMatrix(rewards.cols(), n);
    
        for (int i = 0; i < n; i++) {
            long double *res = ptd_mdph_random_sample(graph.c_graph(), vrewards, (size_t) rewards.cols());

            if (res == NULL) {
                free(vrewards);
                PTD_THROW_AND_CLEAR();
            }
    
            for (int j = 0; j < rewards.cols(); j++) {
                mat_res(j, i) = res[j];
            }
    
            free(res);
        }
    
        free(vrewards);
    
        return mat_res;

    }, py::return_value_policy::move, py::arg("n")=1, py::arg("rewards")=std::vector<double>(), R"delim(
    Samples from the multivariate discrete phase-type distribution.

    This function generates samples from the multivariate discrete phase-type distribution, using a set of rewards.

    Note: This is a low-level C++ binding. For the Python API, use Graph.sample_discrete() with 2D rewards.
    The Python API uses shape (n_features, n_vertices) which is transposed before calling this method.

    Parameters
    ----------
    n : int, optional
        The number of samples to generate. Default is 1.
    rewards : ndarray
        A matrix of rewards with shape (n_vertices, n_features).
        Each row corresponds to one vertex, each column to one marginal distribution.
        Note: Python API transposes from (n_features, n_vertices) to this format.

    Returns
    -------
    ndarray
        A matrix of samples with shape (n_features, n_samples).

    Examples
    --------
    >>> # Low-level C++ API (not recommended - use Python Graph.sample_discrete() instead)
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> # C++ expects (n_vertices=4, n_features=2) shape
    >>> rewards_cpp = np.array([[1,5], [2,6], [3,7], [4,8]])  # 4 vertices × 2 features
    >>> samples = graph.sample_multivariate_discrete(5, rewards_cpp)
    >>> # Returns (2, 5) matrix: 2 features × 5 samples
    )delim")








      

      
    .def("random_sample_stop_vertex", &phasic::Graph::random_sample_stop_vertex, py::arg("time"), 
      py::return_value_policy::copy, R"delim(
    Samples a stopping vertex from the phase-type distribution given a stopping time.

    This function generates a sample of the stopping vertex from the phase-type distribution given a stopping time.

    Parameters
    ----------
    time : float
        The stopping time.

    Returns
    -------
    Vertex
        The stopping vertex.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.random_sample_stop_vertex(0.5) # => Vertex at stopping time 0.5
      )delim")
      
    .def("random_sample_discrete_stop_vertex", &phasic::Graph::dph_random_sample_stop_vertex, py::arg("jumps"), 
      py::return_value_policy::copy, R"delim(
    Samples a stopping vertex from the discrete phase-type distribution given a number of jumps.

    This function generates a sample of the stopping vertex from the discrete phase-type distribution given a number of jumps.

    Parameters
    ----------
    jumps : int
        The number of jumps.

    Returns
    -------
    Vertex
        The stopping vertex.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> graph.random_sample_discrete_stop_vertex(3) # => Vertex at 3 jumps
      )delim")
      
    .def("state_length", &phasic::Graph::state_length, 
      py::return_value_policy::copy, R"delim(
    Returns the length of the state vector used to represent and reference a state in the graph.

    This function returns the length of the integer vector used to represent and reference a state in the graph.

    Returns
    -------
    int
        The length of the state vector.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.state_length() # => 4
      )delim")
      
    .def("is_acyclic", &phasic::Graph::is_acyclic,
      py::return_value_policy::copy, R"delim(
    Checks if the graph is acyclic.

    This function checks if the graph is acyclic, meaning it does not contain any cycles.

    Returns
    -------
    bool
        True if the graph is acyclic, False otherwise.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.is_acyclic() # => True or False
      )delim")
      
    .def("validate", &phasic::Graph::validate, R"delim(
    Validates the graph structure.

    This function checks the integrity and consistency of the graph structure.

    Returns
    -------
    None

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.validate()
      )delim")

    .def("scc_decomposition", &phasic::Graph::scc_decomposition, R"delim(
    Compute strongly connected component decomposition.

    Decomposes this graph into SCCs (strongly connected components).
    Returns a condensation graph where each vertex represents an SCC.

    Returns
    -------
    SCCGraph
        SCC decomposition (always a DAG)

    Examples
    --------
    >>> graph = Graph(5)
    >>> # ... build graph ...
    >>> scc_graph = graph.scc_decomposition()
    >>> print(f"Found {scc_graph.n_sccs()} SCCs")
    >>> for scc in scc_graph.sccs_in_topo_order():
    >>>     print(f"SCC {scc.index()}: {scc.size()} vertices")
      )delim")

    .def("reward_transform", static_cast<phasic::Graph (phasic::Graph::*)(std::vector<double>)>(&phasic::Graph::reward_transform), py::arg("rewards"), 
      py::return_value_policy::reference_internal, R"delim(
    Transforms the graph using the given rewards.

    This function transforms the graph by applying the given rewards to the edges.

    Parameters
    ----------
    rewards : list of float or ndarray
        A numeric vector of rewards to be applied to the edges of the graph. Must have length equal to `vertices_length()`.

    Returns
    -------
    Graph
        A graph object with the transformed rewards.

    Examples
    --------
    >>> graph = Graph(4)
    >>> rewards = [1.0, 2.0, 3.0, 4.0]
    >>> transformed_graph = graph.reward_transform(rewards)
      )delim")

    .def("reward_transform_discrete", static_cast<phasic::Graph (phasic::Graph::*)(std::vector<int>)>(&phasic::Graph::dph_reward_transform), py::arg("rewards"), 
      py::return_value_policy::reference_internal, R"delim(
    Transforms the discrete phase-type distribution graph using the given rewards.

    This function transforms the graph by applying the given rewards to the edges in the discrete phase-type distribution.

    Parameters
    ----------
    rewards : list of float or ndarray
        A numeric vector of rewards to be applied to the edges of the graph. Must have length equal to `vertices_length()`.

    Returns
    -------
    Graph
        A graph object with the transformed rewards.

    Examples
    --------
    >>> graph = Graph(4)
    >>> rewards = [1, 2, 3, 4]
    >>> transformed_graph = graph.reward_transform_discrete(rewards)
      )delim")
      
    .def("extend_graph_callback_tuples",
      [](phasic::Graph &self, const std::function<std::vector<py::object> (const py::array_t<int> &state)> &callback, int vertex_index) {
        extend_state_space_callback_tuples(&self, callback, vertex_index);
      },
      py::arg("callback"),
      py::arg("vertex_index") = 1,
      R"delim(
    Extends the graph by continuing to visit unvisited vertices using a callback (non-parameterized).

    This method continues the callback-based graph building process from where it left off,
    visiting all unvisited vertices (including ones manually added since initial construction).

    Parameters
    ----------
    callback : callable
        Callback function that accepts a state array and returns a list of (state, weight) tuples.

    Returns
    -------
    None
        Modifies the graph in place.

    Examples
    --------
    >>> # Build initial graph
    >>> graph = Graph(my_callback)
    >>> # Manually add vertex
    >>> v = graph.find_or_create_vertex([10, 20])
    >>> graph.starting_vertex().add_edge(v, 1.0)
    >>> # Continue with callback
    >>> graph.extend_graph_callback_tuples(my_callback)
      )delim")

    .def("extend_graph_callback_tuples_parameterized",
      [](phasic::Graph &self, const std::function<std::vector<py::object> (const py::array_t<int> &state)> &callback, int vertex_index) {
        extend_state_space_callback_tuples_parameterized(&self, callback, vertex_index);
      },
      py::arg("callback"),
      py::arg("vertex_index") = 1,
      R"delim(
    Extends the graph by continuing to visit unvisited vertices using a callback (parameterized).

    This method continues the callback-based graph building process from where it left off,
    visiting all unvisited vertices (including ones manually added since initial construction).

    Parameters
    ----------
    callback : callable
        Callback function that accepts a state array and returns a list of (state, weight, edge_state) tuples.

    Returns
    -------
    None
        Modifies the graph in place.

    Examples
    --------
    >>> # Build initial graph
    >>> graph = Graph(my_callback)
    >>> # Manually add vertex
    >>> v = graph.find_or_create_vertex([10, 20])
    >>> graph.starting_vertex().add_edge_parameterized(v, 0.0, [1.5])
    >>> # Continue with callback
    >>> graph.extend_graph_callback_tuples_parameterized(my_callback)
      )delim")

    .def("normalize", &phasic::Graph::normalize,
      py::return_value_policy::reference_internal, R"delim(
    Normalizes the graph.

    This function normalizes the graph by ensuring that the sum of the weights of the outgoing edges from each vertex is equal to 1.

    Parameters
    ----------
    None

    Returns
    -------
    Graph
        The normalized graph.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.starting_vertex().add_edge(graph.create_vertex( [1,2,3,4]), 0.5)
    >>> graph.starting_vertex().add_edge(graph.create_vertex( [4,0,3,3]), 0.5)
    >>> normalized_graph = graph.normalize()
      )delim")

    .def("normalize_discrete", &phasic::Graph::dph_normalize, 
      py::return_value_policy::reference_internal, R"delim(
    Normalizes the discrete phase-type distribution graph.

    This function normalizes the graph by ensuring that the sum of the weights of the outgoing edges from each vertex is equal to 1 in the discrete phase-type distribution.

    Parameters
    ----------
    None

    Returns
    -------
    Graph
        The normalized graph.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.starting_vertex().add_edge(graph.create_vertex( [1,2,3,4]), 0.5)
    >>> graph.starting_vertex().add_edge(graph.create_vertex( [4,0,3,3]), 0.5)
    >>> normalized_graph = graph.normalize_discrete()
      )delim")
      
    .def("notify_change", &phasic::Graph::notify_change, R"delim(
    Notifies the graph of a change.

    This function should be called whenever the graph structure is modified to ensure internal consistency.

    Parameters
    ----------
    None

    Returns
    -------
    None

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.starting_vertex().add_edge(graph.create_vertex( [1,2,3,4]), 0.5)
    >>> graph.notify_change()
      )delim")
      
    .def("defect", &phasic::Graph::defect, 
      py::return_value_policy::copy, R"delim(
    Computes the defect of the graph.

    The defect is the probability that the process does not reach an absorbing state.

    Parameters
    ----------
    None

    Returns
    -------
    float
        The defect of the graph.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.starting_vertex().add_edge(graph.create_vertex( [1,2,3,4]), 0.5)
    >>> graph.starting_vertex().add_edge(graph.create_vertex( [4,0,3,3]), 0.5)
    >>> defect_value = graph.defect()
      )delim")
      
    .def("clone", &phasic::Graph::clone,
      py::return_value_policy::reference_internal, R"delim(
    Creates a copy of the graph.

    This function creates a deep copy of the graph, including all vertices and edges.

    Parameters
    ----------
    None

    Returns
    -------
    Graph
        A copy of the graph.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph_copy = graph.clone()
      )delim")
      
    .def("distribution_context",
      [](phasic::Graph &graph, int64_t granularity) {
        return new phasic::ProbabilityDistributionContext(graph, granularity);
      },
      
      py::arg("granularity")=0, py::return_value_policy::move, 
      
      R"delim(
    Creates a probability distribution context for the graph.

    This function creates a context for computing the probability distribution of the graph.

    Parameters
    ----------
    granularity : int, optional
        The granularity of the distribution context. Default is 0.

    Returns
    -------
    ProbabilityDistributionContext
        A context for computing the probability distribution of the graph.

    Examples
    --------
    >>> graph = Graph(4)
    >>> context = graph.distribution_context(10)
     )delim")      
      


     .def("distribution_context_discrete",
      [](phasic::Graph &graph) {
        return new phasic::DPHProbabilityDistributionContext(graph);
      }, 
      
      py::return_value_policy::move, 
      
      R"delim(
    Creates a discrete probability distribution context for the graph.

    This function creates a context for computing the discrete probability distribution of the graph.

    Parameters
    ----------
    None

    Returns
    -------
    DPHProbabilityDistributionContext
        A context for computing the discrete probability distribution of the graph.

    Examples
    --------
    >>> graph = Graph(4)
    >>> context = graph.distribution_context_discrete()
     )delim")      
      


    .def("pdf",
         py::vectorize(&phasic::Graph::pdf), py::arg("time"), py::arg("granularity") = 0,
         py::return_value_policy::copy, R"delim(
    Computes the probability density function (PDF) of the phase-type distribution at a given time.

    This function computes the PDF of the phase-type distribution at a specified time.

    Parameters
    ----------
    time : float
        The time at which to evaluate the PDF.
    granularity : int, optional
        The granularity of the computation. Default is 0.

    Returns
    -------
    float
        The value of the PDF at the specified time.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.pdf(1.0) # => PDF value at time 1.0
    >>> graph.pdf(1.0, 10) # => PDF value at time 1.0 with granularity 10
      )delim")
      
    .def("cdf",
         py::vectorize(&phasic::Graph::cdf), py::arg("time"), py::arg("granularity") = 0,
         py::return_value_policy::copy, R"delim(
    Computes the cumulative distribution function (CDF) of the phase-type distribution at a given time.

    This function computes the CDF of the phase-type distribution at a specified time.

    Parameters
    ----------
    time : float
        The time at which to evaluate the CDF.
    granularity : int, optional
        The granularity of the computation. Default is 0.

    Returns
    -------
    float
        The value of the CDF at the specified time.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.cdf(1.0) # => CDF value at time 1.0
    >>> graph.cdf(1.0, 10) # => CDF value at time 1.0 with granularity 10
      )delim")
      
    .def("pdf_discrete", py::vectorize(&phasic::Graph::dph_pmf), py::arg("jumps"), 
      py::return_value_policy::copy, R"delim(
    Probability mass function of the discrete phase-type distribution.

    Returns the density (probability mass function) at a specific number of jumps.

    Parameters
    ----------
    jumps : int
        The number of jumps (discrete time).

    Returns
    -------
    float
        The density at the specified number of jumps.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.pdf_discrete(3) # => density value at 3 jumps
      )delim")
      
    .def("laplace_transform",
         &phasic::Graph::laplace_transform,
         py::arg("theta"),
         py::return_value_policy::move, R"delim(
    Creates a Laplace-transformed graph.

    Returns a new graph where each transient state has an additional edge
    to the absorbing state with weight theta (or theta added to existing
    absorbing edge weight). This transformation allows computing the Laplace
    transform L(theta) = E[exp(-theta * T)] via expectation() on the result.

    Parameters
    ----------
    theta : float
        The Laplace transform parameter.

    Returns
    -------
    Graph
        A new graph representing the Laplace-transformed distribution.
        Call expectation() on the result to get the Laplace transform value.

    Examples
    --------
    >>> graph = Graph(4)
    >>> laplace_graph = graph.laplace_transform(0.5)
    >>> laplace_value = laplace_graph.expectation()  # L(0.5) = E[exp(-0.5 * T)]
      )delim")

    .def("cdf_discrete", py::vectorize(&phasic::Graph::dph_cdf), py::arg("jumps"),
      py::return_value_policy::copy, R"delim(
    Cumulative distribution function of the discrete phase-type distribution.

    Returns the cumulative distribution function (CDF) at a specific number of jumps.

    Parameters
    ----------
    jumps : int
        The number of jumps (discrete time).

    Returns
    -------
    float
        The CDF value at the specified number of jumps.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.cdf_discrete(3) # => CDF value at 3 jumps
      )delim")

    .def("_validate_dph_row_sums", &_validate_native_dph, R"delim(
    Raise if this NATIVE discrete graph (not one produced by discretize() or
    joint_prob_graph) has a negative or non-finite edge weight, or a vertex
    whose outgoing weights sum to more than 1 + 1e-9. A no-op on converted
    graphs (was_dph). Internal; used by Graph.moments(discrete=True).
      )delim")

    .def("expectation_discrete", &_expectation_discrete,
      py::arg("rewards")=std::vector<double>(), 
      py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), 
      R"delim(
    Computes the expectation (mean) of the discrete phase-type distribution.

    This function computes the expectation of the discrete phase-type distribution given a set of rewards.

    Parameters
    ----------
    rewards : list of float
        A vector of rewards to be applied to the discrete phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    float
        The expectation of the discrete phase-type distribution.

    Examples
    --------
    >>> graph = Graph(4)
    >>> rewards = [1.0, 2.0, 3.0, 4.0]
    >>> graph.expectation_discrete(rewards) # => Expectation value
    )delim")


      .def("variance_discrete", &_variance_discrete,
        py::arg("rewards")=std::vector<double>(), 
        py::return_value_policy::move, py::call_guard<py::gil_scoped_release>(), 
        R"delim(    
    Computes the variance of the discrete phase-type distribution.

    This function computes the variance of the discrete phase-type distribution given a set of rewards.

    Parameters
    ----------
    rewards : list of float
        A vector of rewards to be applied to the discrete phase-type distribution. Must have length equal to `vertices_length()`.

    Returns
    -------
    float
        The variance of the discrete phase-type distribution.

    Examples
    --------
    >>> graph = Graph(4)
    >>> rewards = [1.0, 2.0, 3.0, 4.0]
    >>> graph.variance_discrete(rewards) # => Variance value
    )delim")


    .def("stop_probability", &phasic::Graph::stop_probability, py::arg("time"), py::arg("granularity") = 0,
      py::return_value_policy::copy, R"delim(
    Computes the probability of the Markov chain of the continuous phase-type distribution standing at each vertex after a given time.

    This function computes the probability of the Markov chain standing at each vertex after a specified time.

    Parameters
    ----------
    time : float
        The time (continuous time).
    granularity : int, optional
        The granularity of the computation. Default is 0.

    Returns
    -------
    list of float or ndarray
        A numeric vector of the stop probabilities for each vertex.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 0.5)
    >>> v1.add_edge(v2, 0.8)
    >>> v2.add_edge(a, 0.5)
    >>> graph.stop_probability(1.0) # => Stop probabilities at time 1.0
      )delim")

    .def("stop_probability_discrete", &phasic::Graph::dph_stop_probability, py::arg("jumps"), 
      py::return_value_policy::copy, R"delim(
    Computes the probability of the Markov Chain of the discrete phase-type distribution standing at each vertex after a given number of jumps.

    This function computes the probability of the Markov Chain of the discrete phase-type distribution standing at each vertex after a specified number of jumps.

    Parameters
    ----------
    jumps : int
        The number of jumps (discrete time).

    Returns
    -------
    list of float or ndarray
        A numeric vector of the stop probabilities for each vertex.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 0.5)
    >>> v1.add_edge(v2, 0.8)
    >>> v2.add_edge(a, 0.5)
    >>> graph.stop_probability_discrete(3) # => Stop probabilities after 3 jumps
      )delim")

    .def("accumulated_visits", &phasic::Graph::dph_accumulated_visits, py::arg("jumps"), 
      py::return_value_policy::copy, R"delim(
    Computes the number of visits of the Markov Chain of the discrete phase-type distribution at each vertex after a given number of jumps.

    This function computes the number of visits of the Markov Chain of the discrete phase-type distribution at each vertex after a specified number of jumps.

    Parameters
    ----------
    jumps : int
        The number of jumps (discrete time).

    Returns
    -------
    list of float or ndarray
        A numeric vector of the accumulated visits for each vertex.

    Examples
    --------
    >>> graph = Graph(4)
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 0.5)
    >>> v1.add_edge(v2, 0.8)
    >>> v2.add_edge(a, 0.5)
    >>> graph.accumulated_visits(3) # => Accumulated visits after 3 jumps
      )delim")

    .def("accumulated_visiting_time", &phasic::Graph::accumulated_visiting_time, py::arg("time"), py::arg("granularity") = 0, 
      py::return_value_policy::copy, R"delim(
    Computes the accumulated visiting time of the phase-type distribution at a given time.

    This function computes the accumulated visiting time of the phase-type distribution at a specified time.

    Parameters
    ----------
    time : float
        The time at which to evaluate the accumulated visiting time.
    granularity : int, optional
        The granularity of the computation. Default is 0.

    Returns
    -------
    float
        The accumulated visiting time at the specified time.

    Examples
    --------
    >>> graph = Graph(4)
    >>> graph.accumulated_visiting_time(1.0) # => Accumulated visiting time at time 1.0
    >>> graph.accumulated_visiting_time(1.0, 10) # => Accumulated visiting time at time 1.0 with granularity 10
      )delim")
    

    .def("as_matrices",
      [](phasic::Graph &graph) -> py::dict {
              // Get the phase-type distribution representation directly
              ::ptd_phase_type_distribution *dist = ::ptd_graph_as_phase_type_distribution(graph.c_graph());

              // Create Python dictionary to return
              py::dict result;

              // Convert states to numpy array
              size_t state_length = graph.state_length();
              size_t n_states = dist->length;

              py::array_t<int> states_array({n_states, state_length});
              auto states_view = states_array.mutable_unchecked<2>();
              for(size_t i = 0; i < n_states; i++) {
                  for(size_t j = 0; j < state_length; j++) {
                      states_view(i, j) = dist->vertices[i]->state[j];
                  }
              }
              result["states"] = states_array;

              // Convert SIM matrix to numpy array
              py::array_t<double> sim_array({n_states, n_states});
              auto sim_view = sim_array.mutable_unchecked<2>();
              for(size_t i = 0; i < n_states; i++) {
                  for(size_t j = 0; j < n_states; j++) {
                      sim_view(i, j) = dist->sub_intensity_matrix[i][j];
                  }
              }
              result["sim"] = sim_array;

              // Convert IPV to numpy array
              py::array_t<double> ipv_array(n_states);
              auto ipv_view = ipv_array.mutable_unchecked<1>();
              for(size_t i = 0; i < n_states; i++) {
                  ipv_view(i) = dist->initial_probability_vector[i];
              }
              result["ipv"] = ipv_array;

              // Convert indices to numpy array
              py::array_t<int> indices_array(n_states);
              auto indices_view = indices_array.mutable_unchecked<1>();
              for(size_t i = 0; i < n_states; i++) {
                  indices_view(i) = dist->vertices[i]->index + 1;
              }
              result["indices"] = indices_array;

              // Clean up the C distribution structure
              ::ptd_phase_type_distribution_destroy(dist);

              return result;
      }, R"delim(
    Converts the graph-based phase-type distribution into a traditional sub-intensity matrix and initial probability vector.

    Used to convert to the traditional matrix-based formulation. Has three entries: `.SIM` the sub-intensity matrix, `.IPV` the initial probability vector, `.states` the state of each vertex. Does *not* have the same order as vertices(). The indices returned are 1-based, like the input to vertex_at().

    Returns
    -------
    dict
        A dictionary with keys 'sim' (sub-intensity matrix), 'ipv' (initial probability vector), 'states' (state matrix), and 'indices' (1-indexed vertex numbers).

    Examples
    --------
    >>> graph = Graph(4)
    >>> v2 = graph.create_vertex([4,0,3,3])
    >>> v1 = graph.create_vertex([1,2,3,4])
    >>> a = graph.create_vertex([0,0,0,0])
    >>> graph.starting_vertex().add_edge(v1, 1)
    >>> v1.add_edge(v2, 4)
    >>> v2.add_edge(a, 10)
    >>> MatrixRepresentation(graph)
    >>> # .`states`
    >>> #         [,1] [,2] [,3] [,4]
    >>> #   [1,]    1    2    3    4
    >>> #   [2,]    4    0    3    3
    >>> # .SIM
    >>> #         [,1]  [,2]
    >>> #   [1,]   -4     4
    >>> #   [2,]    0   -10
    >>> # .IPV
    >>> #   [1] 1 0
    >>> # .indices
    >>> #   [1] 3 2
      )delim")


    .def_static("from_matrices",
      [](py::array_t<double> IPV, py::array_t<double> SIM, py::object states) -> phasic::Graph {
              // Get array info
              auto ipv = IPV.unchecked<1>();
              auto sim = SIM.unchecked<2>();

              // Check dimensions
              size_t n = ipv.shape(0);

              if (sim.shape(0) != n || sim.shape(1) != n) {
                  throw std::runtime_error("SIM must be square and have same dimension as IPV length");
              }

              // Check if states provided
              size_t state_dim = 1;
              py::array_t<int> states_array;

              if (!states.is_none()) {
                  states_array = states.cast<py::array_t<int>>();
                  auto states_view = states_array.unchecked<2>();
                  if (states_view.shape(0) != n) {
                      throw std::runtime_error("states must have same number of rows as IPV length");
                  }
                  state_dim = states_view.shape(1);
              }

              // Create graph
              phasic::Graph graph(state_dim);

              // Create vertices
              std::vector<phasic::Vertex*> vertices;

              int s = 0;
              if (!states.is_none()) {
                  auto states_view = states_array.unchecked<2>();
                  for (size_t i = 0; i < n; i++) {
                      std::vector<int> state(state_dim);
                      for (size_t j = 0; j < state_dim; j++) {
                          state[j] = states_view(i, j);
                      }
                      vertices.push_back(graph.find_or_create_vertex_p(state));
                  }
              } else {
                  // Create default states [0], [1], [2], ...
                  for (s = 0; s < n; s++) {
                      std::vector<int> state = {static_cast<int>(s)};
                      vertices.push_back(graph.find_or_create_vertex_p(state));
                  }
                  
                }

              // Create absorbing vertex
              std::vector<int> absorbing_state(state_dim, static_cast<int>(s));
              auto* absorbing = graph.find_or_create_vertex_p(absorbing_state);
                
              // Add edges from starting vertex according to IPV
              auto* start = graph.starting_vertex_p();
              double sum_ipv = 0.0;

              for (size_t i = 0; i < n; i++) {
                  if (ipv(i) > 0) {
                      start->add_edge(*vertices[i], ipv(i));
                      sum_ipv += ipv(i);
                  }
              }

              // Add edge to absorbing if IPV doesn't sum to 1
              if (sum_ipv < 0.99999) {
                throw std::runtime_error(
                        "Initial probability vector does not sum to one\n"
                );
                 // start->add_edge(*absorbing, 1.0 - sum_ipv);
              }

              // Add edges according to SIM matrix
              for (size_t i = 0; i < n; i++) {
                  double row_sum = 0.0;

                  // Off-diagonal elements are transition rates
                  for (size_t j = 0; j < n; j++) {
                      if (i != j && sim(i, j) > 0) {
                          vertices[i]->add_edge(*vertices[j], sim(i, j));
                          row_sum += sim(i, j);
                      }
                  }

                  // Diagonal element represents negative total exit rate
                  double exit_rate = -(sim(i, i) + row_sum);
                  if (exit_rate > 0.000001) {
                      vertices[i]->add_edge(*absorbing, exit_rate);
                  }
              }

              return graph;
      },
      py::arg("ipv"),
      py::arg("sim"),
      py::arg("states") = py::none(), R"delim(
    Converts the matrix-based representation into a phase-type graph.

    Sometimes the user might want to use the fast graph algorithms, but have some state-space given as a matrix. Therefore we can construct a graph from a matrix. If desired, a discrete phase-type distribution should just have no self-loop given. Note that the function `graph_as_matrix` may reorder the vertices to make the graph represented as strongly connected components in an acyclic manner.

    Parameters
    ----------
    ipv : list of float or ndarray
        The initial probability vector (alpha).
    sim : ndarray
        The sub-intensity matrix (S).
    states : ndarray, optional
        The state matrix for each vertex.

    Returns
    -------
    Graph
        A graph object.

    Examples
    --------
    >>> import numpy as np
    >>> g = Graph.from_matrices(
    >>>     ipv=[0.5, 0.3, 0.2],
    >>>     sim=np.array([[-3, 2, 0], [0, -4, 1], [0, 1, -3]]),
    >>>     states=np.array([[1, 4], [5, 9], [2, 7]])
    >>> )
    >>> g.as_matrices()
      )delim")

    ;

  // =========================================================================
  // SCC synthetic-graph metadata wrapper (struct defined at file
  // scope so it can be referenced from any pybind lambda).
  // =========================================================================
  py::class_<SccSyntheticMetadataPy>(m, "SCCSyntheticMetadata",
      "Vertex categorisation and parent-mapping metadata for a "
      "synthetic SCC graph produced by SCCVertex.as_synthetic_graph().")
      .def_property_readonly("scc_index", [](const SccSyntheticMetadataPy& m) {
          return m.meta->scc_index;
      }, "Index of the source SCC in the parent decomposition.")
      .def_property_readonly("n_vertices", [](const SccSyntheticMetadataPy& m) {
          return m.meta->n_vertices;
      }, "Total number of vertices in the synthetic graph.")
      .def_property_readonly("n_upstream_connecting", [](const SccSyntheticMetadataPy& m) {
          return m.meta->n_upstream_connecting;
      })
      .def_property_readonly("n_internal_only", [](const SccSyntheticMetadataPy& m) {
          return m.meta->n_internal_only;
      })
      .def_property_readonly("n_downstream_connecting", [](const SccSyntheticMetadataPy& m) {
          return m.meta->n_downstream_connecting;
      })
      .def_property_readonly("n_channels", [](const SccSyntheticMetadataPy& m) {
          return m.meta->n_channels;
      })
      .def_property_readonly("channels", [](const SccSyntheticMetadataPy& m) {
          // Returns list[dict], one entry per external out-channel.
          // Each dict has keys: parent_vertex_idx, parent_edge_idx,
          // d_j_synth_idx, s_abs_synth_idx, type_c_edge_idx, phantom_edge_idx.
          py::list result;
          if (m.meta->channels == nullptr) return result;
          for (size_t k = 0; k < m.meta->n_channels; ++k) {
              const struct ptd_scc_channel_info *ch = &m.meta->channels[k];
              py::dict d;
              d["parent_vertex_idx"] = ch->parent_vertex_idx;
              d["parent_edge_idx"] = ch->parent_edge_idx;
              d["d_j_synth_idx"] = ch->d_j_synth_idx;
              d["s_abs_synth_idx"] = ch->s_abs_synth_idx;
              d["type_c_edge_idx"] = ch->type_c_edge_idx;
              d["phantom_edge_idx"] = ch->phantom_edge_idx;
              result.append(d);
          }
          return result;
      })
      .def_property_readonly("parent_indices", [](const SccSyntheticMetadataPy& m) {
          // Returns list of int (SIZE_MAX represented as -1 for
          // synthetic source/absorbing).
          py::list result;
          for (size_t i = 0; i < m.meta->n_vertices; ++i) {
              size_t pi = m.meta->parent_indices[i];
              if (pi == SIZE_MAX) {
                  result.append(py::int_(-1));
              } else {
                  result.append(py::int_(pi));
              }
          }
          return result;
      }, "List mapping synthetic-graph index to parent-graph index "
         "(-1 for synthetic source and absorbing).")
      .def_property_readonly("external_in_edges", [](const SccSyntheticMetadataPy& m) {
          // Returns list[list[tuple[int, int]]] of length n_vertices.
          // For synthetic-graph vertex v_synth, the entry is the
          // list of (parent_vertex_idx, parent_edge_idx) for parent
          // edges that flow INTO the corresponding parent vertex
          // from outside the SCC. Empty for source, absorbing,
          // and pure-internal-only vertices.
          py::list result;
          for (size_t v = 0; v < m.meta->n_vertices; ++v) {
              py::list inner;
              size_t n = m.meta->external_in_edges_lengths[v];
              for (size_t i = 0; i < n; ++i) {
                  inner.append(py::make_tuple(
                      m.meta->external_in_edges[v][i].parent_vertex_idx,
                      m.meta->external_in_edges[v][i].parent_edge_idx));
              }
              result.append(inner);
          }
          return result;
      })
      .def_property_readonly("external_out_edges", [](const SccSyntheticMetadataPy& m) {
          // Symmetric: per synthetic-graph vertex, list of parent
          // edges that flow OUT to outside the SCC.
          py::list result;
          for (size_t v = 0; v < m.meta->n_vertices; ++v) {
              py::list inner;
              size_t n = m.meta->external_out_edges_lengths[v];
              for (size_t i = 0; i < n; ++i) {
                  inner.append(py::make_tuple(
                      m.meta->external_out_edges[v][i].parent_vertex_idx,
                      m.meta->external_out_edges[v][i].parent_edge_idx));
              }
              result.append(inner);
          }
          return result;
      });

  // =========================================================================
  // SCCVertex bindings
  // =========================================================================
  py::class_<phasic::SCCVertex>(m, "SCCVertex", py::dynamic_attr(),
      "Strongly connected component vertex (one SCC in condensation graph)")
      .def("size", &phasic::SCCVertex::size,
           "Number of vertices in this SCC")
      .def("index", &phasic::SCCVertex::index,
           "Index of this SCC in parent graph")
      .def("as_graph", &phasic::SCCVertex::as_graph,
           "Extract this SCC as a standalone Graph object")
      .def("as_synthetic_graph", [](const phasic::SCCVertex& self) {
          auto meta_holder = std::make_unique<SccSyntheticMetadataPy>();
          phasic::Graph synth = self.as_synthetic_graph(&meta_holder->meta);
          return py::make_tuple(std::move(synth), std::move(meta_holder));
      },
      "Build a synthetic-wrapped graph for this SCC.\n\n"
      "Returns a (Graph, SCCSyntheticMetadata) tuple. The graph has\n"
      "a synthetic source vertex at index 0 and a synthetic absorbing\n"
      "vertex at the last index, with placeholder edges to/from the\n"
      "SCC's upstream/downstream-connecting vertices. The metadata\n"
      "carries vertex categorisation and parent-edge references for\n"
      "later composition.")
      .def("get_or_compute_prc",
           [](const phasic::SCCVertex& self) {
               // WP-4: trigger the per-SCC PRC compute/cache path.
               // Returns (synth_graph, metadata, n_external_anchors)
               // for tests. The PRC itself is destroyed here — its
               // pointer fields are bound to synth_graph's edge
               // weight slots, so transferring it across the
               // C/Python boundary is unsafe.
               struct ptd_graph *synth_c = NULL;
               struct ptd_scc_synthetic_metadata *meta = NULL;
               struct ptd_desc_reward_compute_parameterized *prc =
                   ptd_scc_get_or_compute_prc(
                       self.parent_scc_graph()->c_ptr(),
                       self.index(), &synth_c, &meta);
               // A rev-3 cache HIT returns NULL but installs ->_off on synth_c
               // (offset form); that is success. A real failure is a NULL
               // synth/meta, or prc==NULL with no _off installed.
               if (synth_c == NULL || meta == NULL
                   || (prc == NULL
                       && synth_c->parameterized_reward_compute_graph_off
                          == NULL)) {
                   std::string err((const char *)ptd_err);
                   ptd_err[0] = '\0';
                   if (synth_c) ptd_graph_destroy(synth_c);
                   if (meta) ptd_scc_synthetic_metadata_destroy(meta);
                   throw std::runtime_error(
                       std::string("get_or_compute_prc failed: ") + err);
               }
               // Compute n_external_anchors via the helper so tests
               // can confirm the count.
               size_t n_anchors = 0;
               double **anchors = ptd_scc_collect_external_anchors(
                   synth_c, meta, &n_anchors);
               free(anchors);
               // Wrap synth in an owning Python Graph; transfer
               // metadata to a Python wrapper that owns the C
               // struct.
               phasic::Graph synth_cpp(synth_c);
               auto meta_holder = std::make_unique<SccSyntheticMetadataPy>();
               meta_holder->meta = meta;
               // Destroy the raw PRC if one was computed (miss). The persistent
               // state we care about is (a) the cache file on disk, (b) the
               // synth (returned), (c) the metadata (returned). On a rev-3 hit
               // prc is NULL and the offset form is owned by synth_c (freed when
               // synth_cpp is destroyed).
               if (prc != NULL) {
                   ptd_parameterized_reward_compute_graph_destroy(prc);
               }
               return py::make_tuple(std::move(synth_cpp),
                                     std::move(meta_holder),
                                     n_anchors);
           },
           "WP-4: trigger per-SCC PRC compute with disk caching.\n"
           "Returns (synth_graph, metadata, n_external_anchors).")
      .def("cache_file_path",
           [](const phasic::SCCVertex& self) -> py::object {
               // Compute the per-SCC cache path. Useful for tests
               // that want to stat the cache file. Builds the
               // synthetic graph internally to compute its hash.
               struct ptd_graph *synth_c = NULL;
               struct ptd_scc_synthetic_metadata *meta = NULL;
               synth_c = ptd_scc_build_synthetic_graph(
                   self.parent_scc_graph()->c_ptr(),
                   self.index(), &meta);
               if (synth_c == NULL) {
                   std::string err((const char *)ptd_err);
                   ptd_err[0] = '\0';
                   throw std::runtime_error(
                       std::string("cache_file_path build failed: ") + err);
               }
               struct ptd_hash_result *hash =
                   ptd_graph_content_hash(synth_c);
               ptd_graph_destroy(synth_c);
               ptd_scc_synthetic_metadata_destroy(meta);
               if (hash == NULL) {
                   throw std::runtime_error(
                       "cache_file_path: hash computation failed");
               }
               const char *home = getenv("HOME");
               std::string path;
               if (home != NULL) {
                   path = std::string(home) +
                          "/.phasic_cache/parameterized_reward_compute/scc_" +
                          hash->hash_hex + ".bin";
               }
               ptd_hash_destroy(hash);
               return py::cast(path);
           },
           "Return the absolute path of this SCC's cache file.\n"
           "The file may not exist yet (compute hasn't run, or the\n"
           "reward-compute cache is off — the default policy; opt in\n"
           "via phasic.configure(reward_compute_cache=True)).")
      .def("internal_vertex_indices", &phasic::SCCVertex::internal_vertex_indices,
           "Get indices of internal vertices in original graph")
      .def("hash", &phasic::SCCVertex::hash,
           "Compute content hash of this SCC subgraph")
      .def("outgoing_scc_edges", &phasic::SCCVertex::outgoing_scc_edges,
           "Get indices of target SCCs for outgoing edges")
      .def("__len__", &phasic::SCCVertex::size)
      .def("__repr__", [](const phasic::SCCVertex& v) {
          return "<SCCVertex index=" + std::to_string(v.index()) +
                 " size=" + std::to_string(v.size()) + ">";
      });

  // =========================================================================
  // SCCGraph bindings
  // =========================================================================
  py::class_<phasic::SCCGraph>(m, "SCCGraph",
      "SCC decomposition of a graph (condensation/quotient graph)")
      .def("n_sccs", &phasic::SCCGraph::n_sccs,
           "Number of strongly connected components")
      .def("scc_at", &phasic::SCCGraph::scc_at,
           py::return_value_policy::reference_internal,
           "Get SCC vertex by index")
      .def("sccs_in_topo_order", [](py::object self_obj) {
              // Wrap each SCCVertex copy in a Python object that
              // explicitly keeps a reference to the parent SCCGraph,
              // so the parent's C struct outlives any SCCVertex
              // copy returned. Without the parent reference, code
              // like:
              //   scc = g.scc_decomposition().sccs_in_topo_order()[0]
              // would dangle the parent at end-of-expression.
              const auto& self = self_obj.cast<const phasic::SCCGraph&>();
              auto sccs = self.sccs_in_topo_order();
              py::list result;
              for (auto& scc : sccs) {
                  py::object py_scc = py::cast(std::move(scc));
                  // Bind the parent's lifetime to this SCCVertex
                  // via Python attribute. py::keep_alive<>() doesn't
                  // work for list-of-handle returns; this is the
                  // pybind11-recommended workaround for that case.
                  py_scc.attr("_parent_ref") = self_obj;
                  result.append(py_scc);
              }
              return result;
          },
          "Get all SCCs in topological order")
      .def("scc_sizes", &phasic::SCCGraph::scc_sizes,
           "Get sizes (vertex counts) of all SCCs")
      .def("original_graph", &phasic::SCCGraph::original_graph,
           py::return_value_policy::reference_internal,
           "Get reference to original graph")
      .def("scc_hashes", &phasic::SCCGraph::scc_hashes,
           "Compute content hashes for all SCCs")
      .def("compose",
           [](const phasic::SCCGraph& self,
              phasic::Graph& parent,
              std::vector<double> theta) {
               // WP-5: compose per-SCC PRCs into a parent-level
               // expected_waiting_time vector.
               double *result = ptd_compose_scc_prcs(
                       parent.c_graph(),
                       self.c_ptr(),
                       theta.data(),
                       theta.size());
               if (result == NULL) {
                   std::string err((const char *)ptd_err);
                   ptd_err[0] = '\0';
                   throw std::runtime_error(
                       std::string("compose failed: ") + err);
               }
               size_t n = parent.c_graph()->vertices_length;
               std::vector<double> py_result(result, result + n);
               free(result);
               return py_result;
           },
           py::arg("parent"), py::arg("theta"),
           // Release the GIL around the C composer: it runs an OpenMP
           // parallel region, and C log calls from worker threads go
           // through the Python logging bridge (gil_scoped_acquire). If
           // the main thread held the GIL here, a logging worker would
           // block on it while the main thread waits for the parallel
           // region -> deadlock (observed with PHASIC_LOG_LEVEL<=INFO).
           // The sibling expected_waiting_time/expected_sojourn_time
           // bindings already release the GIL for the same reason.
           py::call_guard<py::gil_scoped_release>(),
           "WP-5: compose per-SCC PRCs to compute parent-level "
           "expected_waiting_time. Returns a list of doubles, one "
           "per parent vertex.")
      .def("__len__", &phasic::SCCGraph::n_sccs)
      .def("__getitem__", &phasic::SCCGraph::scc_at,
           py::return_value_policy::reference_internal)
      .def("__repr__", [](const phasic::SCCGraph& g) {
          return "<SCCGraph n_sccs=" + std::to_string(g.n_sccs()) + ">";
      });

  // =========================================================================
  // SLURM-WP-4: synth-only cache-or-compute
  // =========================================================================
  m.def("_synth_get_or_compute_prc",
        [](phasic::Graph& synth) {
            // Cache-or-compute the PRC for an arbitrary synthetic
            // graph. Returns a dict with cache outcome metadata.
            // Used by the distributed worker CLI to populate the
            // shared SCC PRC cache without needing the full parent
            // graph.
            //
            // Internally calls ptd_synth_get_or_compute_prc, which
            // bumps the WP-8 cache hit/miss counters. Callers can
            // observe the outcome via scc_compose_stats() before
            // and after.
            ptd_err[0] = '\0';
            struct ptd_desc_reward_compute_parameterized *prc =
                    ptd_synth_get_or_compute_prc(synth.c_graph());
            // A rev-3 cache HIT returns NULL but installs ->_off on the synth;
            // that is success (cache populated/loaded). Only NULL with no _off
            // installed is a real failure.
            if (prc == NULL
                    && synth.c_graph()->parameterized_reward_compute_graph_off
                       == NULL) {
                std::string err((const char *)ptd_err);
                ptd_err[0] = '\0';
                throw std::runtime_error(
                        std::string("synth_get_or_compute_prc failed: ") + err);
            }
            // Workers don't consume the PRC — the side effect (cache file
            // written or already present) is the contract. Free the raw PRC if
            // one was computed; an _off form loaded on a hit is owned by the
            // synth and freed when it is destroyed.
            if (prc != NULL) {
                ptd_parameterized_reward_compute_graph_destroy(prc);
            }
            return py::none();
        },
        py::arg("synth"),
        "SLURM-WP-4: cache-or-compute the PRC for a synthetic "
        "SCC graph. Side effect: writes ~/.phasic_cache/.../scc_<hash>.bin "
        "if not already present. Used by the distributed worker.");

  // =========================================================================
  // WP-8: SCC composer telemetry
  // =========================================================================
  m.def("_scc_compose_stats_get",
        []() {
            struct ptd_scc_compose_stats s;
            ptd_scc_compose_stats_get(&s);
            py::dict d;
            d["cache_hits"] = s.cache_hits;
            d["cache_misses"] = s.cache_misses;
            d["compose_calls"] = s.compose_calls;
            d["total_compose_ns"] = s.total_compose_ns;
            d["cache_bypassed"] = s.cache_bypassed;
            return d;
        },
        "Return SCC composer telemetry counters as a dict.");

  m.def("_scc_compose_stats_reset",
        []() { ptd_scc_compose_stats_reset(); },
        "Reset SCC composer telemetry counters to zero.");

  // =========================================================================
  // Trace Cache Functions
  // =========================================================================

  m.def("_c_load_trace_from_cache",
      [](const std::string& hash_hex) -> uintptr_t {
          struct ptd_elimination_trace *trace = ptd_load_trace_from_cache(hash_hex.c_str());
          return reinterpret_cast<uintptr_t>(trace);
      },
      py::arg("hash_hex"),
      R"delim(
Load elimination trace from disk cache (internal).

Loads a trace from ~/.phasic_cache/traces/<hash>.json using C JSON deserializer.
Returns opaque pointer to C struct ptd_elimination_trace.

Parameters
----------
hash_hex : str
    64-character hexadecimal hash identifying the trace

Returns
-------
int
    Pointer to C trace struct (0 if not found or error)

Notes
-----
- Caller must call _c_elimination_trace_destroy to free memory
- Cache is off by default; enable via PHASIC_REWARD_COMPUTE_CACHE=1 (or
  phasic.configure(reward_compute_cache=True)).
- This is an internal function, use trace_serialization.load_trace_from_cache instead
)delim");

  m.def("_c_save_trace_to_cache",
      [](const std::string& hash_hex, uintptr_t trace_ptr) -> bool {
          if (trace_ptr == 0) {
              return false;
          }
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
          return ptd_save_trace_to_cache(hash_hex.c_str(), trace);
      },
      py::arg("hash_hex"),
      py::arg("trace_ptr"),
      R"delim(
Save elimination trace to disk cache (internal).

Saves a trace to ~/.phasic_cache/traces/<hash>.json using C JSON serializer.

Parameters
----------
hash_hex : str
    64-character hexadecimal hash identifying the trace
trace_ptr : int
    Pointer to C struct ptd_elimination_trace

Returns
-------
bool
    True on success, False on error or if cache disabled

Notes
-----
- Cache is off by default; enable via PHASIC_REWARD_COMPUTE_CACHE=1 (or
  phasic.configure(reward_compute_cache=True)).
- This is an internal function, use trace_serialization.save_trace_to_cache instead
)delim");

  m.def("_c_elimination_trace_destroy",
      [](uintptr_t trace_ptr) {
          if (trace_ptr != 0) {
              struct ptd_elimination_trace *trace =
                  reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
              ptd_elimination_trace_destroy(trace);
          }
      },
      py::arg("trace_ptr"),
      R"delim(
Free C elimination trace memory (internal).

Destroys a C trace struct and frees all associated memory.

Parameters
----------
trace_ptr : int
    Pointer to C struct ptd_elimination_trace

Notes
-----
- Must be called for every trace loaded from cache
- Safe to call with 0 (NULL pointer)
- This is an internal function
)delim");

  // Accessor functions for C trace struct fields
  m.def("_c_trace_get_n_vertices",
      [](uintptr_t trace_ptr) -> size_t {
          if (trace_ptr == 0) return 0;
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
          return trace->n_vertices;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_state_length",
      [](uintptr_t trace_ptr) -> size_t {
          if (trace_ptr == 0) return 0;
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
          return trace->state_length;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_param_length",
      [](uintptr_t trace_ptr) -> size_t {
          if (trace_ptr == 0) return 0;
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
          return trace->param_length;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_starting_vertex_idx",
      [](uintptr_t trace_ptr) -> size_t {
          if (trace_ptr == 0) return 0;
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
          return trace->starting_vertex_idx;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_is_discrete",
      [](uintptr_t trace_ptr) -> bool {
          if (trace_ptr == 0) return false;
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
          return trace->is_discrete;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_operations_length",
      [](uintptr_t trace_ptr) -> size_t {
          if (trace_ptr == 0) return 0;
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);
          return trace->operations_length;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_states",
      [](uintptr_t trace_ptr) -> py::array_t<int> {
          if (trace_ptr == 0) {
              return py::array_t<int>();
          }
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);

          // Create numpy array (n_vertices, state_length)
          auto result = py::array_t<int>({trace->n_vertices, trace->state_length});
          auto buf = result.mutable_unchecked<2>();

          for (size_t i = 0; i < trace->n_vertices; i++) {
              for (size_t j = 0; j < trace->state_length; j++) {
                  buf(i, j) = trace->states[i][j];
              }
          }
          return result;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_vertex_rates",
      [](uintptr_t trace_ptr) -> py::array_t<size_t> {
          if (trace_ptr == 0) {
              return py::array_t<size_t>();
          }
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);

          auto result = py::array_t<size_t>(trace->n_vertices);
          auto buf = result.mutable_unchecked<1>();

          for (size_t i = 0; i < trace->n_vertices; i++) {
              buf(i) = trace->vertex_rates[i];
          }
          return result;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_edge_probs",
      [](uintptr_t trace_ptr) -> py::list {
          if (trace_ptr == 0) {
              return py::list();
          }
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);

          py::list result;
          for (size_t i = 0; i < trace->n_vertices; i++) {
              py::list vertex_edges;
              for (size_t j = 0; j < trace->edge_probs_lengths[i]; j++) {
                  vertex_edges.append(trace->edge_probs[i][j]);
              }
              result.append(vertex_edges);
          }
          return result;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_vertex_targets",
      [](uintptr_t trace_ptr) -> py::list {
          if (trace_ptr == 0) {
              return py::list();
          }
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);

          py::list result;
          for (size_t i = 0; i < trace->n_vertices; i++) {
              py::list targets;
              for (size_t j = 0; j < trace->vertex_targets_lengths[i]; j++) {
                  targets.append(trace->vertex_targets[i][j]);
              }
              result.append(targets);
          }
          return result;
      },
      py::arg("trace_ptr"));

  m.def("_c_trace_get_operation",
      [](uintptr_t trace_ptr, size_t idx) -> py::dict {
          if (trace_ptr == 0) {
              return py::dict();
          }
          struct ptd_elimination_trace *trace =
              reinterpret_cast<struct ptd_elimination_trace*>(trace_ptr);

          if (idx >= trace->operations_length) {
              throw std::out_of_range("Operation index out of range");
          }

          struct ptd_trace_operation *op = &trace->operations[idx];
          py::dict result;

          result["op_type"] = static_cast<int>(op->op_type);
          result["const_value"] = op->const_value;
          result["param_idx"] = op->param_idx;

          // Coefficients
          if (op->coefficients_length > 0 && op->coefficients != NULL) {
              py::list coeffs;
              for (size_t i = 0; i < op->coefficients_length; i++) {
                  coeffs.append(op->coefficients[i]);
              }
              result["coefficients"] = coeffs;
          } else {
              result["coefficients"] = py::list();
          }

          // Operands
          if (op->operands_length > 0 && op->operands != NULL) {
              py::list operands;
              for (size_t i = 0; i < op->operands_length; i++) {
                  operands.append(op->operands[i]);
              }
              result["operands"] = operands;
          } else {
              result["operands"] = py::list();
          }

          return result;
      },
      py::arg("trace_ptr"),
      py::arg("idx"));


  // =========================================================================

  py::class_<phasic::Vertex>(m, "Vertex", R"delim(
Represents a vertex (state) in a phase-type graph.

Each vertex has an integer state vector and can have outgoing edges to other vertices.
      )delim")

    .def(py::init(&phasic::Vertex::init_factory), R"delim(
Create a Vertex object (internal use).

Users should use Graph.find_or_create_vertex() instead.
      )delim")
      
    .def("add_edge", [](phasic::Vertex& self, phasic::Vertex& to, py::object weight_or_coeffs) {

        py::module_ np = py::module_::import("numpy");
        py::object np_number = np.attr("number");
        // py::object np_int32 = np.attr("int32");
        // py::object np_float64 = np.attr("float64");        

        if (is_number(weight_or_coeffs)) {
            // Scalar: constant edge
            double weight = weight_or_coeffs.cast<double>();
            self.add_edge(to, weight);

            // Check for errors (e.g., edge mode locking)
            if (ptd_err[0] != '\0') {
                std::string error_msg((const char*)ptd_err);
                ptd_err[0] = '\0';  // Clear error
                throw std::runtime_error(error_msg);
            }
        } else if (py::isinstance<py::list>(weight_or_coeffs) || py::isinstance<py::array>(weight_or_coeffs)) {
            // Array: parameterized edge
            std::vector<double> coeffs = weight_or_coeffs.cast<std::vector<double>>();
            if (coeffs.empty()) {
                throw std::invalid_argument("Edge coefficients cannot be empty");
            }
            self.add_edge_parameterized(to, 0.0, coeffs);

            // Check for errors (e.g., edge mode locking)
            if (ptd_err[0] != '\0') {
                std::string error_msg((const char*)ptd_err);
                ptd_err[0] = '\0';  // Clear error
                throw std::runtime_error(error_msg);
            }
        } else {
            throw std::invalid_argument(
                "add_edge() expects either a scalar (float/int) or array-like (list/ndarray) argument"
            );
        }
    }, py::arg("to"), py::arg("weight_or_coeffs"), R"delim(
    Add an edge to another vertex with constant or parameterized weight.

    Parameters
    ----------
    to : Vertex
        Target vertex
    weight_or_coeffs : float or array-like
        If scalar: constant edge weight (e.g., 3.0)
        If array: coefficient vector for parameterized edge (e.g., [2.0, 9.0])

    Returns
    -------
    Edge
        The created edge

    Notes
    -----
    All edges in a graph must use the same form (all scalar or all array).
    The first call to add_edge() sets the mode for the entire graph.

    Examples
    --------
    >>> # Constant edge
    >>> v.add_edge(target, 3.0)

    >>> # Parameterized edge: weight = 2.0*theta[0] + 9.0*theta[1]
    >>> v.add_edge(target, [2.0, 9.0])
      )delim")

    .def("ae", [](phasic::Vertex& self, phasic::Vertex& to, py::object weight_or_coeffs) {
        // Alias for add_edge
        if (is_number(weight_or_coeffs)) {
            double weight = weight_or_coeffs.cast<double>();
            self.add_edge(to, weight);
        } else {
            std::vector<double> coeffs = weight_or_coeffs.cast<std::vector<double>>();
            self.add_edge_parameterized(to, 0.0, coeffs);
        }
    }, py::arg("to"), py::arg("weight_or_coeffs"), R"delim(Alias for add_edge)delim")

    .def("add_aux_vertex", [](phasic::Vertex& self, py::object rate) -> phasic::Vertex {
        bool is_parameterized = self.c_vertex()->graph->parameterized;

        if (is_number(rate)) {
            // Scalar: constant rate
            if (is_parameterized) {
                throw std::invalid_argument(
                    "Graph is parameterized. add_aux_vertex() requires array of coefficients, not scalar. "
                    "Example: v.add_aux_vertex([2.0, 1.0])"
                );
            }
            double rate_val = rate.cast<double>();
            return self.add_aux_vertex(rate_val);

        } else if (py::isinstance<py::list>(rate) || py::isinstance<py::array>(rate)) {
            // Array: parameterized rate
            if (!is_parameterized) {
                throw std::invalid_argument(
                    "Graph is not parameterized. add_aux_vertex() requires scalar rate, not array. "
                    "Example: v.add_aux_vertex(3.0)"
                );
            }
            std::vector<double> rate_coeffs = rate.cast<std::vector<double>>();
            if (rate_coeffs.empty()) {
                throw std::invalid_argument("Rate coefficients cannot be empty");
            }
            return self.add_aux_vertex(rate_coeffs);

        } else {
            throw std::invalid_argument(
                "add_aux_vertex() expects either a scalar (float/int) or array-like (list/ndarray) argument"
            );
        }
    }, py::arg("rate"), py::return_value_policy::reference_internal, R"delim(
Add an auxiliary vertex with all-zero state for discrete graphs.

Creates a new vertex with state [0, 0, ..., 0] and adds two edges:
1. From aux vertex to this vertex with constant weight 1.0
2. From this vertex to aux vertex with the given rate

Auxiliary vertices are typically used in discrete graphs to model intermediate
states and should be skipped during parameter updates.

Parameters
----------
rate : float or array-like
    If graph.parameterized() is True: coefficient vector (e.g., [2.0, 1.0])
    If graph.parameterized() is False: constant rate (e.g., 3.0)

Returns
-------
Vertex
    The created auxiliary vertex (with all-zero state)

Raises
------
ValueError
    If rate type doesn't match graph parameterization mode

Examples
--------
>>> # Non-parameterized graph
>>> g = phasic.Graph(2)
>>> v = g.find_or_create_vertex([1, 0])
>>> aux = v.add_aux_vertex(3.0)
>>> print(aux.state())  # [0, 0]

>>> # Parameterized graph: rate = 2.0*theta[0] + 1.0*theta[1]
>>> g = phasic.Graph(2)
>>> v1 = g.find_or_create_vertex([1, 0])
>>> v2 = g.find_or_create_vertex([2, 0])
>>> v1.add_edge(v2, [1.0, 0.0])  # Lock to parameterized mode
>>> aux = v1.add_aux_vertex([2.0, 1.0])
>>> print(aux.state())  # [0, 0]

Notes
-----
- The edge from aux to parent is always constant (weight 1.0)
- The edge from parent to aux matches the graph's parameterization mode
- Auxiliary vertices can be identified by their all-zero state
)delim")

    .def("add_edge_constant",
        [](phasic::Vertex& self, phasic::Vertex& to, double weight) {
            self.add_edge_constant(to, weight);
        },
        py::arg("to"), py::arg("weight"),
        R"delim(
Append a coefficient-less CONSTANT edge (self -> to), bypassing the
EDGE_MODE lock so it can coexist with parameterised edges. The weight is
fixed across update_weights(). This is the round-trip primitive used by
Graph.from_serialized to rebuild the aux back-edges of a discretize()/
joint-stop-prob parameterised graph; prefer add_edge()/add_aux_vertex_*
for normal construction.
)delim")
    .def("add_aux_vertex_constant",
        [](phasic::Vertex& self, double weight) -> phasic::Vertex {
            return self.add_aux_vertex_constant(weight);
        },
        py::arg("weight"),
        py::return_value_policy::reference_internal,
        R"delim(
Add an auxiliary vertex with both trapping-loop edges as
coefficient-less constant edges.

Like ``add_aux_vertex(rate)`` but works on **any** graph, including a
parameterised one, by constructing both directions of the v <-> aux
loop as edges with no coefficient vector. Such edges are skipped by
``ptd_graph_update_weights`` (see ``src/c/phasic.c`` around L4435), so
the trapping rate is decoupled from theta.

This is the right primitive when you need a structural trapping loop
on a parameterised graph and you do **not** want the loop's rate to
depend on theta. The motivating use case is ``joint_stop_prob_graph``,
where t-vertex <-> aux loops on a parameterised JSP graph would
otherwise inflate the maximum exit rate proportionally to any
per-observation theta scaling (e.g. ``exposure``), causing the
uniformization auto-granularity to balloon and the daisy-chain FFI to
slow to a crawl.

Parameters
----------
weight : float
    Strictly-positive constant weight applied to BOTH edges
    (v -> aux and aux -> v). Typical value: 1.0.

Returns
-------
Vertex
    The created auxiliary vertex (state ``[0, ..., 0]``).

Raises
------
ValueError
    If ``weight`` is not a strictly-positive number.

Notes
-----
- Both edges have ``coefficients_length == 0`` and constant ``weight``.
- ``update_weights`` does not rescale these edges.
- The aux vertex is identified by its all-zero state, like
  ``add_aux_vertex``.
)delim")

    .def("__repr__",
      [](phasic::Vertex &v) {

        std::ostringstream s;
        s << "(";
        std::vector<int> state = v.state();
        for (auto i(state.begin()); i != state.end(); i++) {
            if (state.begin() != i) s << ",";
            s << *i;
        }
        s << ")";
        return s.str();
      }, R"delim(
String representation of the vertex showing its state.

Returns
-------
str
    State as comma-separated integers in parentheses, e.g., "(1,2,0)".
      )delim")

    .def("index",
        [](phasic::Vertex &v) {
          int idx = v.vertex->index; // why is index not already an int?
          return  idx;
        }, py::return_value_policy::copy, R"delim(
Get the vertex index in the parent graph.

Returns
-------
int
    Zero-based index of this vertex in the graph.
        )delim")

    .def("add_edge_parameterized",
        [](phasic::Vertex& self, phasic::Vertex& to, double weight, std::vector<double> edge_state) {
            // Issue deprecation warning
            py::module_ warnings = py::module_::import("warnings");
            py::object DeprecationWarning = py::module_::import("builtins").attr("DeprecationWarning");
            warnings.attr("warn")(
                "add_edge_parameterized() is deprecated. Use add_edge(to, [coefficients]) instead.",
                DeprecationWarning
            );

            // Call the underlying method
            self.add_edge_parameterized(to, weight, edge_state);
        },
        py::arg("to"), py::arg("weight"), py::arg("edge_state"),
        R"delim(
      DEPRECATED: Use add_edge(to, [coefficients]) instead.

      Adds a parameterized edge between two vertices in the graph.
      The graph represents transitions between states as a weighted directed edge between two vertices.

      Parameters
      ----------
      to : Vertex
          The target vertex.
      weight : float
          The base weight of the edge, i.e., the transition rate.
      edge_state : list of float or ndarray
          Associate a numeric vector to an edge, for faster computations of moments when weights are changed.

      See Also
      --------
      add_edge

      Examples
      --------
      >>> graph = Graph(4)
      >>> vertex_a = graph.find_or_create_vertex([1,2,1,0])
      >>> vertex_b = graph.find_or_create_vertex([2,0,1,0])
      >>> vertex_a.add_edge(vertex_b, 1.5)
      )delim")

    .def("state",
        [](phasic::Vertex &v) {
          // to make it return np.array instead of list without copying data
          auto a = new std::vector<int>(v.state());
          auto capsule = py::capsule(a, [](void *a) { delete reinterpret_cast<std::vector<int>*>(a); });
          return py::array(a->size(), a->data(), capsule);
        }, py::return_value_policy::copy,
        R"delim(
Get the state vector of this vertex.

Returns
-------
ndarray
    Integer array representing the state (zero-copy).
      )delim")

    // .def("state", &phasic::Vertex::state, 
    //   py::return_value_policy::reference_internal, R"delim(

    //   )delim")
      
    .def("edges", &phasic::Vertex::edges,
      py::return_value_policy::reference_internal, R"delim(
    Returns the out-going edges of this vertex.

    Returns a list of edges added by add_edge().

    Returns
    -------
    list of Edge
        A list of out-going edges.
      )delim")

    .def("parameterized_edges", &phasic::Vertex::parameterized_edges,
      py::return_value_policy::reference_internal, R"delim(
    Returns the out-going parameterized edges of this vertex.

    Returns a list of parameterized edges added by add_edge() with coefficient vectors.

    Returns
    -------
    list of ParameterizedEdge
        A list of out-going parameterized edges.
      )delim")

    .def(py::self == py::self)
    .def("__assign__", [](phasic::Vertex &v, const phasic::Vertex &o) {
          return v = o;
    }, py::is_operator(),
    py::return_value_policy::move, R"delim(
Assignment operator for Vertex objects.

Parameters
----------
other : Vertex
    The vertex to assign from.

Returns
-------
Vertex
    Reference to this vertex.
      )delim")
      
    // .def("c_vertex", &phasic::Vertex::c_vertex, R"delim(

    //   )delim")
      
    .def("rate", &phasic::Vertex::rate,
      py::return_value_policy::reference_internal, R"delim(
Get the total exit rate from this vertex.

The sum of all outgoing edge weights.

Returns
-------
float
    Total rate of leaving this vertex.
      )delim")

    .def("edges_length", &phasic::Vertex::edges_length,
      py::return_value_policy::reference_internal, R"delim(
Get the number of outgoing edges from this vertex.

Returns
-------
int
    Number of edges leaving this vertex.
      )delim")

    .def("is_aux", &phasic::Vertex::is_aux, R"delim(
Check if this vertex is an auxiliary vertex.

Auxiliary vertices are created by add_aux_vertex() and have special
semantics (e.g., their return edge is always constant weight 1.0).

Returns
-------
bool
    True if vertex is auxiliary, False otherwise.

Examples
--------
>>> g = phasic.Graph(2)
>>> v = g.find_or_create_vertex([1, 0])
>>> v.is_aux()
False
>>> aux = v.add_aux_vertex(2.0)
>>> aux.is_aux()
True
      )delim")

    .def("set_aux", &phasic::Vertex::set_aux, py::arg("value"), R"delim(
Mark or unmark this vertex as auxiliary.

Parameters
----------
value : bool
    True to mark as auxiliary, False to unmark.

Examples
--------
>>> g = phasic.Graph(2)
>>> v = g.find_or_create_vertex([1, 0])
>>> v.set_aux(True)
>>> v.is_aux()
True
      )delim")

    ;

  py::class_<phasic::Edge>(m, "Edge", R"delim(
Represents a directed edge between two vertices in a phase-type graph.

Each edge has a weight (transition rate) and points to a target vertex.
      )delim")

      .def("__repr__",
        [](phasic::Edge &e) {
          std::ostringstream s;
          s << "" << e.weight() << "-(";
          std::vector<int> state = e.to().state();
          for (auto i(state.begin()); i != state.end(); i++) {
              if (state.begin() != i) s << ",";
              s << *i;
          }
          s << ")";
          return s.str();
        }, R"delim(
String representation showing edge weight and target state.

Returns
-------
str
    Format: "weight-(state)", e.g., "3.5-(1,0,2)".
        )delim")

    .def(py::init(&phasic::Edge::init_factory), R"delim(
Create an Edge object (internal use).

Users should use Vertex.add_edge() instead.
      )delim")
      
    .def("to", &phasic::Edge::to,
      py::return_value_policy::reference_internal, R"delim(
Get the target vertex of this edge.

Returns
-------
Vertex
    The vertex this edge points to.
      )delim")

    .def("weight", &phasic::Edge::weight,
      py::return_value_policy::reference_internal, R"delim(
Get the weight (transition rate/probability) of this edge.

Returns
-------
float
    The edge weight.
      )delim")

    .def("coefficients_length", &phasic::Edge::coefficients_length, R"delim(
Get the number of coefficients in this edge's coefficient vector.

A return value of 0 indicates a coefficient-less *constant* edge whose
weight is hardcoded and never rescaled by ``update_weights``. Such
edges are created internally by ``add_aux_vertex_constant`` (the t-aux
trapping loop on parameterised joint-stop-prob graphs).

Returns
-------
int
    Number of coefficients (0 for constant edges).
      )delim")

    .def("update_to", &phasic::Edge::update_to, R"delim(
Update the target vertex of this edge.

Parameters
----------
to : Vertex
    New target vertex.
      )delim")

    .def("update_weight", &phasic::Edge::update_weight, R"delim(
Update the weight of this edge.

Parameters
----------
weight : float
    New edge weight.
      )delim")

    .def("__assign__", [](phasic::Edge &e, const phasic::Edge &o) {
          return e = o;
    }, py::is_operator(), R"delim(
Assignment operator for Edge objects.

Parameters
----------
other : Edge
    The edge to assign from.

Returns
-------
Edge
    Reference to this edge.
      )delim")
      
    ;

  py::class_<phasic::ParameterizedEdge>(m, "ParameterizedEdge", R"delim(
Represents a parameterized edge with coefficient vector.

The edge weight is computed as dot(coefficients, theta) where theta is the parameter vector.
      )delim")

    .def(py::init(&phasic::ParameterizedEdge::init_factory), R"delim(
Create a ParameterizedEdge object (internal use).

Users should use Vertex.add_edge(to, [coefficients]) instead.
      )delim")

    .def("to", &phasic::ParameterizedEdge::to,
      py::return_value_policy::reference_internal, R"delim(
Get the target vertex of this edge.

Returns
-------
Vertex
    The vertex this edge points to.
      )delim")

    .def("weight", &phasic::ParameterizedEdge::weight,
      py::return_value_policy::reference_internal, R"delim(
Get the current weight of this edge.

The weight is updated when Graph.update_weights() is called.

Returns
-------
float
    The current edge weight.
      )delim")

    .def("edge_state", &phasic::ParameterizedEdge::edge_state,
      py::arg("requested_length"),
      R"delim(
Get the coefficient vector for this parameterized edge.

Parameters
----------
requested_length : int
    Number of coefficients to return. If greater than the actual number
    of coefficients stored, returns an empty list.

Returns
-------
list of float
    Coefficient vector used to compute weight as dot(coefficients, theta).
      )delim")

    .def("coefficients_length", &phasic::ParameterizedEdge::coefficients_length,
      R"delim(
Get the length of the coefficient vector for this edge.

Returns
-------
int
    Number of coefficients stored in this edge.
      )delim")

    .def("__assign__", [](phasic::ParameterizedEdge &e, const phasic::ParameterizedEdge &o) {
          return e = o;
    }, py::is_operator(), py::return_value_policy::move, R"delim(
Assignment operator for ParameterizedEdge objects.

Parameters
----------
other : ParameterizedEdge
    The edge to assign from.

Returns
-------
ParameterizedEdge
    Reference to this edge.
      )delim")
      
    ;

  py::class_<phasic::PhaseTypeDistribution>(m, "PhaseTypeDistribution", R"delim(
Matrix representation of a phase-type distribution.

Contains the sub-intensity matrix, initial probability vector, and vertex states.
      )delim")

    .def(py::init(&phasic::PhaseTypeDistribution::init_factory), R"delim(
Create a PhaseTypeDistribution object.

Use Graph.as_matrices() to convert from graph representation.
      )delim")

    // .def("c_distribution", &phasic::PhaseTypeDistribution::c_distribution, R"delim(

    //   )delim")

    .def_readwrite("length", &phasic::PhaseTypeDistribution::length,
      py::return_value_policy::reference_internal, R"delim(
Number of transient states in the distribution.

Returns
-------
int
    Length of the initial probability vector.
      )delim")

    .def_readwrite("vertices", &phasic::PhaseTypeDistribution::vertices,
       py::return_value_policy::reference_internal, R"delim(
List of vertices in the distribution.

Returns
-------
list of Vertex
    Vertices corresponding to transient states.
      )delim")      
    ;


  py::class_<phasic::AnyProbabilityDistributionContext>(m, "AnyProbabilityDistributionContext", R"delim(
Base class for probability distribution contexts (continuous or discrete).

Provides methods for computing PDFs, CDFs, and stepping through the distribution.
      )delim")

    .def(py::init<>(), R"delim(
Create an empty probability distribution context.
      )delim")

    .def("is_discrete", &phasic::AnyProbabilityDistributionContext::is_discrete,
      py::return_value_policy::copy, R"delim(
Check if this is a discrete distribution context.

Returns
-------
bool
    True for discrete, False for continuous.
      )delim")

    .def("step", &phasic::AnyProbabilityDistributionContext::step,

      py::return_value_policy::copy, R"delim(
Perform one time step in the distribution.

Advances the internal state for iterative computation.
      )delim")

    .def("pmf", &phasic::AnyProbabilityDistributionContext::pmf,
      py::return_value_policy::copy, R"delim(
Get current probability mass function value (discrete distributions only).

Returns
-------
float
    PMF at current time/jump.
      )delim")

    .def("pdf", &phasic::AnyProbabilityDistributionContext::pdf,
      py::return_value_policy::copy, R"delim(
Get current probability density function value (continuous distributions only).

Returns
-------
float
    PDF at current time.
      )delim")

    .def("cdf", &phasic::AnyProbabilityDistributionContext::cdf,
      py::return_value_policy::copy, R"delim(
Get current cumulative distribution function value.

Returns
-------
float
    CDF at current time/jump.
      )delim")

    .def("time", &phasic::AnyProbabilityDistributionContext::time,
      py::return_value_policy::copy, R"delim(
Get current time (continuous distributions only).

Returns
-------
float
    Current time value.
      )delim")

    .def("jumps", &phasic::AnyProbabilityDistributionContext::jumps,
      py::return_value_policy::copy, R"delim(
Get current number of jumps (discrete distributions only).

Returns
-------
int
    Current jump count.
      )delim")

    .def("stop_probability", &phasic::AnyProbabilityDistributionContext::stop_probability,
      py::return_value_policy::copy, R"delim(
Get stopping probability at each vertex.

Returns
-------
list of float
    Probability of being at each vertex at current time/jump.
      )delim")

    .def("accumulated_visits", &phasic::AnyProbabilityDistributionContext::accumulated_visits,
      py::return_value_policy::copy, R"delim(
Get accumulated visit counts for each vertex.

Returns
-------
list of float
    Expected number of visits to each vertex.
      )delim")
      
    .def("accumulated_visiting_time",
      [](phasic::AnyProbabilityDistributionContext &context) {
        // to make it return np.array instead of list without copying data
        auto a = new std::vector<long double>(context.accumulated_visiting_time());
        auto capsule = py::capsule(a, [](void *a) { delete reinterpret_cast<std::vector<long double>*>(a); });
        return py::array(a->size(), a->data(), capsule);
      }, py::return_value_policy::copy,
      R"delim(
Get accumulated visiting time for each vertex.

Returns
-------
ndarray
    Expected time spent at each vertex (zero-copy).
      )delim")
  
    ;


  py::class_<phasic::ProbabilityDistributionContext>(m, "ProbabilityDistributionContext", R"delim(
Context for iterative computation of continuous phase-type distributions.

Maintains internal state for stepping through time and computing PDF/CDF values incrementally.
      )delim")

    .def(py::init(&phasic::ProbabilityDistributionContext::init_factory),
      py::return_value_policy::reference_internal, R"delim(
Create a ProbabilityDistributionContext for a graph.

Use Graph.distribution_context(granularity) instead.
        )delim")
        


      
      



    .def("step", &phasic::ProbabilityDistributionContext::step, 
      py::return_value_policy::copy, R"delim(
      Performs one step in the probability distribution context for the phase-type distribution.
      This allows the user to step through the distribution, computing e.g. the time-inhomogeneous distribution function or the expectation of a multivariate phase-type distribution.
      *Mutates* the context.

      See Also
      --------
      distribution_context
      )delim")
      
    .def("pdf", &phasic::ProbabilityDistributionContext::pdf, 
      py::return_value_policy::copy, R"delim(
      Returns the PDF for the current probability distribution context for the phase-type distribution.

      This allows the user to step through the distribution, computing e.g. the time-inhomogeneous distribution function or the expectation of a multivariate phase-type distribution.

      See Also
      --------
      distribution_context

      Returns
      -------
      float
          The PDF value at the current time.

      )delim")

    .def("cdf", &phasic::ProbabilityDistributionContext::cdf,
      py::return_value_policy::copy, R"delim(
      Returns the CDF for the current probability distribution context for the phase-type distribution.

      This allows the user to step through the distribution, computing e.g. the time-inhomogeneous distribution function or the expectation of a multivariate phase-type distribution.

      See Also
      --------
      distribution_context

      Returns
      -------
      float
          The CDF value at the current time.


      )delim")

    .def("time", &phasic::ProbabilityDistributionContext::time,
      py::return_value_policy::copy, R"delim(
      Returns the time for the current probability distribution context for the phase-type distribution.

      See Also
      --------
      distribution_context

      Returns
      -------
      float
          The current time in the distribution context.


      )delim")
      
    .def("stop_probability", &phasic::ProbabilityDistributionContext::stop_probability,
      py::return_value_policy::copy, R"delim(
        Get stopping probability at each vertex.

        Returns
        -------
        list of float
            Probability of being at each vertex at current time/jump.
      )delim")

    .def("accumulated_visiting_time",
      [](phasic::ProbabilityDistributionContext &context) {
        // to make it return np.array instead of list without copying data
        auto a = new std::vector<long double>(context.accumulated_visiting_time());
        auto capsule = py::capsule(a, [](void *a) { delete reinterpret_cast<std::vector<long double>*>(a); });
        return py::array(a->size(), a->data(), capsule);
      }, py::return_value_policy::copy,
      R"delim(
        Get accumulated visiting time for each vertex.

        Returns
        -------
        ndarray
            Expected time spent at each vertex (zero-copy).
      )delim")
  
    ;


  py::class_<phasic::DPHProbabilityDistributionContext>(m, "DPHProbabilityDistributionContext", R"delim(

      )delim")
      
    .def(py::init(&phasic::DPHProbabilityDistributionContext::init_factory), R"delim(

      )delim")
      
    .def("step", &phasic::DPHProbabilityDistributionContext::step, 
      py::return_value_policy::copy, R"delim(
      Performs one jump in the probability distribution context for the discrete phase-type distribution.

      This allows the user to step through the distribution, computing e.g. the
      time-inhomogeneous distribution function or the expectation of a multivariate discrete phase-type distribution.
      *Mutates* the context.

      See Also
      --------
      distribution_context_discrete
      )delim")
      
    .def("pmf", &phasic::DPHProbabilityDistributionContext::pmf, 
      py::return_value_policy::copy, R"delim(
      Returns the PMF for the current probability distribution context for the discrete phase-type distribution.

      This allows the user to step through the distribution, computing e.g. the time-inhomogeneous distribution function or the expectation of a discrete multivariate phase-type distribution.

      See Also
      --------
      distribution_context_discrete

      Returns
      -------
      float
          The PMF value at the current number of jumps.
      )delim")
      
    .def("cdf", &phasic::DPHProbabilityDistributionContext::cdf, 
      py::return_value_policy::copy, R"delim(
      Returns the CDF for the current probability distribution context for the discrete phase-type distribution.

      This allows the user to step through the distribution, computing e.g. the time-inhomogeneous distribution function or the expectation of a discrete multivariate phase-type distribution.

      See Also
      --------
      distribution_context_discrete

      Returns
      -------
      float
          The CDF value at the current number of jumps.
      )delim")
      
    .def("jumps", &phasic::DPHProbabilityDistributionContext::jumps, 
      py::return_value_policy::copy, R"delim(
      Returns the number of jumps for the current probability distribution context for the discrete phase-type distribution.

      See Also
      --------
      distribution_context_discrete

      Returns
      -------
      int
          The current number of jumps in the distribution context.


      )delim")

    .def("stop_probability", &phasic::DPHProbabilityDistributionContext::stop_probability,
      py::return_value_policy::copy, R"delim(
        Get stopping probability at each vertex.

        Returns
        -------
        list of float
            Probability of being at each vertex at current time/jump.
      )delim")

    .def("accumulated_visits", &phasic::DPHProbabilityDistributionContext::accumulated_visits,
      py::return_value_policy::copy, R"delim(
        Get accumulated visit counts for each vertex.

        Returns
        -------
        list of float
            Expected number of visits to each vertex.
      )delim")
  
    ;


  // ============================================================================
  // FFI Support for User-Defined C++ Models
  // ============================================================================
  // This allows users to load C++ model builders and get back Python Graph objects
  // which can be reused without rebuilding

  m.def("load_cpp_builder", [](const std::string& cpp_file) -> py::object {
      // Disabled until refactor phase 12 (master plan row 12; OI-089, OI-116):
      // raise before anything is read, written, compiled or loaded. The old
      // body below is kept, unreachable, for phase 12 (sub-plan p0d, D-1).
      PyErr_SetString(PyExc_NotImplementedError, kLoadCppBuilderDisabled);
      throw py::error_already_set();

      // Compile the C++ file to a shared library
      std::string pkg_dir = std::string(__FILE__);
      size_t pos = pkg_dir.rfind("/src/cpp/");
      if (pos != std::string::npos) {
          pkg_dir = pkg_dir.substr(0, pos);
      }

      // Read the source to generate a hash
      std::ifstream file(cpp_file);
      if (!file.is_open()) {
          throw std::runtime_error("Cannot open file: " + cpp_file);
      }
      std::stringstream buffer;
      buffer << file.rdbuf();
      std::string source_code = buffer.str();
      file.close();

      // Check if it implements build_model
      if (source_code.find("build_model") == std::string::npos) {
          throw std::runtime_error("C++ file must implement: phasic::Graph build_model(const double* theta, int n_params)");
      }

      // Create a hash for caching
      std::hash<std::string> hasher;
      size_t source_hash = hasher(source_code);
      std::string lib_file = "/tmp/ptd_builder_" + std::to_string(source_hash) + ".so";

      // Check if already compiled
      std::ifstream lib_check(lib_file);
      if (!lib_check.good()) {
          // Need to compile
          // Create wrapper that includes the user's code
          std::string wrapper_file = "/tmp/ptd_wrapper_" + std::to_string(source_hash) + ".cpp";
          std::ofstream wrapper(wrapper_file);
          wrapper << "#include \"phasiccpp.h\"\n";
          wrapper << "#include <vector>\n";
          wrapper << "#include \"" << cpp_file << "\"\n\n";
          wrapper << "extern \"C\" {\n";
          wrapper << "    void* build_graph_ffi(const double* theta, int n_params) {\n";
          wrapper << "        phasic::Graph* g = new phasic::Graph(build_model(theta, n_params));\n";
          wrapper << "        g->normalize();\n";
          wrapper << "        return static_cast<void*>(g);\n";
          wrapper << "    }\n";
          wrapper << "    void free_graph_ffi(void* graph) {\n";
          wrapper << "        delete static_cast<phasic::Graph*>(graph);\n";
          wrapper << "    }\n";
          wrapper << "}\n";
          wrapper.close();

          // Compile
          std::string compile_cmd = "g++ -O3 -fPIC -shared -std=c++14 ";
          compile_cmd += "-I" + pkg_dir + " ";
          compile_cmd += "-I" + pkg_dir + "/api/cpp ";
          compile_cmd += "-I" + pkg_dir + "/api/c ";
          compile_cmd += "-I" + pkg_dir + "/include ";
          compile_cmd += wrapper_file + " ";
          compile_cmd += pkg_dir + "/src/cpp/phasiccpp.cpp ";
          compile_cmd += pkg_dir + "/src/c/phasic.c ";
          compile_cmd += "-o " + lib_file + " 2>&1";

          FILE* pipe = popen(compile_cmd.c_str(), "r");
          if (!pipe) {
              std::remove(wrapper_file.c_str());
              throw std::runtime_error("Failed to compile C++ model");
          }

          char compile_buffer[256];
          std::string compile_output;
          while (fgets(compile_buffer, sizeof(compile_buffer), pipe) != nullptr) {
              compile_output += compile_buffer;
          }

          int compile_result = pclose(pipe);
          std::remove(wrapper_file.c_str());

          if (compile_result != 0) {
              throw std::runtime_error("Compilation failed: " + compile_output);
          }
      }

      // Load the library (platform-specific)
#ifdef _WIN32
      HMODULE lib_handle = LoadLibraryA(lib_file.c_str());
      if (!lib_handle) {
          throw std::runtime_error("Failed to load library (Windows error: " + std::to_string(GetLastError()) + ")");
      }

      // Get the build function
      typedef void* (*BuildFunc)(const double*, int);
      BuildFunc build_ffi = (BuildFunc)GetProcAddress(lib_handle, "build_graph_ffi");

      typedef void (*FreeFunc)(void*);
      FreeFunc free_ffi = (FreeFunc)GetProcAddress(lib_handle, "free_graph_ffi");

      if (!build_ffi || !free_ffi) {
          FreeLibrary(lib_handle);
          throw std::runtime_error("Failed to find functions in library");
      }
#else
      void* lib_handle = dlopen(lib_file.c_str(), RTLD_NOW | RTLD_LOCAL);
      if (!lib_handle) {
          throw std::runtime_error("Failed to load library: " + std::string(dlerror()));
      }

      // Get the build function
      typedef void* (*BuildFunc)(const double*, int);
      BuildFunc build_ffi = (BuildFunc)dlsym(lib_handle, "build_graph_ffi");

      typedef void (*FreeFunc)(void*);
      FreeFunc free_ffi = (FreeFunc)dlsym(lib_handle, "free_graph_ffi");

      if (!build_ffi || !free_ffi) {
          dlclose(lib_handle);
          throw std::runtime_error("Failed to find functions in library");
      }
#endif

      // Return a Python function that builds and returns Graph objects
      return py::cpp_function([build_ffi, free_ffi](py::array_t<double> theta) -> phasic::Graph {
          auto buf = theta.request();
          double* theta_ptr = static_cast<double*>(buf.ptr);
          int n_params = buf.size;

          // Build the graph
          void* graph_ptr = build_ffi(theta_ptr, n_params);

          // Copy the graph (to avoid memory issues)
          phasic::Graph result = *static_cast<phasic::Graph*>(graph_ptr);

          // Free the original
          free_ffi(graph_ptr);

          return result;
      }, py::return_value_policy::copy);

  }, py::arg("cpp_file"), R"delim(
      Disabled until refactor phase 12: always raises NotImplementedError.

      load_cpp_builder is disabled until refactor phase 12 (user C++ models,
      OI-089): it loaded a library from a predictable /tmp path and passed
      graph structs between two compiled copies of phasic, which can corrupt
      memory. For C++ models use Graph.pmf_from_cpp(cpp_file), which compiles
      and evaluates the model inside its own library.

      Former behaviour (phase 12 restores it in a safe form)
      ------------------------------------------------------
      Load a C++ model builder from a file and return a Python function that builds Graph objects.

      The C++ file should include "user_model.h" and implement:
      Graph build_model(const float* theta, int n_params);

      Parameters
      ----------
      cpp_file : str
          Path to the C++ file containing the build_model function

      Returns
      -------
      callable
          A Python function that takes parameters and returns a Graph object.
          The returned Graph can be used multiple times without rebuilding.

      Example
      -------
      >>> from phasic.phasic_pybind import load_cpp_builder
      >>> builder = load_cpp_builder("examples/user_models/simple_exponential.cpp")
      >>> graph = builder(np.array([1.0]))  # Build graph with rate=1.0
      >>> pdf1 = graph.pdf(0.5)  # Use graph
      >>> pdf2 = graph.pdf(1.0)  # Reuse same graph, no rebuild!
      >>> graph2 = builder(np.array([2.0]))  # Build new graph with different params
      )delim");

  // ============================================================================
  // Parameterized Graph Module for JAX FFI
  // ============================================================================

  py::module_ param_module = m.def_submodule("parameterized",
      R"delim(
      Parameterized graph utilities for efficient JAX FFI integration.

      This submodule provides the GraphBuilder class which enables efficient
      batch processing of parameterized phase-type distributions. The graph
      structure is parsed once, then rapidly rebuilt with different parameter
      values.
      )delim");

  py::class_<phasic::parameterized::GraphBuilder>(param_module, "GraphBuilder",
      R"delim(
      GraphBuilder: Efficient parameterized graph construction and computation.

      Separates graph structure (topology) from parameters (theta values) for
      efficient batch processing. The structure is parsed once from JSON, then
      graphs can be rapidly built with different theta values.

      Features:
      - Build graphs with different parameters without re-parsing structure
      - Compute PMF/PDF (continuous and discrete modes)
      - Compute distribution moments
      - Combined PMF+moments computation (efficient for SVGD)
      - Automatic GIL release during C++ computation (thread-safe)

      Thread-safety: Each GraphBuilder instance is NOT thread-safe. Create
      separate instances for concurrent access, or use external synchronization.

      Examples
      --------
      >>> import json
      >>> import numpy as np
      >>> from phasic import Graph
      >>> from phasic.phasic_pybind import parameterized
      >>>
      >>> # Build a parameterized graph in Python
      >>> graph = Graph(...)  # Your parameterized graph
      >>> structure_json = json.dumps(graph.serialize())
      >>>
      >>> # Create GraphBuilder
      >>> builder = parameterized.GraphBuilder(structure_json)
      >>>
      >>> # Compute moments for different theta values
      >>> theta1 = np.array([0.5, 0.8])
      >>> moments1 = builder.compute_moments(theta1, nr_moments=2)
      >>>
      >>> theta2 = np.array([0.7, 1.0])
      >>> moments2 = builder.compute_moments(theta2, nr_moments=2)
      >>>
      >>> # Compute PMF (continuous mode)
      >>> times = np.linspace(0.1, 5.0, 50)
      >>> pmf = builder.compute_pmf(theta1, times, discrete=False)
      >>>
      >>> # Combined computation (most efficient for SVGD)
      >>> pmf, moments = builder.compute_pmf_and_moments(
      ...     theta1, times, nr_moments=2, discrete=False
      ... )
      )delim")

      .def(py::init<const std::string&>(),
          py::arg("structure_json"),
          R"delim(
          Construct GraphBuilder from JSON-serialized graph structure.

          Parameters
          ----------
          structure_json : str
              JSON string from Graph.serialize() containing graph structure

          Raises
          ------
          RuntimeError
              If JSON is malformed or required fields are missing
          )delim")

      .def("compute_moments",
          &phasic::parameterized::GraphBuilder::compute_moments,
          py::arg("theta"),
          py::arg("nr_moments"),
          R"delim(
          Compute distribution moments: E[T^k] for k=1,2,...,nr_moments.

          Parameters
          ----------
          theta : numpy.ndarray
              Parameter array, shape (n_params,)
          nr_moments : int
              Number of moments to compute

          Returns
          -------
          numpy.ndarray
              Moments array, shape (nr_moments,)
              Contains [E[T], E[T^2], ..., E[T^nr_moments]]

          Notes
          -----
          GIL is released during C++ computation, enabling true parallelization
          when called from multiple Python threads.

          Examples
          --------
          >>> moments = builder.compute_moments(np.array([0.8]), nr_moments=3)
          >>> mean = moments[0]
          >>> variance = moments[1] - moments[0]**2
          )delim")

      .def("compute_pmf",
          &phasic::parameterized::GraphBuilder::compute_pmf,
          py::arg("theta"),
          py::arg("times"),
          py::arg("discrete") = false,
          py::arg("granularity") = 100,
          R"delim(
          Compute PMF (discrete) or PDF (continuous) values.

          Parameters
          ----------
          theta : numpy.ndarray
              Parameter array, shape (n_params,)
          times : numpy.ndarray
              Time points (continuous) or jump counts (discrete), shape (n_times,)
          discrete : bool, default=False
              If True, compute DPH (discrete phase-type)
              If False, compute PDF (continuous phase-type)
          granularity : int, default=100
              Discretization granularity for PDF computation (ignored for DPH)

          Returns
          -------
          numpy.ndarray
              PMF/PDF values, shape (n_times,)

          Notes
          -----
          GIL is released during computation for true parallelization.

          Examples
          --------
          >>> # Continuous PDF
          >>> times = np.linspace(0.1, 5.0, 50)
          >>> pdf = builder.compute_pmf(theta, times, discrete=False)
          >>>
          >>> # Discrete PMF
          >>> jumps = np.array([1, 2, 3, 4, 5])
          >>> pmf = builder.compute_pmf(theta, jumps, discrete=True)
          )delim")

      .def("compute_pmf_and_moments",
          &phasic::parameterized::GraphBuilder::compute_pmf_and_moments,
          py::arg("theta"),
          py::arg("times"),
          py::arg("nr_moments"),
          py::arg("discrete") = false,
          py::arg("granularity") = 100,
          py::arg("rewards") = py::none(),
          R"delim(
          Compute both PMF and moments efficiently in a single pass.

          More efficient than calling compute_pmf() and compute_moments()
          separately because the graph is built only once.

          Parameters
          ----------
          theta : numpy.ndarray
              Parameter array, shape (n_params,)
          times : numpy.ndarray
              Time points or jump counts, shape (n_times,)
          nr_moments : int
              Number of moments to compute
          discrete : bool, default=False
              If True, use DPH mode; if False, use PDF mode
          granularity : int, default=100
              Discretization granularity for PDF (ignored for DPH)
          rewards : numpy.ndarray or None, default=None
              Optional reward vector (one per vertex). If None, computes standard moments E[T^k].
              If provided, computes reward-transformed moments E[R·T^k].

          Returns
          -------
          tuple of (numpy.ndarray, numpy.ndarray)
              (pmf_values, moments)
              - pmf_values: shape (n_times,)
              - moments: shape (nr_moments,)

          Notes
          -----
          Primary use case: SVGD with moment-based regularization.
          GIL is released during computation.

          Examples
          --------
          >>> pmf, moments = builder.compute_pmf_and_moments(
          ...     theta, times, nr_moments=2, discrete=False
          ... )
          >>> # Use pmf for likelihood, moments for regularization
          )delim")

      .def("compute_pmf_moments_and_cdf_zero",
          &phasic::parameterized::GraphBuilder::compute_pmf_moments_and_cdf_zero,
          py::arg("theta"),
          py::arg("times"),
          py::arg("nr_moments"),
          py::arg("discrete") = false,
          py::arg("granularity") = 100,
          py::arg("rewards") = py::none(),
          R"delim(
          Compute PMF/PDF, moments, and the atomic mass at r = 0 on
          the reward-transformed distribution, in a single pass.

          Identical to compute_pmf_and_moments() but additionally
          returns a per-feature ``cdf_zero`` that equals
          ``g.reward_transform(rewards).cdf(0)`` (continuous) or
          ``g.reward_transform(rewards).dph_cdf(0)`` (discrete).

          Used by the zero-inflated likelihood term in Graph.svgd to
          avoid a redundant backward_probabilities solve per
          particle.

          Returns
          -------
          tuple of (numpy.ndarray, numpy.ndarray, numpy.ndarray)
              (pmf_values, moments, cdf_zero)
              - pmf_values: shape (n_times,) for 1D rewards,
                (n_times, n_features) for 2D rewards.
              - moments: shape (nr_moments,) or (n_features, nr_moments).
              - cdf_zero: shape (1,) for 1D/no rewards, (n_features,)
                for 2D rewards.
          )delim")

      .def("compute_pmf_multivariate",
          &phasic::parameterized::GraphBuilder::compute_pmf_multivariate,
          py::arg("theta"),
          py::arg("times"),
          py::arg("rewards"),
          py::arg("discrete") = false,
          py::arg("granularity") = 100,
          py::arg("compute_joint") = false,
          R"delim(
          Compute multivariate PMF/PDF for multiple feature dimensions.

          NEW in v0.23.0: Native C++ support for multivariate observations.

          Supports two modes of operation:
          1. Sparse mode (compute_joint=false): Each feature dimension computed
             independently with its own reward vector. Zero entries in times array
             are treated as "no observation" and produce zero PDF.
          2. Joint mode (compute_joint=true): Computes joint PDF across features
             [NOT YET IMPLEMENTED - raises RuntimeError]

          Parameters
          ----------
          theta : numpy.ndarray
              Parameter array, shape (n_params,)
          times : numpy.ndarray
              Time points array, shape (n_times, n_features). Zero = no observation.
          rewards : numpy.ndarray
              Reward vectors, shape (n_vertices, n_features). Column j defines
              reward vector for feature dimension j.
          discrete : bool, default=False
              If True, compute DPH. If False, compute PDF.
          granularity : int, default=100
              Discretization granularity for PDF computation
          compute_joint : bool, default=False
              If True, compute joint PDF (raises error - not implemented).
              If False, compute independent PDFs per feature (sparse mode).

          Returns
          -------
          numpy.ndarray
              PDF/PMF values, shape (n_times, n_features).
              Zero wherever times[i,j] == 0.0 in sparse mode.

          Raises
          ------
          ValueError
              If dimensions of times and rewards do not match
          RuntimeError
              If compute_joint=True (joint PDF not yet implemented)

          Notes
          -----
          - GIL is released during C++ computation
          - Each feature is reward-transformed independently
          - Sparse observations: zero time → zero PDF
          - For validation: use n_features=1 and compare with compute_pmf()

          Examples
          --------
          >>> # Sparse observations (some features missing)
          >>> times = np.array([[1.5, 0.0],   # Only feature 0 observed
          ...                    [0.0, 2.1],   # Only feature 1 observed
          ...                    [1.2, 1.8]])  # Both features observed
          >>> rewards = np.array([[1.0, 0.5],  # (n_vertices, 2)
          ...                      [2.0, 1.0],
          ...                      [0.5, 2.0]])
          >>> pmf = builder.compute_pmf_multivariate(theta, times, rewards, discrete=False)
          >>> print(pmf.shape)  # (3, 2)
          >>> # pmf[0,0] != 0, pmf[0,1] == 0 (no observation)
          >>> # pmf[1,0] == 0, pmf[1,1] != 0
          >>> # pmf[2,0] != 0, pmf[2,1] != 0
          >>>
          >>> # Length-1 vectors (validate against compute_pmf)
          >>> times_1d = np.array([[1.5]])  # (1, 1)
          >>> rewards_1d = np.array([[1.0], [2.0], [0.5]])  # (n_vertices, 1)
          >>> pmf_multi = builder.compute_pmf_multivariate(theta, times_1d, rewards_1d)
          >>> # Should match compute_pmf after reward transform
          )delim")

      .def("compute_accumulated_visits_converged",
          &phasic::parameterized::GraphBuilder::compute_accumulated_visits_converged,
          py::arg("theta"),
          py::arg("vertex_indices"),
          py::arg("tolerance") = 1e-15,
          py::arg("max_iterations") = 10000,
          R"delim(
          Compute converged accumulated visits for specified vertices (joint index mode).

          For each vertex index, iterates accumulated_visits(jumps) until convergence,
          returning the limiting accumulated visits. This is used for joint index
          distributions where observed_data contains vertex indices rather than time values.

          Parameters
          ----------
          theta : ndarray
              Parameter vector of shape (param_length,)
          vertex_indices : ndarray of int
              Array of vertex indices to compute
          tolerance : float, default=1e-15
              Convergence tolerance for accumulated visits
          max_iterations : int, default=10000
              Maximum number of iterations before raising error

          Returns
          -------
          ndarray
              Array of converged accumulated visits, same shape as vertex_indices

          Raises
          ------
          RuntimeError
              If convergence not achieved within max_iterations for any vertex
          ValueError
              If any vertex index is out of range

          Examples
          --------
          >>> import numpy as np
          >>> from phasic.phasic_pybind import parameterized
          >>> builder = parameterized.GraphBuilder(structure_json)
          >>> theta = np.array([1.0, 0.5])
          >>> vertex_indices = np.array([0, 2, 3], dtype=np.int32)
          >>> converged_visits = builder.compute_accumulated_visits_converged(theta, vertex_indices)
          )delim")

      .def("build",
          [](phasic::parameterized::GraphBuilder& self, py::array_t<double> theta) {
              auto theta_buf = theta.request();
              if (theta_buf.ndim != 1) {
                  throw std::runtime_error("theta must be 1-dimensional");
              }
              const double* theta_ptr = static_cast<const double*>(theta_buf.ptr);
              size_t theta_len = theta_buf.shape[0];

              // Build and return Graph object
              return self.build(theta_ptr, theta_len);
          },
          py::arg("theta"),
          R"delim(
          Build a concrete graph instance with given parameter values.

          Parameters
          ----------
          theta : ndarray
              Parameter vector of shape (param_length,)

          Returns
          -------
          Graph
              Concrete graph instance with parameters applied

          Examples
          --------
          >>> import numpy as np
          >>> from phasic.phasic_pybind import parameterized
          >>> builder = parameterized.GraphBuilder(structure_json)
          >>> theta = np.array([1.0, 0.5])
          >>> graph = builder.build(theta)
          >>> sojourn_times = graph.expected_sojourn_time()
          )delim")

      .def_property_readonly("param_length",
          &phasic::parameterized::GraphBuilder::param_length,
          "Number of parameters (theta dimensions)")

      .def_property_readonly("vertices_length",
          &phasic::parameterized::GraphBuilder::vertices_length,
          "Number of vertices in graph")

      .def_property_readonly("state_length",
          &phasic::parameterized::GraphBuilder::state_length,
          "Dimension of state vectors");

  // ============================================================================
  // JAX FFI Handler Capsules (Phase 2)
  // ============================================================================

#ifdef HAVE_XLA_FFI
  param_module.def("get_compute_pmf_ffi_capsule", []() -> py::capsule {
      // Create handler on-demand (safe because JAX is already initialized)
      auto* handler = phasic::parameterized::CreateComputePmfHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI compute_pmf handler.

  This capsule can be registered with JAX using jax.ffi.register_ffi_target()
  AFTER JAX is fully initialized. This enables zero-copy, XLA-optimized PDF
  computation that can be parallelized by vmap/pmap for true multi-core usage.

  IMPORTANT: Must be called AFTER JAX initialization. The handler is created
  on-demand when this function is called, avoiding static initialization issues.

  Returns
  -------
  capsule
      PyCapsule containing pointer to XLA FFI handler

  Examples
  --------
  >>> import jax  # Initialize JAX FIRST
  >>> from phasic.phasic_pybind import parameterized
  >>> capsule = parameterized.get_compute_pmf_ffi_capsule()
  >>> jax.ffi.register_ffi_target("ptd_compute_pmf", capsule, platform="cpu")
  )delim");

  param_module.def("get_compute_moments_ffi_capsule", []() -> py::capsule {
      // Create handler on-demand (safe because JAX is already initialized)
      auto* handler = phasic::parameterized::CreateComputeMomentsHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI compute_moments handler.

  Returns
  -------
  capsule
      PyCapsule containing pointer to XLA FFI handler
  )delim");

  param_module.def("get_compute_pmf_and_moments_ffi_capsule", []() -> py::capsule {
      // Create handler on-demand (safe because JAX is already initialized)
      auto* handler = phasic::parameterized::CreateComputePmfAndMomentsHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI compute_pmf_and_moments handler.

  Returns
  -------
  capsule
      PyCapsule containing pointer to XLA FFI handler
  )delim");

  param_module.def("get_compute_pmf_multivariate_ffi_capsule", []() -> py::capsule {
      // Create handler on-demand (safe because JAX is already initialized)
      auto* handler = phasic::parameterized::CreateComputePmfMultivariateHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI compute_pmf_multivariate handler.

  This handler enables zero-copy computation of multivariate phase-type PDFs
  where observations are vectors (n_times, n_features) and each feature
  dimension has its own reward vector.

  Supports two modes:
  - Sparse mode (compute_joint=false): Independent PDF computation per feature
  - Joint mode (compute_joint=true): Joint PDF across features [NOT IMPLEMENTED]

  Returns
  -------
  capsule
      PyCapsule containing pointer to XLA FFI handler

  Examples
  --------
  >>> import jax
  >>> from phasic.phasic_pybind import parameterized
  >>> capsule = parameterized.get_compute_pmf_multivariate_ffi_capsule()
  >>> jax.ffi.register_ffi_target("ptd_compute_pmf_multivariate", capsule, platform="cpu")
  )delim");

  param_module.def("get_compute_sojourn_times_ffi_capsule", []() -> py::capsule {
      // Create handler on-demand (safe because JAX is already initialized)
      auto* handler = phasic::parameterized::CreateComputeSojournTimesHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI compute_sojourn_times handler.

  This handler computes expected sojourn times for a subset of vertices using
  JAX FFI with zero-copy data transfer. Dramatically reduces memory usage compared
  to computing all vertices.

  Features:
    - vmap batching with OpenMP parallelization
    - Thread-local GraphBuilder caching for performance
    - Broadcasting support (singleton indices with batched theta)
    - Explicit error handling (no silent fallbacks)

  Memory Efficiency:
    - Full: O(n²) = 183k × 183k × 8B = 268 GB
    - Subset: O(n×k) = 183k × 1.2k × 8B = 1.7 GB
    - Savings: 99.4%

  Performance:
    - OpenMP: Parallel batch processing when batch_size > 1
    - Thread-local cache: GraphBuilder reused within thread
    - Zero-copy: XLA buffers passed directly to C++

  Returns
  -------
  capsule
      PyCapsule containing pointer to XLA FFI handler

  Examples
  --------
  >>> import jax
  >>> from phasic.phasic_pybind import parameterized
  >>> capsule = parameterized.get_compute_sojourn_times_ffi_capsule()
  >>> jax.ffi.register_ffi_target("ptd_compute_sojourn_times", capsule, platform="cpu", api_version=1)
  )delim");

  param_module.def("get_backward_probabilities_ffi_capsule", []() -> py::capsule {
      auto* handler = phasic::parameterized::CreateBackwardProbabilitiesHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI backward_probabilities handler.
  Computes P(reach target | start at v) for each vertex.
  )delim");

  param_module.def("get_sample_path_conditioned_ffi_capsule", []() -> py::capsule {
      auto* handler = phasic::parameterized::CreateSamplePathConditionedHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI conditioned path sampling handler.
  Samples a path conditioned on reaching a target vertex, with fixed-size output.
  )delim");

  param_module.def("get_daisy_chain_joint_probs_ffi_capsule", []() -> py::capsule {
      auto* handler = phasic::parameterized::CreateDaisyChainJointProbsHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI daisy-chain joint-probs handler.

  This handler runs the entire daisy chain (n_epochs - 1 transitions
  followed by a final-epoch joint-probs readout) in C, mirroring the
  vanilla joint-prob path's single-FFI-call structure. Daisy-chain
  metadata (epoch_dts, t_eval, n_epochs, ipv_target_indices, t_aux_keys,
  t_aux_values, t_vertex_indices) is passed via a top-level
  ``"_daisy_chain"`` object in the structure JSON.
  )delim");

  param_module.def("get_daisy_chain_sojourn_ffi_capsule", []() -> py::capsule {
      auto* handler = phasic::parameterized::CreateDaisyChainSojournHandler();
      return py::capsule(reinterpret_cast<void*>(handler), "xla._CUSTOM_CALL_TARGET");
  }, R"delim(
  Get PyCapsule for JAX FFI daisy-chain SOJOURN handler.

  Like the daisy-chain joint-probs handler, but the FINAL epoch is read
  granularity-free off a no-trapping "sojourn" graph as
  ``r_v * expected_sojourn(v) * handoff_mass`` instead of a long-time
  ``stop_probability(t_eval)`` forward solve. Takes a second static
  attribute ``sojourn_structure_json`` (the sojourn graph) and the extra
  ``_daisy_chain`` fields ``sojourn_jsp_gather`` and ``sojourn_t_indices``.
  )delim");

  // Model-memory cap for the FFI caches (ticket T11). Public wrappers:
  // phasic.configure(model_memory_cache_size=...), phasic.clear_model_memory(),
  // phasic.model_memory_info().
  param_module.attr("_model_memory_available") = true;
  param_module.def("_model_memory_set_capacity", [](size_t capacity) {
      phasic::parameterized::set_model_memory_capacity(capacity);
  }, py::arg("capacity"), "Set how many distinct models the FFI caches keep (>= 1).");
  param_module.def("_model_memory_clear", []() {
      phasic::parameterized::clear_model_memory();
  }, "Free all cached FFI models: now on this thread, on every other thread at its next call.");
  param_module.def("_model_memory_info", []() {
      auto i = phasic::parameterized::model_memory_info();
      py::dict d;
      d["capacity"] = i.capacity;
      d["models"] = i.models;
      d["live_builders"] = i.live_builders;
      d["cached_graphs"] = i.cached_graphs;
      return d;
  }, "Model-memory counters: capacity, models cached, live builders, per-thread cached graphs.");
#else
  param_module.attr("_model_memory_available") = false;
#endif

  // ============================================================================
  // Graph Content Hashing for Symbolic DAG Cache
  // ============================================================================

  py::module_ hash_module = m.def_submodule("hash",
      R"delim(
      Graph content hashing utilities for symbolic DAG caching.

      Provides content-addressed hashing of phase-type distribution graphs
      to enable efficient cache lookup for previously computed symbolic DAGs.
      The hash is based on graph structure and parameterization pattern,
      independent of actual parameter values.
      )delim");

  // HashResult class - wraps C struct ptd_hash_result
  // Use shared_ptr as holder since compute_graph_hash returns shared_ptr
  py::class_<struct ptd_hash_result, std::shared_ptr<struct ptd_hash_result>>(hash_module, "HashResult",
      R"delim(
      Hash result containing multiple representations of graph content hash.

      Attributes
      ----------
      hash64 : int
          64-bit hash value (fast comparison)
      hash_hex : str
          Full 256-bit hash as hexadecimal string (collision-resistant)
      )delim")

      .def_property_readonly("hash64",
          [](const struct ptd_hash_result* h) { return h->hash64; },
          "64-bit hash value for fast comparison")

      .def_property_readonly("hash_hex",
          [](const struct ptd_hash_result* h) { return std::string(h->hash_hex); },
          "Full SHA-256 hash as hexadecimal string")

      .def("__eq__",
          [](const struct ptd_hash_result* self, const struct ptd_hash_result* other) {
              return ptd_hash_equal(self, other);
          },
          py::arg("other"),
          "Compare two hash results for equality")

      .def("__str__",
          [](const struct ptd_hash_result* h) { return std::string(h->hash_hex); },
          "String representation (hex hash)")

      .def("__repr__",
          [](const struct ptd_hash_result* h) {
              std::ostringstream oss;
              oss << "HashResult('" << h->hash_hex << "')";
              return oss.str();
          },
          "String representation with type")

      .def("__hash__",
          [](const struct ptd_hash_result* h) { return static_cast<py::ssize_t>(h->hash64); },
          "Python hash value for use in dict/set");

  // Graph content hashing function
  hash_module.def("compute_graph_hash",
      [](phasic::Graph& graph) {
          struct ptd_hash_result* hash = ptd_graph_content_hash(graph.c_graph());
          if (hash == NULL) {
              throw std::runtime_error("Failed to compute graph hash");
          }
          // Wrap in shared_ptr for automatic cleanup
          return std::shared_ptr<struct ptd_hash_result>(hash, ptd_hash_destroy);
      },
      py::arg("graph"),
      R"delim(
      Compute content hash of a graph structure.

      The hash is based solely on graph topology, state vectors, edge types,
      and parameterization patterns. It is independent of actual edge weights
      (parameter values), making it suitable for caching symbolic DAGs.

      Parameters
      ----------
      graph : Graph
          Phase-type distribution graph to hash

      Returns
      -------
      HashResult
          Hash result with multiple representations

      Examples
      --------
      >>> g1 = phasic.Graph(1)
      >>> # ... build graph ...
      >>> hash1 = phasic.hash.compute_graph_hash(g1)
      >>> print(hash1.hash_hex)
      'a3f2e9c8...'
      >>>
      >>> # Build identical structure with different weights
      >>> g2 = phasic.Graph(1)
      >>> # ... build same structure ...
      >>> hash2 = phasic.hash.compute_graph_hash(g2)
      >>> assert hash1 == hash2  # Same structure = same hash
      )delim");

  // Hash from hex string
  hash_module.def("hash_from_hex",
      [](const std::string& hex_str) {
          struct ptd_hash_result* hash = ptd_hash_from_hex(hex_str.c_str());
          if (hash == NULL) {
              throw std::invalid_argument("Invalid hex string (must be 64 characters)");
          }
          return std::shared_ptr<struct ptd_hash_result>(hash, ptd_hash_destroy);
      },
      py::arg("hex_str"),
      R"delim(
      Create hash result from hexadecimal string.

      Useful for loading cached symbolic DAGs by hash key.

      Parameters
      ----------
      hex_str : str
          64-character hexadecimal hash string

      Returns
      -------
      HashResult
          Hash result object

      Examples
      --------
      >>> hash = phasic.hash.hash_from_hex('a3f2e9c8...')
      >>> print(hash.hash64)
      )delim");

  // Hash parameterized edge (for testing)
  hash_module.def("hash_parameterized_edge",
      [](const phasic::ParameterizedEdge& edge, size_t state_length) {
          // Note: This is a simplified wrapper - actual implementation would need
          // access to underlying C edge structure
          // For now, return 0 as placeholder
          return static_cast<uint64_t>(0);
      },
      py::arg("edge"),
      py::arg("state_length"),
      "Hash individual parameterized edge (for testing)");

  // ============================================================================
  // C Logging Bridge
  // ============================================================================

  // Internal functions for C logging (not exposed to Python directly)
  m.def("_c_log_set_callback",
      [](py::function callback) {
          // Store callback in a way that survives but can be safely ignored during shutdown
          // We intentionally leak this memory to avoid shutdown crashes
          static py::function* py_callback = new py::function(callback);
          *py_callback = callback;  // Update existing callback

          // Set C callback that forwards to Python
          ptd_set_log_callback([](ptd_log_level_t level, const char* message) {
              // Check if Python is still alive before attempting callback
              if (Py_IsInitialized()) {
                  try {
                      // Acquire GIL for Python call
                      py::gil_scoped_acquire acquire;

                      // Map C level to Python level
                      int py_level;
                      switch (level) {
                          case PTD_LOG_LEVEL_DEBUG: py_level = 10; break;
                          case PTD_LOG_LEVEL_INFO: py_level = 20; break;
                          case PTD_LOG_LEVEL_WARNING: py_level = 30; break;
                          case PTD_LOG_LEVEL_ERROR: py_level = 40; break;
                          case PTD_LOG_LEVEL_CRITICAL: py_level = 50; break;
                          default: py_level = 30; break;  // Default to WARNING
                      }

                      // Call Python callback (dereference pointer)
                      (*py_callback)(py_level, message);
                  } catch (py::error_already_set &e) {
                      // Error in Python callback - print to stderr and continue
                      std::cerr << "Error in C logging callback: " << e.what() << std::endl;
                  } catch (...) {
                      // Catch any other exceptions
                      // Silently ignore to avoid crash
                  }
              }
          });
      },
      py::arg("callback"),
      R"delim(
      Set callback function for C logging (internal use only).

      This function is called automatically during module initialization
      to connect C logging to the Python logging system.
      )delim");

  m.def("_c_log_set_level",
      [](int level) {
          // Map Python level to C level
          ptd_log_level_t c_level;
          if (level <= 10) c_level = PTD_LOG_LEVEL_DEBUG;
          else if (level <= 20) c_level = PTD_LOG_LEVEL_INFO;
          else if (level <= 30) c_level = PTD_LOG_LEVEL_WARNING;
          else if (level <= 40) c_level = PTD_LOG_LEVEL_ERROR;
          else if (level <= 50) c_level = PTD_LOG_LEVEL_CRITICAL;
          else c_level = PTD_LOG_LEVEL_NONE;  // level > 50 disables all logging

          ptd_set_log_level(c_level);
      },
      py::arg("level"),
      "Set C logging level (internal use only)");

  m.def("_c_log_get_level",
      []() {
          ptd_log_level_t c_level = ptd_get_log_level();
          return static_cast<int>(c_level);
      },
      "Get current C logging level (internal use only)");

}
