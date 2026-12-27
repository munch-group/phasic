cmake_minimum_required(VERSION 3.30)
project(PtDAlgorithms)

set(CMAKE_CXX_STANDARD 17)

# set(CMAKE_BINARY_DIR .)
set(CMAKE_ARCHIVE_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/lib)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
#set(CMAKE_CXX_FLAGS_DEBUG "-O3")
if(MSVC)
    set(CMAKE_CXX_FLAGS_RELEASE "/O2")
    set(CMAKE_C_FLAGS_RELEASE "/O2")
else()
    set(CMAKE_CXX_FLAGS_RELEASE "-O3")
    set(CMAKE_C_FLAGS_RELEASE "-O3")
endif()

project(phasic VERSION 0.20.0 DESCRIPTION "Efficient graph based phase-type distribution algorithms")
# B3 gradient de-risk validators (ptd_debug_fwdmode_grad / ptd_debug_reverse_grad
# / ptd_moment0_grad_theta + the _off env-stash). OFF in production builds; the
# shipped exact-gradient path (ptd_moments_grad_theta) does not depend on them.
# Enable for validation/CI:  CMAKE_ARGS="-DPHASIC_B3_VALIDATORS=ON" pixi run install-dev
option(PHASIC_B3_VALIDATORS "Build B3 gradient de-risk validators (non-production)" OFF)
include(GNUInstallDirs)
include(FetchContent)

# Refactor phase 1, D15 (master plan core-engine-ssot-plan.md §2): no
# floating-point contraction (FMA) anywhere in phasic's own code, so a value
# does not depend on where the compiler chose to fuse a multiply and an add
# (Apple clang contracts by default; GCC 15 on x86-64-v3 does too). Set
# before the first target so it reaches libphasic, libphasiccpp, the pybind
# extension and the native test executables. MSVC needs nothing: /fp:precise
# (the default) does not contract on VS2022 (phase-1 plan §9, Batch 0 step 3).
# The JIT (_jit_commands in src/phasic/__init__.py) and the cppimport test
# modules add the same flag.
add_compile_options(
    $<$<COMPILE_LANG_AND_ID:C,GNU,Clang,AppleClang>:-ffp-contract=off>
    $<$<COMPILE_LANG_AND_ID:CXX,GNU,Clang,AppleClang>:-ffp-contract=off>)

# Refactor phase 1, §4.12: sanitizer builds for .github/workflows/sanitizers.yml
# (scripts/sanitizers/). Empty (the default) changes nothing. Otherwise the
# value is passed to -fsanitize= on every compile and link, e.g.
# "address,undefined" (with recovery, so a run collects every report) or
# "thread". With clang the shared sanitizer runtime is linked
# (-shared-libsan), which the Python process preloads.
set(PHASIC_SANITIZE "" CACHE STRING "Sanitizers for -fsanitize= (empty: none)")
if(PHASIC_SANITIZE)
    if(MSVC)
        message(FATAL_ERROR "PHASIC_SANITIZE is for GCC and clang")
    endif()
    message(STATUS "phasic: building with -fsanitize=${PHASIC_SANITIZE}")
    add_compile_options(-fsanitize=${PHASIC_SANITIZE} -fno-omit-frame-pointer -g)
    add_link_options(-fsanitize=${PHASIC_SANITIZE})
    if(NOT PHASIC_SANITIZE MATCHES "thread")
        add_compile_options(-fsanitize-recover=all)
    endif()
    if(CMAKE_CXX_COMPILER_ID MATCHES "Clang")
        add_link_options(-shared-libsan)
    endif()
endif()

# Refactor phase 1, D-1 (a)+(c): the standalone libraries libphasic and
# libphasiccpp are used only by the native CTest executables; the Python
# package needs only the phasic_pybind extension and the source copies under
# phasic/include/{c,cpp,jit}. They are installed (to lib/ and include/ of the
# install prefix) only with PHASIC_INSTALL_C_LIBS=ON, and built only when
# that or PHASIC_BUILD_TESTS is on.
option(PHASIC_INSTALL_C_LIBS "Build and install libphasic/libphasiccpp and their headers" OFF)
option(PHASIC_BUILD_TESTS "Build native C/C++ CTest executables" OFF)
if(PHASIC_INSTALL_C_LIBS OR PHASIC_BUILD_TESTS)
    set(_phasic_c_libs_exclude "")
else()
    set(_phasic_c_libs_exclude EXCLUDE_FROM_ALL)
endif()

# NOTE: phasic_symbolic.c commented out due to missing function implementations
# Symbolic elimination is obsolete - use trace-based elimination instead
add_library(libphasic SHARED ${_phasic_c_libs_exclude} api/c/phasic.h src/c/phasic.c src/c/phasic_hash.c src/c/phasic_log.c src/c/phasic_log.h src/c/scc_synthetic.c src/c/scc_compose.c)

set_target_properties(libphasic PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        PUBLIC_HEADER api/c/phasic.h)
configure_file(phasic.pc.in phasic.pc @ONLY)

target_include_directories(libphasic PRIVATE src/c)
if(PHASIC_HAVE_MPFR)
    target_include_directories(libphasic PRIVATE ${MPFR_INCLUDE_DIRS} ${GMP_INCLUDE_DIRS})
    target_link_libraries(libphasic PRIVATE ${MPFR_LIBRARIES} ${GMP_LIBRARIES})
    target_link_directories(libphasic PRIVATE ${MPFR_LIBRARY_DIRS} ${GMP_LIBRARY_DIRS})
    target_compile_definitions(libphasic PRIVATE HAVE_MPFR)
endif()
if(PHASIC_B3_VALIDATORS)
    target_compile_definitions(libphasic PRIVATE PHASIC_B3_VALIDATORS)
endif()
if(PHASIC_INSTALL_C_LIBS)
    install(TARGETS libphasic
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(FILES api/c/phasic.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()
# install(FILES ${CMAKE_BINARY_DIR}/phasic.pc
#         DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/pkgconfig)

        
# NOTE: phasic_symbolic.c commented out due to missing function implementations
add_library(libphasiccpp SHARED ${_phasic_c_libs_exclude} api/c/phasic.h src/c/phasic.c src/c/phasic_hash.c src/c/phasic_log.c src/c/phasic.h src/c/phasic_log.h src/c/scc_synthetic.c src/c/scc_compose.c src/cpp/phasiccpp.cpp api/cpp/phasiccpp.h api/cpp/scc_graph.cpp api/cpp/scc_graph.h src/cpp/phasiccpp.h)
set_target_properties(libphasiccpp PROPERTIES
        VERSION ${PROJECT_VERSION}
        SOVERSION 1
        PUBLIC_HEADER api/cpp/phasiccpp.h)
configure_file(phasiccpp.pc.in phasiccpp.pc @ONLY)
target_include_directories(libphasiccpp PRIVATE src/cpp src/c)
if(PHASIC_HAVE_MPFR)
    target_include_directories(libphasiccpp PRIVATE ${MPFR_INCLUDE_DIRS} ${GMP_INCLUDE_DIRS})
    target_link_libraries(libphasiccpp PRIVATE ${MPFR_LIBRARIES} ${GMP_LIBRARIES})
    target_link_directories(libphasiccpp PRIVATE ${MPFR_LIBRARY_DIRS} ${GMP_LIBRARY_DIRS})
    target_compile_definitions(libphasiccpp PRIVATE HAVE_MPFR)
endif()
if(PHASIC_B3_VALIDATORS)
    target_compile_definitions(libphasiccpp PRIVATE PHASIC_B3_VALIDATORS)
endif()
if(PHASIC_INSTALL_C_LIBS)
    install(TARGETS libphasiccpp
            LIBRARY DESTINATION ${CMAKE_INSTALL_LIBDIR}
            PUBLIC_HEADER DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
    install(FILES api/cpp/phasiccpp.h DESTINATION ${CMAKE_INSTALL_INCLUDEDIR})
endif()

# install(FILES ${CMAKE_BINARY_DIR}/phasiccpp.pc
#         DESTINATION ${CMAKE_INSTALL_DATAROOTDIR}/pkgconfig)


# Python bindings ###################################################
project(phasic_pybind LANGUAGES CXX)

# Help CMake find conda/pixi packages by adding environment prefixes
# During conda-build, BUILD_PREFIX and PREFIX are set
# During pip install in pixi, CONDA_PREFIX is set
set(CONDA_PREFIXES "")

if(DEFINED ENV{BUILD_PREFIX})
    list(APPEND CONDA_PREFIXES "$ENV{BUILD_PREFIX}")
    message(STATUS "Found BUILD_PREFIX: $ENV{BUILD_PREFIX}")
endif()

if(DEFINED ENV{PREFIX})
    list(APPEND CONDA_PREFIXES "$ENV{PREFIX}")
    message(STATUS "Found PREFIX: $ENV{PREFIX}")
endif()

if(DEFINED ENV{CONDA_PREFIX})
    list(APPEND CONDA_PREFIXES "$ENV{CONDA_PREFIX}")
    message(STATUS "Found CONDA_PREFIX: $ENV{CONDA_PREFIX}")
endif()

# Add all found prefixes to CMAKE_PREFIX_PATH
foreach(prefix ${CONDA_PREFIXES})
    list(APPEND CMAKE_PREFIX_PATH "${prefix}")
endforeach()

# Debug: Print CMAKE_PREFIX_PATH to help diagnose issues
message(STATUS "CMAKE_PREFIX_PATH: ${CMAKE_PREFIX_PATH}")

# When building with scikit-build-core, Python is already found
# For standalone builds, find Python if not already found
if(NOT Python_FOUND AND NOT SKBUILD)
    find_package(Python COMPONENTS Interpreter Development REQUIRED)
endif()

find_package(pybind11 CONFIG REQUIRED)

# Try to find Eigen3, fetch if not found
find_package(Eigen3 3.4 QUIET NO_MODULE)
if(NOT Eigen3_FOUND)
    message(STATUS "Eigen3 not found, fetching from GitHub...")
    FetchContent_Declare(
        Eigen3
        GIT_REPOSITORY https://gitlab.com/libeigen/eigen.git
        GIT_TAG 3.4.0
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(Eigen3)
endif()

# Try to find nlohmann_json, fetch if not found
find_package(nlohmann_json 3.11 QUIET)
if(NOT nlohmann_json_FOUND)
    message(STATUS "nlohmann_json not found, fetching from GitHub...")
    FetchContent_Declare(
        nlohmann_json
        GIT_REPOSITORY https://github.com/nlohmann/json.git
        GIT_TAG v3.11.3
        GIT_SHALLOW TRUE
    )
    FetchContent_MakeAvailable(nlohmann_json)
endif()

# Find MPFR and GMP for high-precision arithmetic
# Required on Linux/macOS, optional on Windows
# Try pkg-config first, then fall back to find_library/find_path
find_package(PkgConfig QUIET)

if(PkgConfig_FOUND)
    # Set PKG_CONFIG_PATH to include conda/pixi library paths
    set(PKG_CONFIG_PATH_BACKUP $ENV{PKG_CONFIG_PATH})
    foreach(prefix ${CONDA_PREFIXES})
        set(ENV{PKG_CONFIG_PATH} "${prefix}/lib/pkgconfig:${prefix}/share/pkgconfig:$ENV{PKG_CONFIG_PATH}")
    endforeach()

    pkg_check_modules(MPFR QUIET mpfr)
    pkg_check_modules(GMP QUIET gmp)

    # Restore original PKG_CONFIG_PATH
    set(ENV{PKG_CONFIG_PATH} ${PKG_CONFIG_PATH_BACKUP})
endif()

# Fallback: find mpfr/gmp directly if pkg-config didn't find them
if(NOT MPFR_FOUND)
    find_library(MPFR_LIBRARY NAMES mpfr)
    find_path(MPFR_INCLUDE_DIR NAMES mpfr.h)
    if(MPFR_LIBRARY AND MPFR_INCLUDE_DIR)
        set(MPFR_FOUND TRUE)
        set(MPFR_LIBRARIES ${MPFR_LIBRARY})
        set(MPFR_INCLUDE_DIRS ${MPFR_INCLUDE_DIR})
        set(MPFR_LIBRARY_DIRS "")
    endif()
endif()

if(NOT GMP_FOUND)
    find_library(GMP_LIBRARY NAMES gmp)
    find_path(GMP_INCLUDE_DIR NAMES gmp.h)
    if(GMP_LIBRARY AND GMP_INCLUDE_DIR)
        set(GMP_FOUND TRUE)
        set(GMP_LIBRARIES ${GMP_LIBRARY})
        set(GMP_INCLUDE_DIRS ${GMP_INCLUDE_DIR})
        set(GMP_LIBRARY_DIRS "")
    endif()
endif()

if(MPFR_FOUND AND GMP_FOUND)
    message(STATUS "✓ MPFR found: ${MPFR_LIBRARIES}")
    message(STATUS "✓ GMP found: ${GMP_LIBRARIES}")
    message(STATUS "  MPFR include dirs: ${MPFR_INCLUDE_DIRS}")
    set(PHASIC_HAVE_MPFR TRUE)
else()
    if(WIN32)
        message(WARNING "MPFR/GMP not found - high-precision arithmetic disabled on Windows")
        set(PHASIC_HAVE_MPFR FALSE)
    else()
        message(FATAL_ERROR "MPFR or GMP not found. Install via pixi: pixi install")
    endif()
endif()

find_package(OpenMP)

# WP-6: link OpenMP into libphasic and libphasiccpp so the
# composer (src/c/scc_compose.c) can parallelise per-SCC
# compute via #pragma omp parallel for.
if(OpenMP_C_FOUND)
    target_link_libraries(libphasic PUBLIC OpenMP::OpenMP_C)
    target_compile_definitions(libphasic PRIVATE PHASIC_HAVE_OPENMP)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(libphasiccpp PUBLIC OpenMP::OpenMP_CXX)
    target_compile_definitions(libphasiccpp PRIVATE PHASIC_HAVE_OPENMP)
endif()

# Get XLA FFI include directory from environment, jaxlib, or local install
message(STATUS "========================================")
message(STATUS "Detecting XLA FFI headers for JAX integration...")
message(STATUS "Python executable: ${Python_EXECUTABLE}")
set(XLA_FFI_RESULT 1)

# First check environment variable (useful during pip install)
if(DEFINED ENV{XLA_FFI_INCLUDE_DIR})
    set(XLA_FFI_INCLUDE_DIR "$ENV{XLA_FFI_INCLUDE_DIR}")
    set(XLA_FFI_RESULT 0)
    message(STATUS "✓ Method 1/3: Found XLA FFI via environment variable")
    message(STATUS "  XLA_FFI_INCLUDE_DIR = ${XLA_FFI_INCLUDE_DIR}")
else()
    message(STATUS "✗ Method 1/3: XLA_FFI_INCLUDE_DIR not set")

    # Try to get from JAX
    execute_process(
        COMMAND ${Python_EXECUTABLE} -c "from jax import ffi; print(ffi.include_dir())"
        OUTPUT_VARIABLE XLA_FFI_INCLUDE_DIR
        OUTPUT_STRIP_TRAILING_WHITESPACE
        RESULT_VARIABLE XLA_FFI_RESULT
        ERROR_QUIET
    )

    if(XLA_FFI_RESULT EQUAL 0)
        message(STATUS "✓ Method 2/3: Auto-detected from JAX Python package")
        message(STATUS "  XLA FFI directory = ${XLA_FFI_INCLUDE_DIR}")
    else()
        message(STATUS "✗ Method 2/3: JAX package not available or import failed")

        # Try to find headers in user's local include directory
        find_path(LOCAL_XLA_INCLUDE
            NAMES xla/ffi/api/ffi.h
            PATHS $ENV{HOME}/.local/include /usr/local/include
            NO_DEFAULT_PATH
        )

        if(LOCAL_XLA_INCLUDE)
            set(XLA_FFI_INCLUDE_DIR "${LOCAL_XLA_INCLUDE}")
            set(XLA_FFI_RESULT 0)
            message(STATUS "✓ Method 3/3: Found in local installation path")
            message(STATUS "  XLA FFI directory = ${XLA_FFI_INCLUDE_DIR}")
        else()
            message(STATUS "✗ Method 3/3: Not found in ~/.local/include or /usr/local/include")
            message(WARNING "")
            message(WARNING "XLA FFI headers NOT FOUND - FFI handlers will not be compiled")
            message(WARNING "This means JAX integration will be slower (Python callbacks instead of C++)")
            message(WARNING "")
            message(WARNING "To enable FFI support, install JAX before building:")
            message(WARNING "  pip install 'jax>=0.4.0'")
            message(WARNING "  pip install --no-build-isolation --force-reinstall --no-deps .")
            message(WARNING "")
            set(XLA_FFI_INCLUDE_DIR "")
        endif()
    endif()
endif()
message(STATUS "========================================")

# pybind11 method:
# NOTE: phasic_symbolic.c commented out due to missing function implementations
set(PYBIND_SOURCES
    src/cpp/phasic_pybind.cpp
    api/c/phasic.h
    api/c/phasic_hash.h
    src/c/phasic.c
    # src/c/phasic_symbolic.c  # DISABLED - use trace-based elimination instead
    src/c/phasic_hash.c
    src/c/phasic_log.c
    src/c/scc_synthetic.c
    src/c/scc_compose.c
    src/c/phasic.h
    src/c/phasic_log.h
    src/cpp/phasiccpp.cpp
    api/cpp/phasiccpp.h
    api/cpp/scc_graph.cpp
    api/cpp/scc_graph.h
    src/cpp/phasiccpp.h
    src/cpp/parameterized/graph_builder.cpp
    src/cpp/parameterized/graph_builder.hpp
)

# Add FFI handlers if XLA FFI is available
if(XLA_FFI_RESULT EQUAL 0)
    list(APPEND PYBIND_SOURCES
        src/cpp/parameterized/graph_builder_ffi.cpp
        src/cpp/parameterized/graph_builder_ffi.hpp
    )
    message(STATUS "")
    message(STATUS "✓✓✓ FFI handlers WILL be compiled (fast C++ JAX integration)")
    message(STATUS "")
endif()

pybind11_add_module(phasic_pybind ${PYBIND_SOURCES})

# Add src/c to the include search path so that api/c/phasic.h can resolve
# its `#include "phasic_log.h"` without a relative path. (phasic_log.h is
# still a private implementation header; the public surface for installed
# consumers is via phasic/include/c/ where we also copy phasic_log.h.)
target_include_directories(phasic_pybind PRIVATE src/c)

target_link_libraries(phasic_pybind PUBLIC Eigen3::Eigen pybind11::module nlohmann_json::nlohmann_json)
if(PHASIC_HAVE_MPFR)
    target_link_libraries(phasic_pybind PUBLIC ${MPFR_LIBRARIES} ${GMP_LIBRARIES})
    target_include_directories(phasic_pybind PRIVATE ${MPFR_INCLUDE_DIRS} ${GMP_INCLUDE_DIRS})
    target_link_directories(phasic_pybind PRIVATE ${MPFR_LIBRARY_DIRS} ${GMP_LIBRARY_DIRS})
    target_compile_definitions(phasic_pybind PRIVATE HAVE_MPFR)
endif()
if(PHASIC_B3_VALIDATORS)
    target_compile_definitions(phasic_pybind PRIVATE PHASIC_B3_VALIDATORS)
endif()

# Add XLA FFI include directory if available
if(XLA_FFI_RESULT EQUAL 0)
    target_include_directories(phasic_pybind PRIVATE ${XLA_FFI_INCLUDE_DIR})
    target_compile_definitions(phasic_pybind PRIVATE HAVE_XLA_FFI)
endif()

# Add OpenMP support for multi-core parallelization in FFI handlers
# and the WP-6 SCC composer. We link BOTH the C and C++ OpenMP
# imports because PYBIND_SOURCES contains a mix of .c and .cpp
# files: src/c/scc_compose.c (the parallel SCC composer) is a
# C file and needs the C compiler flag (-Xpreprocessor -fopenmp
# on macOS / -fopenmp on Linux); without it the
# `#pragma omp parallel for` is silently dropped during
# preprocessing and the loop runs single-threaded.
if(OpenMP_C_FOUND)
    target_link_libraries(phasic_pybind PUBLIC OpenMP::OpenMP_C)
endif()
if(OpenMP_CXX_FOUND)
    target_link_libraries(phasic_pybind PUBLIC OpenMP::OpenMP_CXX)
endif()
if(OpenMP_C_FOUND OR OpenMP_CXX_FOUND)
    target_compile_definitions(phasic_pybind PRIVATE PHASIC_HAVE_OPENMP)
    message(STATUS "OpenMP enabled for multi-core parallelization "
                   "(C_FOUND=${OpenMP_C_FOUND} CXX_FOUND=${OpenMP_CXX_FOUND})")
else()
    message(WARNING "OpenMP not found - FFI and SCC composer "
                    "will run sequentially")
endif()

install(TARGETS phasic_pybind DESTINATION phasic)

# Install C headers alongside Python package for users who want C API.
# phasic_log.h is an implementation header but the public phasic.h
# transitively includes it, so external consumers (e.g. cppimport users)
# need it on the include path. Ship it next to phasic.h.
install(FILES
    api/c/phasic.h
    api/c/phasic_hash.h
    src/c/phasic_log.h
    DESTINATION phasic/include/c)

# Install C++ headers alongside Python package for users who want C++ API
install(FILES
    api/cpp/phasiccpp.h
    api/cpp/scc_graph.h
    api/cpp/user_model.h
    DESTINATION phasic/include/cpp)

# Install C++ implementation files needed by headers / external consumers
# (e.g. cppimport modules that use the phasic::Graph C++ API). Out-of-line
# method definitions live in phasiccpp.cpp; consumers compile it alongside
# their own translation unit since the phasic_pybind extension does not
# re-export C++ symbols.
# phasiccpp.cpp is installed with an API fingerprint appended (refactor
# phase 0c, G5): cppimport modules list it as a source, so a change to any
# installed header (which their checksum does not cover) changes this file
# and rebuilds them on their next import. The bytes before the added line
# are the source unchanged (cmake/phasic_api_fingerprint.cmake).
if(PHASIC_B3_VALIDATORS)
    set(_phasic_fp_validators 1)
else()
    set(_phasic_fp_validators 0)
endif()
set(_phasic_fp_files
    api/c/phasic.h api/c/phasic_hash.h src/c/phasic_log.h
    api/cpp/phasiccpp.h api/cpp/scc_graph.h api/cpp/user_model.h api/cpp/scc_graph.cpp)
string(JOIN "|" _phasic_fp_hashed ${_phasic_fp_files})
set(_phasic_fp_out ${CMAKE_BINARY_DIR}/generated/phasiccpp.cpp)
add_custom_command(
    OUTPUT ${_phasic_fp_out}
    COMMAND ${CMAKE_COMMAND}
        -DSRC=${CMAKE_SOURCE_DIR}/src/cpp/phasiccpp.cpp
        -DOUT=${_phasic_fp_out}
        -DROOT=${CMAKE_SOURCE_DIR}
        -DHASHED=${_phasic_fp_hashed}
        -DVALIDATORS=${_phasic_fp_validators}
        -P ${CMAKE_SOURCE_DIR}/cmake/phasic_api_fingerprint.cmake
    DEPENDS src/cpp/phasiccpp.cpp ${_phasic_fp_files} cmake/phasic_api_fingerprint.cmake
    VERBATIM)
add_custom_target(phasic_api_fingerprint ALL DEPENDS ${_phasic_fp_out})

install(FILES
    api/cpp/scc_graph.cpp
    ${_phasic_fp_out}
    DESTINATION phasic/include/cpp)

# Refactor phase 0c (OI-089 / OI-127, decision D-3 (a)): the complete JIT
# source set for Graph.pmf_from_cpp and Graph.moments_from_graph, as raw
# copies in the REPOSITORY layout (the C files and shims include each other
# by relative paths such as "../../api/c/phasic.h"). Python locates it
# through the extension module's directory: phasic/include/jit
# (_jit_source_root in src/phasic/__init__.py). Keep this list equal to
# _JIT_SOURCE_FILES there.
install(FILES api/c/phasic.h api/c/phasic_hash.h
    DESTINATION phasic/include/jit/api/c)
install(FILES api/cpp/phasiccpp.h api/cpp/scc_graph.h api/cpp/scc_graph.cpp api/cpp/user_model.h
    DESTINATION phasic/include/jit/api/cpp)
install(FILES src/c/phasic.c src/c/phasic_hash.c src/c/phasic_log.c src/c/phasic_log.h
    src/c/phasic.h src/c/scc_synthetic.c src/c/scc_compose.c
    DESTINATION phasic/include/jit/src/c)
install(FILES src/cpp/phasiccpp.cpp src/cpp/phasiccpp.h
    DESTINATION phasic/include/jit/src/cpp)


# # R bindings ###################################################
# add_subdirectory(./R)




### Pixi version ######
# find_package(Python 3.8 COMPONENTS Interpreter Development.Module REQUIRED) 

# execute_process(
#   COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
#   OUTPUT_STRIP_TRAILING_WHITESPACE OUTPUT_VARIABLE nanobind_ROOT
# ) 

# execute_process(
#     COMMAND ${Python_EXECUTABLE} -c "import sysconfig; print(sysconfig.get_path('purelib'))"
#     OUTPUT_VARIABLE PYTHON_SITE_PACKAGES
#     OUTPUT_STRIP_TRAILING_WHITESPACE
# ) 

# find_package(nanobind CONFIG REQUIRED) 

# nanobind_add_module(${PROJECT_NAME} src/cpp/phasic_pybind.cpp) 

# install(
#     TARGETS ${PROJECT_NAME}
#     EXPORT ${PROJECT_NAME}Targets
#     LIBRARY DESTINATION ${PYTHON_SITE_PACKAGES}
#     ARCHIVE DESTINATION ${CMAKE_INSTALL_LIBDIR}
#     RUNTIME DESTINATION ${BINDIR}
# )
####################

# Native C/C++ CTest + gcov coverage wiring ##########################
# Both options default OFF so the normal scikit-build / conda pip build
# (which only wants the phasic_pybind extension) is completely unaffected.
# Enable them explicitly for a standalone tests build:
#   cmake -S . -B build-tests -DPHASIC_BUILD_TESTS=ON -DPHASIC_COVERAGE=ON
#   cmake --build build-tests -j
#   ctest --test-dir build-tests --output-on-failure
# The scikit-build/pip build directory is ephemeral, so CTest can NOT run from
# the installed package — it needs this persistent standalone build dir.
# PHASIC_BUILD_TESTS is declared at the top (it also decides whether
# libphasic/libphasiccpp are built, D-1).
option(PHASIC_COVERAGE    "Instrument libphasic/libphasiccpp with gcov" OFF)

if(PHASIC_COVERAGE)
    if(MSVC)
        message(FATAL_ERROR "PHASIC_COVERAGE needs a GCC/Clang toolchain")
    endif()
    message(STATUS "PHASIC_COVERAGE=ON: --coverage on libphasic + libphasiccpp")
    # PUBLIC so the flags propagate to the test executables' compile+link lines
    # (they link these libs); -O0 -g keeps gcov line mapping accurate.
    foreach(_covtgt libphasic libphasiccpp)
        target_compile_options(${_covtgt} PUBLIC -O0 -g --coverage)
        target_link_options(${_covtgt}    PUBLIC --coverage)
    endforeach()
endif()

if(PHASIC_BUILD_TESTS)
    enable_testing()

    # C API test (tests/cpp/tester.cpp, compiled as C++). The source #includes
    # "../api/c/phasic.h" — a stale relative path from when it lived in tests/ (it
    # is now in tests/cpp/), so `tests` is put on the include path to resolve
    # ../api/... unambiguously. phasic.h in turn #includes "phasic_log.h" (in
    # src/c), so src/c must be on the path too. libphasic carries the C core.
    add_executable(test_c tests/cpp/tester.cpp)
    target_include_directories(test_c PRIVATE tests api/c src/c)
    target_link_libraries(test_c PRIVATE libphasic)
    add_test(NAME test_c COMMAND test_c)

    # C++ API test (tests/cpp/testcpp.cpp). Uses the C++ Graph/Vertex wrappers via
    # "../api/cpp/phasiccpp.h" (which pulls in the C headers). Same stale-relative
    # include -> `tests` on the path. libphasiccpp already contains the full C
    # core, so no separate libphasic link is needed.
    add_executable(test_cpp tests/cpp/testcpp.cpp)
    target_include_directories(test_cpp PRIVATE tests api/cpp src/cpp src/c)
    target_link_libraries(test_cpp PRIVATE libphasiccpp)
    add_test(NAME test_cpp COMMAND test_cpp)

    # Refactor phase 0c: C++ API pins (D-1 moments, D-10 discretize) and the
    # D-2 assignment cases, one CTest entry per case (the same cases the ASan
    # script scripts/asan/build_cpp_api_asan.sh runs under sanitizers).
    add_executable(test_cpp_p0c_pins tests/cpp/test_p0c_pins.cpp)
    target_include_directories(test_cpp_p0c_pins PRIVATE api/cpp src/cpp src/c)
    target_link_libraries(test_cpp_p0c_pins PRIVATE libphasiccpp)
    add_test(NAME test_cpp_p0c_pins COMMAND test_cpp_p0c_pins)

    add_executable(test_cpp_api_cases scripts/asan/cpp_api_cases.cpp)
    target_include_directories(test_cpp_api_cases PRIVATE api/cpp src/cpp src/c)
    target_link_libraries(test_cpp_api_cases PRIVATE libphasiccpp)
    foreach(_case prev_assign cross_vertex cross_edge cross_pedge edge_update vec_erase vec_sort)
        add_test(NAME cpp_api_${_case} COMMAND test_cpp_api_cases ${_case})
        set_tests_properties(cpp_api_${_case} PROPERTIES PASS_REGULAR_EXPRESSION "CASE_OK ${_case}")
    endforeach()
endif()
