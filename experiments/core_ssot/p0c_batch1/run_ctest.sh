#!/bin/bash
# Phase 0c Batch 0.3 (iii): the native CTest executables (test_c, test_cpp)
# of SOURCE_TREE, built standalone as CMakeLists.txt documents (no coverage),
# with the tree's own pixi environment on PATH; test_cpp covers the
# continuous-misuse case at tests/cpp/testcpp.cpp:194-225.
# usage: [BUILD_TYPE=Debug] run_ctest.sh SOURCE_TREE BUILD_DIR   (default Release)
set -u
T="$(cd "$1" && pwd)"; B="$2"
export PATH="$T/.pixi/envs/default/bin:$PATH"
export CMAKE_PREFIX_PATH="$T/.pixi/envs/default"
unset PHASIC_SOURCE_DIR
rm -rf "$B"
cmake -S "$T" -B "$B" -DPHASIC_BUILD_TESTS=ON -DCMAKE_BUILD_TYPE=${BUILD_TYPE:-Release} > "$B.configure.log" 2>&1 \
  || { echo "CONFIGURE_FAIL"; tail -20 "$B.configure.log"; exit 3; }
cmake --build "$B" -j 4 --target test_c test_cpp test_cpp_p0c_pins test_cpp_api_cases > "$B.build.log" 2>&1 \
  || { echo "BUILD_FAIL"; grep -m5 -i "error" "$B.build.log"; exit 3; }
ctest --test-dir "$B" --output-on-failure 2>&1 | grep -v "^=====\|^Vertex \|^	Child " | tail -15
