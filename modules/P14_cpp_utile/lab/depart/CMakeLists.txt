# The C++ part of the P14 lab: four programs and one Python module.
#
#   cmake -S . -B build -DCMAKE_BUILD_TYPE=Release -DPython_EXECUTABLE=$(which python) \
#         -Dpybind11_DIR=$(python -m pybind11 --cmakedir)
#   cmake --build build -j
#
# Targets: matmul_bench (Eigen), bug_hunt (step D), trivision_infer (ONNX Runtime and your
# katas/preprocess.hpp), fastprep (your preprocess.hpp as a Python module, with pybind11).
cmake_minimum_required(VERSION 3.25...4.2)
project(p14_lab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)                # -std=c++20, not -std=gnu++20
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)        # build/compile_commands.json, for editors

if(NOT CMAKE_BUILD_TYPE)
  set(CMAKE_BUILD_TYPE Release)
endif()

option(SANITIZE "Build with AddressSanitizer and UndefinedBehaviorSanitizer (step D)" OFF)
option(NATIVE "Compile for this machine's processor only (-march=native)" OFF)
set(ONNXRUNTIME_ROOT "$ENV{HOME}/opt/onnxruntime-1.32.0"
    CACHE PATH "Folder with include/ and lib/ of ONNX Runtime (get_onnxruntime.py)")
set(KATAS_DIR "${CMAKE_CURRENT_SOURCE_DIR}/../katas"
    CACHE PATH "Folder of your katas (preprocess.hpp, kata P14.6)")

add_compile_options(-Wall -Wextra)
if(SANITIZE)
  # -fno-omit-frame-pointer keeps the information that lets the reports show the call chain.
  add_compile_options(-fsanitize=address,undefined -fno-omit-frame-pointer)
  add_link_options(-fsanitize=address,undefined)
endif()
if(NATIVE)
  add_compile_options(-march=native)
endif()

# --- step D: the program with three bugs
add_executable(bug_hunt bug_hunt.cpp)

# --- step E: matrix products, naive loops against Eigen (a header-only library)
find_package(Eigen3 3.4 REQUIRED NO_MODULE)
add_executable(matmul_bench matmul_bench.cpp)
target_link_libraries(matmul_bench PRIVATE Eigen3::Eigen)

# --- steps G and H: TriVision in C++, with ONNX Runtime and your preprocessing
if(EXISTS "${ONNXRUNTIME_ROOT}/include/onnxruntime_cxx_api.h")
  add_executable(trivision_infer trivision_infer.cpp)
  target_include_directories(trivision_infer PRIVATE "${ONNXRUNTIME_ROOT}/include" "${KATAS_DIR}")
  target_link_libraries(trivision_infer PRIVATE "${ONNXRUNTIME_ROOT}/lib/libonnxruntime.so")
  # Where to find libonnxruntime.so at run time, written into the program (no LD_LIBRARY_PATH).
  # CMake already does it for a library linked by its full path; the line makes it visible.
  set_target_properties(trivision_infer PROPERTIES BUILD_RPATH "${ONNXRUNTIME_ROOT}/lib")
else()
  message(WARNING "ONNX Runtime not found in ${ONNXRUNTIME_ROOT}: trivision_infer is skipped "
                  "(run python get_onnxruntime.py, step A)")
endif()

# --- step H: your preprocessing as a Python module
find_package(pybind11 CONFIG QUIET)
if(pybind11_FOUND)
  pybind11_add_module(fastprep fastprep.cpp)
  target_include_directories(fastprep PRIVATE "${KATAS_DIR}")
else()
  message(WARNING "pybind11 not found: fastprep is skipped "
                  "(pass -Dpybind11_DIR=$(python -m pybind11 --cmakedir))")
endif()
