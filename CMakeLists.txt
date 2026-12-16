cmake_minimum_required(VERSION 3.18)
project(project_ekv LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

# Target architecture. "native" is right for a single machine; on a cluster whose
# login and compute nodes differ, override with e.g. -DEKV_MARCH=x86-64-v3
# (pip: `pip install . -C cmake.define.EKV_MARCH=x86-64-v3`). Empty disables the flag.
set(EKV_MARCH "native" CACHE STRING "Value passed to -march=")
option(EKV_BUILD_TESTS "Build the C++ unit tests" ON)
option(EKV_DEV_INPLACE "Write the Python module into python/project_ekv (development)" OFF)

# Header-only core: our headers plus the vendored third-party headers.
add_library(ekv_core INTERFACE)
target_include_directories(ekv_core INTERFACE
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp
  ${CMAKE_CURRENT_SOURCE_DIR}/cpp/third_party)
target_compile_features(ekv_core INTERFACE cxx_std_17)
if(EKV_MARCH)
  target_compile_options(ekv_core INTERFACE -march=${EKV_MARCH})
endif()
# -Wno-array-bounds: GCC 13 reports false positives inside Eigen at -O3.
target_compile_options(ekv_core INTERFACE -O3 -fno-math-errno -Wall -Wextra -Wno-array-bounds)

find_package(OpenMP COMPONENTS CXX)
if(OpenMP_CXX_FOUND)
  target_link_libraries(ekv_core INTERFACE OpenMP::OpenMP_CXX)
  target_compile_definitions(ekv_core INTERFACE EKV_HAVE_OPENMP=1)
endif()

# Python extension module.
find_package(Python COMPONENTS Interpreter Development.Module REQUIRED)
if(NOT nanobind_DIR)
  execute_process(
    COMMAND "${Python_EXECUTABLE}" -m nanobind --cmake_dir
    OUTPUT_VARIABLE nanobind_DIR OUTPUT_STRIP_TRAILING_WHITESPACE
    ERROR_QUIET)
endif()
find_package(nanobind CONFIG REQUIRED)
nanobind_add_module(_core NB_STATIC cpp/bindings.cpp)
target_link_libraries(_core PRIVATE ekv_core)
if(EKV_DEV_INPLACE)
  # Development: put the module next to the Python sources; a .pth file in the
  # virtualenv points at python/, so edits to .py files need no reinstall.
  set(EKV_MODULE_DIR ${CMAKE_CURRENT_SOURCE_DIR}/python/project_ekv)
else()
  set(EKV_MODULE_DIR ${CMAKE_CURRENT_BINARY_DIR})
endif()
set_target_properties(_core PROPERTIES LIBRARY_OUTPUT_DIRECTORY ${EKV_MODULE_DIR})
install(TARGETS _core LIBRARY DESTINATION project_ekv)

# Type stub for the compiled module, regenerated whenever it is rebuilt, so that
# IDEs and type checkers (which cannot read a .so) see its classes and
# signatures. The module is imported on its own as `_core`: importing it as
# project_ekv._core would run the package __init__, which needs numpy, and pip's
# isolated build environment has none.
nanobind_add_stub(_core_stub
  MODULE _core
  OUTPUT ${EKV_MODULE_DIR}/_core.pyi
  PYTHON_PATH ${EKV_MODULE_DIR}
  DEPENDS _core)
install(FILES ${EKV_MODULE_DIR}/_core.pyi DESTINATION project_ekv)

if(EKV_BUILD_TESTS)
  enable_testing()
  add_subdirectory(cpp/tests)
endif()
