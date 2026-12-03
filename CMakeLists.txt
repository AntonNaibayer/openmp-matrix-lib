cmake_minimum_required(VERSION 3.25)
project(linlab LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

find_package(OpenMP REQUIRED)

add_library(linlab_core STATIC
    src/eigen.cpp
    src/lu.cpp
    src/matrix.cpp
    src/vector.cpp
)

target_include_directories(linlab_core PUBLIC "${CMAKE_CURRENT_SOURCE_DIR}/include")
target_link_libraries(linlab_core PUBLIC OpenMP::OpenMP_CXX)

add_executable(linlab_bench benchmarks/bench_main.cpp)
target_link_libraries(linlab_bench PRIVATE linlab_core)

include(FetchContent)
FetchContent_Declare(
    googletest
    GIT_REPOSITORY https://github.com/google/googletest.git
    GIT_TAG        v1.15.2
)
set(gtest_force_shared_crt ON CACHE BOOL "" FORCE)
FetchContent_MakeAvailable(googletest)

enable_testing()
add_executable(linlab_tests 
    tests/test_main.cpp
    tests/test_vector.cpp
    tests/test_matrix.cpp
    tests/test_lu.cpp
    tests/test_eigen.cpp
)

target_link_libraries(linlab_tests PRIVATE linlab_core GTest::gtest_main)

include(GoogleTest)
gtest_discover_tests(linlab_tests)
