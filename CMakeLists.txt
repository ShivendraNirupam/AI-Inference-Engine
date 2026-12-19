cmake_minimum_required(VERSION 3.20)
project(cpu_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)

# include(cmake/Dependencies.cmake)   # back in Phase 2

file(GLOB CPU_ENGINE_SOURCES CONFIGURE_DEPENDS
    "${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp"
)
list(FILTER CPU_ENGINE_SOURCES EXCLUDE REGEX "main\\.cpp$")

add_library(cpu_engine_core STATIC ${CPU_ENGINE_SOURCES})
target_include_directories(cpu_engine_core PUBLIC include)
find_package(OpenMP REQUIRED)
target_link_libraries(cpu_engine_core PUBLIC OpenMP::OpenMP_CXX)

set_source_files_properties(src/kernel.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma;-Wa,-muse-unaligned-vector-move")

add_executable(cpu_engine src/main.cpp)
target_link_libraries(cpu_engine PRIVATE cpu_engine_core)

foreach(target cpu_engine_core cpu_engine)
    target_compile_options(${target} PRIVATE -Wall -Wextra -Wpedantic)
endforeach()

add_executable(membench tools/membench.cpp)
target_link_libraries(membench PRIVATE cpu_engine_core)

add_executable(test_kernels tools/test_kernel.cpp)
target_link_libraries(test_kernels PRIVATE cpu_engine_core)

add_executable(forkbench tools/fork_bench.cpp)
target_link_libraries(forkbench PRIVATE cpu_engine_core)

add_executable(perplexity tools/perplexity.cpp)
target_link_libraries(perplexity PRIVATE cpu_engine_core)

add_executable(tokenize tools/tokenize.cpp)
target_link_libraries(tokenize PRIVATE cpu_engine_core)
add_executable(chat tools/chat.cpp)
target_link_libraries(chat PRIVATE cpu_engine_core)
set_source_files_properties(src/kernel.cpp PROPERTIES
    COMPILE_OPTIONS "-mavx2;-mfma;-mf16c;-Wa,-muse-unaligned-vector-move")