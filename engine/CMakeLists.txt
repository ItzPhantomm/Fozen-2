cmake_minimum_required(VERSION 3.20)
project(fozen_engine LANGUAGES CXX)

set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)

if(NOT CMAKE_BUILD_TYPE)
    set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

find_package(OpenMP REQUIRED)

set(FOZEN_COMMON_FLAGS
    -O3
    -fno-math-errno
    -ffp-contract=fast
    -Wall
    -Wextra
)

if(CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64|arm64|ARM64")
    list(APPEND FOZEN_COMMON_FLAGS -mcpu=cortex-a73)
endif()

set(FOZEN_SOURCES
    src/neon_kernels.cpp
    src/model_ops.cpp
    src/model_io.cpp
    src/model_growth.cpp
    src/trainer_core.cpp
)

add_library(fozen_static STATIC ${FOZEN_SOURCES})
target_include_directories(fozen_static PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(fozen_static PRIVATE ${FOZEN_COMMON_FLAGS} -fPIC)
target_link_libraries(fozen_static PUBLIC OpenMP::OpenMP_CXX)

add_library(fozen SHARED ${FOZEN_SOURCES})
target_include_directories(fozen PUBLIC ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_compile_options(fozen PRIVATE ${FOZEN_COMMON_FLAGS} -fPIC)
target_link_libraries(fozen PUBLIC OpenMP::OpenMP_CXX)
set_target_properties(fozen PROPERTIES OUTPUT_NAME "fozen")

add_executable(fozen-cli src/fozen_cli_main.cpp)
target_compile_options(fozen-cli PRIVATE ${FOZEN_COMMON_FLAGS})
target_link_libraries(fozen-cli PRIVATE fozen_static)

enable_testing()
add_executable(test_kernels tests/test_kernels.cpp)
target_compile_options(test_kernels PRIVATE ${FOZEN_COMMON_FLAGS})
target_link_libraries(test_kernels PRIVATE fozen_static)
add_test(NAME fozen_kernels_and_gradients COMMAND test_kernels)
