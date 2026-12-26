cmake_minimum_required(VERSION 3.28)
project(nn LANGUAGES CXX)
set(CMAKE_EXPORT_COMPILE_COMMANDS ON)
set(CMAKE_CXX_EXTENSIONS OFF)
option(NN_SANITIZE "Build with AddressSanitizer and UBSan" ON)
if(NN_SANITIZE)
  add_compile_options(-fsanitize=address,undefined)
  add_link_options(-fsanitize=address,undefined)
endif()

add_library(matrix INTERFACE)
target_compile_features(matrix INTERFACE cxx_std_20)
target_include_directories(matrix INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_library(arena INTERFACE)
target_compile_features(arena INTERFACE cxx_std_20)
target_include_directories(arena INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_library(tensor INTERFACE)
target_compile_features(tensor INTERFACE cxx_std_20)
target_link_libraries(tensor INTERFACE arena)
target_include_directories(tensor INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_library(ops INTERFACE)
target_compile_features(ops INTERFACE cxx_std_20)
target_link_libraries(ops INTERFACE tensor)
target_include_directories(ops INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_library(autograd INTERFACE)
target_compile_features(autograd INTERFACE cxx_std_20)
target_link_libraries(autograd INTERFACE ops)
target_include_directories(autograd INTERFACE ${CMAKE_CURRENT_SOURCE_DIR})

add_library(value value.cpp)
target_compile_features(value PUBLIC cxx_std_20)
target_include_directories(value PUBLIC ${CMAKE_CURRENT_SOURCE_DIR})
target_compile_options(value PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

add_executable(nn main.cpp)
target_link_libraries(nn PRIVATE matrix)
target_compile_options(nn PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

add_executable(bench bench.cpp)
target_link_libraries(bench PRIVATE matrix)
target_compile_options(bench PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

include(FetchContent)
FetchContent_Declare(
  googletest
  URL https://github.com/google/googletest/archive/refs/tags/v1.18.0.tar.gz
  URL_HASH SHA256=6e3191c1455468b3fc35a417fb565c1c5071aee1b7e7f85e30cf48a98d37d8b5
)
FetchContent_MakeAvailable(googletest)

enable_testing()

add_executable(matrix_test tests/matrix_test.cpp)
target_link_libraries(matrix_test PRIVATE matrix GTest::gtest_main)
target_compile_options(matrix_test PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

add_executable(value_test tests/value_test.cpp)
target_link_libraries(value_test PRIVATE value GTest::gtest_main)
target_compile_options(value_test PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

add_executable(arena_test tests/arena_test.cpp)
target_link_libraries(arena_test PRIVATE arena GTest::gtest_main)
target_compile_options(arena_test PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

add_executable(tensor_test tests/tensor_test.cpp)
target_link_libraries(tensor_test PRIVATE tensor GTest::gtest_main)
target_compile_options(tensor_test PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>) 

add_executable(ops_test tests/ops_test.cpp)
target_link_libraries(ops_test PRIVATE ops GTest::gtest_main)
target_compile_options(ops_test PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

add_executable(autograd_test tests/autograd_test.cpp)
target_link_libraries(autograd_test PRIVATE autograd GTest::gtest_main)
target_compile_options(autograd_test PRIVATE -Wall -Wextra -Wpedantic $<$<CONFIG:Release>:-march=native>)

include(GoogleTest)
gtest_discover_tests(matrix_test)
gtest_discover_tests(value_test)
gtest_discover_tests(arena_test)
gtest_discover_tests(tensor_test)
gtest_discover_tests(ops_test)
gtest_discover_tests(autograd_test)

