# Standalone build of the jlens-core tests (CPU only):
#   cmake -S tests -B build -G Ninja -DJLENS_SDK_INCLUDE_DIRS="<sdk>/include;<sdk>/public-include" \
#         [-DJLENS_REAL_LENS=/path/lens.pt]
#   cmake --build build -j24 && ctest --test-dir build --output-on-failure
# <sdk> is the gufo SDK's lib/gufo/sdk directory. Only <gufo/ext/json.hpp> is used.
cmake_minimum_required(VERSION 3.20)
project(jlens_core_tests CXX)
set(CMAKE_CXX_STANDARD 20)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_CXX_EXTENSIONS OFF)
enable_testing()

set(JLENS_SDK_INCLUDE_DIRS "" CACHE STRING "gufo SDK include directories (for gufo/ext/json.hpp)")
set(JLENS_REAL_LENS "" CACHE FILEPATH "a real lens .pt file for the real-file test")
get_filename_component(JLENS_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/.." ABSOLUTE)

add_library(jlens_core STATIC
  ${JLENS_ROOT}/src/jlens/pt_reader.cpp
  ${JLENS_ROOT}/src/jlens/lens.cpp
  ${JLENS_ROOT}/src/jlens/contract.cpp)
# The scalar reference is for test targets only; it never joins the provider.
add_library(jlens_readout_ref STATIC ${JLENS_ROOT}/src/jlens/readout_ref.cpp)
foreach(t jlens_core jlens_readout_ref)
  target_include_directories(${t} PUBLIC ${JLENS_ROOT} ${JLENS_SDK_INCLUDE_DIRS})
  target_compile_options(${t} PRIVATE -Wall -Wextra -Wpedantic -Werror)
endforeach()
target_link_libraries(jlens_readout_ref PUBLIC jlens_core)

function(jlens_test name)
  add_executable(jlens_${name} ${CMAKE_CURRENT_SOURCE_DIR}/${name}.cpp)
  target_link_libraries(jlens_${name} PRIVATE jlens_readout_ref jlens_core)
  target_compile_options(jlens_${name} PRIVATE -Wall -Wextra -Wpedantic -Werror)
  target_compile_definitions(jlens_${name} PRIVATE
    JLENS_TEST_FIXTURES="${CMAKE_CURRENT_SOURCE_DIR}/fixtures"
    JLENS_TEST_GOLDEN="${CMAKE_CURRENT_SOURCE_DIR}/golden")
  add_test(NAME jlens.${name} COMMAND jlens_${name})
  set_tests_properties(jlens.${name} PROPERTIES LABELS "jlens;cpu" SKIP_RETURN_CODE 77)
endfunction()

jlens_test(pt_reader_test)
jlens_test(lens_test)
jlens_test(negative_test)
jlens_test(readout_ref_test)
jlens_test(contract_test)
jlens_test(real_file_test)
if(JLENS_REAL_LENS)
  set_tests_properties(jlens.real_file_test PROPERTIES LABELS "jlens;cpu;external-model")
  add_test(NAME jlens.real_file_test_path COMMAND jlens_real_file_test "${JLENS_REAL_LENS}")
  set_tests_properties(jlens.real_file_test_path PROPERTIES LABELS "jlens;cpu;external-model")
endif()
