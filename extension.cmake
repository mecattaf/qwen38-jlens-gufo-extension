# Qwen3.8-27B jacobian lens as a gufo decision provider.
#
# The base model runs inside Gufo's own in-tree Qwen runner, reached through
# <gufo/ext/text.hpp> (FindTextProvider / ProbeTextProvider); nothing of the
# Qwen runtime is copied. Only <gufo/ext/...> headers and the gufo_ext_*
# libraries are used. See UPSTREAM.md.

# Host part: registration and the model-file check. No GPU code.
gufo_extension_target(
  NAME gufo_qwen38_jlens
  SOURCES
    src/qwen38/extension.cpp
    src/qwen38/probe.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
)

# The Qwen side (qwen-source): the activation source over core's Qwen runner,
# the readout head from the GGUF, the prompt tokenizer and the decision
# runner that routes the contract. Host code only; it serves the provider
# below and the CPU tests.
gufo_extension_target(
  NAME gufo_qwen38_jlens_qwen
  SOURCES
    src/jlens/contract.cpp
    src/jlens/lens.cpp
    src/jlens/pt_reader.cpp
    src/qwen38/decider.cpp
    src/qwen38/head_gguf.cpp
    src/qwen38/prompt.cpp
    src/qwen38/source_host.cpp
  LINK_LIBRARIES
    gufo_ext_runtime
    gufo_ext_core
    gufo::qwen_family
    Threads::Threads
)
if(TARGET gufo_qwen38_jlens_qwen)
  target_include_directories(gufo_qwen38_jlens_qwen PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  # The head is 1.27 G dequantized values at load: keep it optimized.
  target_compile_options(gufo_qwen38_jlens_qwen PRIVATE
    $<$<COMPILE_LANGUAGE:CXX>:-O2>)
endif()

# The decision provider. There is no CPU provider: a build without HIP has
# no provider and the extension says so.
gufo_extension_target(
  NAME gufo_qwen38_jlens_hip
  SOURCES
    src/jlens/readout_hip.cpp
    src/qwen38/provider.cpp
  LINK_LIBRARIES
    gufo_qwen38_jlens_qwen
    gufo_qwen38_jlens
    gufo_ext_hip
    gufo_ext_runtime
)
if(TARGET gufo_qwen38_jlens_hip)
  target_include_directories(gufo_qwen38_jlens_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
  # Device readout kernels (src/jlens/hip). The GEMM keeps the donor's flags
  # (fast math with finite-math checks kept); the row kernels are strict so
  # the hi/lo split and the reductions are never rearranged.
  gufo_extension_hip_sources(gufo_qwen38_jlens_hip
    SOURCES src/jlens/hip/half_gemm.hip.cpp
    OPTIONS -O3 -ffast-math -fno-finite-math-only
      -Wno-unused-command-line-argument
  )
  gufo_extension_hip_sources(gufo_qwen38_jlens_hip
    SOURCES src/jlens/hip/readout_kernels.hip.cpp
    OPTIONS -O3 -fno-fast-math -ffp-contract=off
      -Wno-unused-command-line-argument
  )
endif()
if(TARGET gufo_qwen38_jlens)
  target_include_directories(gufo_qwen38_jlens PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
endif()

# Tests of the Qwen side (qwen-source), for `ctest -R '^qwen38_jlens\.qwen_'`.
# CPU only. The model-backed ones read the files named by the cache variables
# below and skip (77) without them:
#   QWEN38_JLENS_Q4_GGUF         Qwen3.8-27B-UD-Q4_K_XL.gguf
#   QWEN38_JLENS_TOKENIZER_JSON  the checkpoint's tokenizer.json
#   QWEN38_JLENS_HEAD_REFERENCE  tests/tools/qwen_head_reference.py's output
#                                for QWEN38_JLENS_Q4_GGUF
if(BUILD_TESTING)
  set(QWEN38_JLENS_Q4_GGUF "none" CACHE FILEPATH
    "Qwen3.8-27B GGUF for the model-backed qwen38_jlens CPU tests")
  set(QWEN38_JLENS_TOKENIZER_JSON "none" CACHE FILEPATH
    "Qwen3.8-27B tokenizer.json for the qwen38_jlens tokenizer test")
  set(QWEN38_JLENS_HEAD_REFERENCE "none" CACHE FILEPATH
    "qwen_head_reference.py output for QWEN38_JLENS_Q4_GGUF")
endif()

# One CPU test binary of the Qwen side; NO_TEST builds it without a CTest
# entry (the caller adds its own).
function(_qwen38_jlens_qwen_test name labels)
  cmake_parse_arguments(ARG "NO_TEST" "" "SOURCES;ARGS" ${ARGN})
  set(target qwen38_jlens_qwen_${name}_test)
  gufo_extension_target(
    NAME ${target}
    SOURCES ${ARG_SOURCES}
    LINK_LIBRARIES
      gufo_qwen38_jlens_qwen
      gufo_qwen38_jlens
      gufo_ext_runtime
      gufo_ext_core
      gufo::qwen_family
  )
  if(NOT TARGET ${target} OR ARG_NO_TEST)
    return()
  endif()
  add_test(NAME qwen38_jlens.qwen_${name} COMMAND ${target} ${ARG_ARGS})
  set_tests_properties(qwen38_jlens.qwen_${name} PROPERTIES
    LABELS "qwen38_jlens;${labels}" SKIP_RETURN_CODE 77)
endfunction()

# Called with and without BUILD_TESTING: the registry needs every declared
# target defined, and gufo_extension_target creates a test target only when
# testing is on (requires ["testing"] in extension.json).
_qwen38_jlens_qwen_test(source "cpu;contract"
  SOURCES tests/qwen_source_test.cpp
  ARGS "${CMAKE_CURRENT_BINARY_DIR}/qwen38_jlens_scratch")
_qwen38_jlens_qwen_test(decider "cpu;contract"
  SOURCES tests/qwen_decider_test.cpp)
_qwen38_jlens_qwen_test(head "cpu;weights"
  SOURCES tests/qwen_head_test.cpp
  ARGS "${CMAKE_CURRENT_BINARY_DIR}/qwen38_jlens_scratch")
if(TARGET qwen38_jlens_qwen_head_test)
  add_test(NAME qwen38_jlens.qwen_head_q4
    COMMAND qwen38_jlens_qwen_head_test
      "${QWEN38_JLENS_Q4_GGUF}" "${QWEN38_JLENS_HEAD_REFERENCE}")
  set_tests_properties(qwen38_jlens.qwen_head_q4 PROPERTIES
    LABELS "qwen38_jlens;cpu;weights;external-model" SKIP_RETURN_CODE 77
    TIMEOUT 1200)
endif()
_qwen38_jlens_qwen_test(tokenizer "cpu;tokenization" NO_TEST
  SOURCES tests/qwen_tokenizer_test.cpp)
if(TARGET qwen38_jlens_qwen_tokenizer_test)
  # The interim fixture of this package, and the reference package's
  # prompts.json when it is in the tree; each through the GGUF (the shipped
  # path) and through the checkpoint's tokenizer.json.
  set(_qwen38_prompt_sets interim "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/qwen_prompts_interim.json")
  if(EXISTS "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/prompts.json")
    list(APPEND _qwen38_prompt_sets reference "${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures/prompts.json")
  endif()
  while(_qwen38_prompt_sets)
    list(POP_FRONT _qwen38_prompt_sets _set _file)
    foreach(_mode gguf json)
      if(_mode STREQUAL gguf)
        set(_source "${QWEN38_JLENS_Q4_GGUF}")
      else()
        set(_source "${QWEN38_JLENS_TOKENIZER_JSON}")
      endif()
      add_test(NAME qwen38_jlens.qwen_tokenizer_${_mode}_${_set}
        COMMAND qwen38_jlens_qwen_tokenizer_test ${_mode} "${_source}" "${_file}")
      set_tests_properties(qwen38_jlens.qwen_tokenizer_${_mode}_${_set} PROPERTIES
        LABELS "qwen38_jlens;cpu;tokenization;external-model" SKIP_RETURN_CODE 77)
    endforeach()
  endwhile()
endif()

install(FILES
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSE"
  "${GUFO_EXTENSION_BUILD_ROOT}/NOTICE"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/gufo.txt"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/gemma4.txt"
  "${GUFO_EXTENSION_BUILD_ROOT}/LICENSES/pplx-decider.txt"
  DESTINATION share/licenses/gufo/extensions/qwen38_jlens)

# Device readout test (written for the hardware round; skips with 77 without
# a HIP device) and the gate-G1 probe tool. The test needs nothing outside
# this branch. The probe also needs LensFile (jlens-core) and LoadQwenHead
# (qwen-source): it is defined once both sources exist, or when configured
# with -DJLENS_PROBE_COMPILE_ONLY=ON, which compiles it and fails at the link
# step until those land.
if(BUILD_TESTING AND NOT TARGET qwen38_jlens_tests)
  add_custom_target(qwen38_jlens_tests)
endif()
gufo_extension_target(
  NAME qwen38_jlens_hip_readout_test
  SOURCES tests/hip_readout_test.cpp
  LINK_LIBRARIES gufo_qwen38_jlens_hip gufo_ext_hip gufo_ext_runtime
)
if(TARGET qwen38_jlens_hip_readout_test)
  add_test(NAME qwen38_jlens.hip_readout COMMAND qwen38_jlens_hip_readout_test)
  set_tests_properties(qwen38_jlens.hip_readout PROPERTIES
    LABELS "qwen38_jlens;gpu;hip;gfx1151" SKIP_RETURN_CODE 77)
  if(TARGET qwen38_jlens_tests)
    add_dependencies(qwen38_jlens_tests qwen38_jlens_hip_readout_test)
  endif()
endif()

# The gate-G1 probe: LensFile and LoadQwenHead come from the Qwen-side library.
gufo_extension_target(
  NAME jlens_readout_probe
  SOURCES tools/jlens_readout_probe.cpp
  LINK_LIBRARIES gufo_qwen38_jlens_qwen gufo_qwen38_jlens_hip gufo_ext_hip gufo_ext_runtime
)

# The gate-G2 capture: the host's residual stream as .npy (needs the GPU).
gufo_extension_target(
  NAME jlens_capture_acts
  SOURCES tools/jlens_capture_acts.cpp
  LINK_LIBRARIES gufo_qwen38_jlens_qwen gufo_ext_runtime gufo_ext_core
)
# A standalone tool has no host to register the in-tree Qwen text provider; in an in-tree build the tool links the Qwen
# module and registers it itself (tools/jlens_capture_acts.cpp). Test role only; the SDK route never builds this target.
if(TARGET jlens_capture_acts AND TARGET gufo_qwen_hip)
  target_link_libraries(jlens_capture_acts PRIVATE gufo_qwen_hip)
  target_compile_definitions(jlens_capture_acts PRIVATE JLENS_CAPTURE_REGISTER_QWEN=1)
endif()

# CPU tests of the base-agnostic lens code (jlens-core). The scalar reference
# readout is compiled into test targets only; the provider never links it.
# `real_file` skips (77) without a path; QWEN38_JLENS_REAL_LENS names one.
set(QWEN38_JLENS_REAL_LENS "none" CACHE FILEPATH
  "Qwen3.8-27B_jacobian_lens.pt for the qwen38_jlens real-file CPU test")
foreach(_t pt_reader lens negative readout_ref contract real_file)
  gufo_extension_target(
    NAME qwen38_jlens_core_${_t}_test
    SOURCES tests/${_t}_test.cpp src/jlens/readout_ref.cpp
    LINK_LIBRARIES gufo_qwen38_jlens_qwen gufo_ext_runtime
  )
  if(TARGET qwen38_jlens_core_${_t}_test)
    target_compile_definitions(qwen38_jlens_core_${_t}_test PRIVATE
      JLENS_TEST_FIXTURES="${GUFO_EXTENSION_BUILD_ROOT}/tests/fixtures"
      JLENS_TEST_GOLDEN="${GUFO_EXTENSION_BUILD_ROOT}/tests/golden")
    target_include_directories(qwen38_jlens_core_${_t}_test PRIVATE
      "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
    add_test(NAME qwen38_jlens.core_${_t} COMMAND qwen38_jlens_core_${_t}_test)
    set_tests_properties(qwen38_jlens.core_${_t} PROPERTIES
      LABELS "qwen38_jlens;cpu" SKIP_RETURN_CODE 77)
  endif()
endforeach()
if(TARGET qwen38_jlens_core_real_file_test AND NOT QWEN38_JLENS_REAL_LENS STREQUAL "none")
  add_test(NAME qwen38_jlens.core_real_file_path
    COMMAND qwen38_jlens_core_real_file_test "${QWEN38_JLENS_REAL_LENS}" --expect 63 5120)
  set_tests_properties(qwen38_jlens.core_real_file_path PROPERTIES
    LABELS "qwen38_jlens;cpu;external-model" SKIP_RETURN_CODE 77)
endif()
