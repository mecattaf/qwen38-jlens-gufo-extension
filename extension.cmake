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

# The decision provider. There is no CPU provider: a build without HIP has
# no provider and the extension says so.
gufo_extension_target(
  NAME gufo_qwen38_jlens_hip
  SOURCES
    src/jlens/readout_hip.cpp
    src/qwen38/provider.cpp
  LINK_LIBRARIES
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

set(_jlens_probe_sources tools/jlens_readout_probe.cpp)
set(_jlens_probe_ready TRUE)
foreach(_dep src/jlens/lens.cpp src/qwen38/head_gguf.cpp)
  if(EXISTS "${GUFO_EXTENSION_BUILD_ROOT}/${_dep}")
    list(APPEND _jlens_probe_sources ${_dep})
  else()
    set(_jlens_probe_ready FALSE)
  endif()
endforeach()
if(_jlens_probe_ready OR JLENS_PROBE_COMPILE_ONLY)
  gufo_extension_target(
    NAME jlens_readout_probe
    SOURCES ${_jlens_probe_sources}
    LINK_LIBRARIES gufo_qwen38_jlens_hip gufo_ext_hip gufo_ext_runtime
  )
endif()
