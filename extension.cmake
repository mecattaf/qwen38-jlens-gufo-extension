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
    src/qwen38/provider.cpp
  LINK_LIBRARIES
    gufo_qwen38_jlens
    gufo_ext_hip
    gufo_ext_runtime
)
if(TARGET gufo_qwen38_jlens_hip)
  target_include_directories(gufo_qwen38_jlens_hip PUBLIC
    "$<BUILD_INTERFACE:${GUFO_EXTENSION_BUILD_ROOT}>")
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
