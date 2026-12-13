// SPDX-License-Identifier: Apache-2.0
// Device readout, see readout_hip.hpp. Per chunk of at most 256 rows
// (layer-major, so each layer's rows are contiguous):
//   y = J_l h (anchor layer: y = h)       half GEMM, hi + lo halves of h
//   y = y * rsqrt(mean(y^2) + eps) * w    row kernel
//   y = y * output_scale                  folded into the same kernel
//   z = W_U y                             half GEMM into fp32 [rows][vocab]
//   z = cap * tanh(z / cap)               when cap > 0
//   lse = logsumexp(z)                    row kernel
// then z goes to the host, where the top-k is selected (partial sort) and
// logprob = logit - lse. The GEMM, its WMMA chains and the weight layout
// come from gemmascope-gufo-extension (MIT); see UPSTREAM.md. Top-k selection
// follows the shape of gemmascope's sae.cpp (heap scan, ties to the lower id).
#include "src/jlens/readout_hip.hpp"

#include <hip/hip_fp16.h>
#include <hip/hip_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <utility>

#include "src/jlens/hip/half_gemm.hpp"
#include "src/jlens/hip/readout_kernels.hpp"

#define JLENS_HIP_CHECK(call)                                                \
  do {                                                                       \
    const hipError_t jlens_err_ = (call);                                    \
    if (jlens_err_ != hipSuccess) {                                          \
      throw std::runtime_error(std::string("jlens HIP error at ") + __FILE__ \
                               + ":" + std::to_string(__LINE__) + " (" #call \
                               "): " + hipGetErrorString(jlens_err_));       \
    }                                                                        \
  } while (0)

namespace jlens {
namespace {

constexpr std::size_t kMaxChunkRows = 256;

/// A device allocation, freed on destruction (errors are logged, not thrown).
class DeviceBuffer {
 public:
  DeviceBuffer() = default;
  explicit DeviceBuffer(std::size_t bytes, const char* what) : bytes_(bytes) {
    // A 4 KiB zeroed tail follows every buffer so a stray vector load at the
    // end of a matrix reads zeros, as in the donor's weight upload.
    const hipError_t err = hipMalloc(&ptr_, bytes + kTail);
    if (err != hipSuccess) {
      ptr_ = nullptr;
      throw std::runtime_error(std::string("jlens HIP error: hipMalloc of ") +
                               std::to_string(bytes) + " bytes for " + what +
                               ": " + hipGetErrorString(err));
    }
    JLENS_HIP_CHECK(hipMemset(static_cast<char*>(ptr_) + bytes, 0, kTail));
  }
  DeviceBuffer(const DeviceBuffer&) = delete;
  DeviceBuffer& operator=(const DeviceBuffer&) = delete;
  DeviceBuffer(DeviceBuffer&& o) noexcept
      : ptr_(std::exchange(o.ptr_, nullptr)), bytes_(o.bytes_) {}
  DeviceBuffer& operator=(DeviceBuffer&& o) noexcept {
    if (this != &o) {
      Release();
      ptr_ = std::exchange(o.ptr_, nullptr);
      bytes_ = o.bytes_;
    }
    return *this;
  }
  ~DeviceBuffer() { Release(); }

  template <typename T = void>
  T* get() const noexcept {
    return static_cast<T*>(ptr_);
  }
  std::size_t bytes() const noexcept { return bytes_; }

 private:
  static constexpr std::size_t kTail = 4096;
  void Release() noexcept {
    if (ptr_ != nullptr) {
      const hipError_t err = hipFree(ptr_);
      if (err != hipSuccess) {
        std::fprintf(stderr, "jlens: hipFree failed: %s\n",
                     hipGetErrorString(err));
      }
      ptr_ = nullptr;
    }
  }
  void* ptr_{nullptr};
  std::size_t bytes_{0};
};

/// Copies host bytes to the device in slices so a 2.4 GiB source never needs
/// one giant staging transfer.
void Upload(void* dst, const void* src, std::size_t bytes) {
  constexpr std::size_t kSlice = std::size_t{256} << 20;
  for (std::size_t off = 0; off < bytes; off += kSlice) {
    const std::size_t n = std::min(kSlice, bytes - off);
    JLENS_HIP_CHECK(hipMemcpy(static_cast<char*>(dst) + off,
                              static_cast<const char*>(src) + off, n,
                              hipMemcpyHostToDevice));
  }
}

struct Candidate {
  float value;
  std::uint32_t id;
};

// Strictly better: larger logit, then lower id.
bool Better(const Candidate& a, const Candidate& b) {
  return a.value > b.value || (a.value == b.value && a.id < b.id);
}

/// The k best of z[0..n) as a heap scan; returned best first.
std::vector<Candidate> TopK(const float* z, std::size_t n, std::size_t k) {
  std::vector<Candidate> heap;
  heap.reserve(k);
  for (std::size_t i = 0; i < n; ++i) {
    const Candidate c{z[i], static_cast<std::uint32_t>(i)};
    if (heap.size() < k) {
      heap.push_back(c);
      std::push_heap(heap.begin(), heap.end(), Better);
    } else if (Better(c, heap.front())) {
      std::pop_heap(heap.begin(), heap.end(), Better);
      heap.back() = c;
      std::push_heap(heap.begin(), heap.end(), Better);
    }
  }
  std::sort_heap(heap.begin(), heap.end(), Better);
  return heap;
}

class HipReadout final : public Readout {
 public:
  HipReadout(std::size_t d_model, std::vector<std::uint32_t> source_layers,
             LensLayerSource layer_source, const HeadSpec& head,
             const HipOptions& options)
      : d_(d_model),
        vocab_(head.vocab),
        eps_(head.norm_eps),
        output_scale_(head.output_scale),
        softcap_(head.logit_softcap),
        anchor_(head.anchor_layer),
        options_(options),
        layer_source_(std::move(layer_source)),
        lens_layers_(source_layers.begin(), source_layers.end()) {
    Validate(head, source_layers);
    chunk_ = std::clamp<std::size_t>(options_.chunk_rows, 1, kMaxChunkRows);
    if (options_.device >= 0) {
      JLENS_HIP_CHECK(hipSetDevice(options_.device));
    }
    JLENS_HIP_CHECK(hipStreamCreateWithFlags(&stream_, hipStreamNonBlocking));
    try {
      unembed_ = DeviceBuffer(vocab_ * d_ * sizeof(std::uint16_t), "unembedding");
      Upload(unembed_.get(), head.unembed_f16.data(),
             vocab_ * d_ * sizeof(std::uint16_t));
      norm_ = DeviceBuffer(d_ * sizeof(float), "norm weight");
      Upload(norm_.get(), head.norm_weight.data(), d_ * sizeof(float));
      x_ = DeviceBuffer(chunk_ * d_ * sizeof(float), "h rows");
      y_ = DeviceBuffer(chunk_ * d_ * sizeof(float), "y rows");
      hi_ = DeviceBuffer(chunk_ * d_ * sizeof(__half), "hi rows");
      lo_ = DeviceBuffer(chunk_ * d_ * sizeof(__half), "lo rows");
      z_ = DeviceBuffer(chunk_ * vocab_ * sizeof(float), "logits");
      lse_ = DeviceBuffer(chunk_ * sizeof(float), "logsumexp");
      flags_ = DeviceBuffer(2 * sizeof(std::uint32_t), "flags");
    } catch (...) {
      DestroyStream();
      throw;
    }
  }

  ~HipReadout() override {
    // Free every device buffer while the stream and device are still valid.
    (void)hipStreamSynchronize(stream_);
    resident_.clear();
    lru_.clear();
    DestroyStream();
  }

  std::vector<ReadoutRow> Run(const Activations& act,
                              std::span<const std::uint32_t> positions,
                              std::size_t top_k) override {
    std::lock_guard<std::mutex> lock(run_mutex_);
    CheckRequest(act, positions, top_k);
    const std::size_t n_layers = act.layers.size();
    const std::size_t n_pos = positions.size();
    const std::size_t total = n_layers * n_pos;
    std::vector<ReadoutRow> out(total);
    std::vector<float> host_z(chunk_ * vocab_);
    std::vector<float> host_lse(chunk_);
    std::vector<float> host_h(chunk_ * d_);
    const std::size_t per_token = n_layers * d_;

    for (std::size_t start = 0; start < total; start += chunk_) {
      const std::size_t n = std::min(chunk_, total - start);
      // Row r of the chunk is (layer index, position index) of row start + r.
      for (std::size_t r = 0; r < n; ++r) {
        const std::size_t li = (start + r) / n_pos;
        const std::size_t pi = (start + r) % n_pos;
        std::memcpy(host_h.data() + r * d_,
                    act.values.data() + positions[pi] * per_token + li * d_,
                    d_ * sizeof(float));
      }
      JLENS_HIP_CHECK(hipMemsetAsync(flags_.get(), 0,
                                     2 * sizeof(std::uint32_t), stream_));
      JLENS_HIP_CHECK(hipMemcpyAsync(x_.get(), host_h.data(),
                                     n * d_ * sizeof(float),
                                     hipMemcpyHostToDevice, stream_));
      auto* flag_overflow = flags_.get<std::uint32_t>();
      auto* flag_nonfinite = flag_overflow + 1;
      rocm::SplitHalf(x_.get<float>(), hi_.get<__half>(), lo_.get<__half>(),
                      n * d_, flag_overflow, stream_);
      JLENS_HIP_CHECK(hipGetLastError());

      // y = J_l h per layer segment.
      for (std::size_t r = 0; r < n;) {
        const std::size_t li = (start + r) / n_pos;
        std::size_t end = r + 1;
        while (end < n && (start + end) / n_pos == li) {
          ++end;
        }
        const std::uint32_t layer = act.layers[li];
        const std::size_t rows = end - r;
        if (layer == anchor_) {
          JLENS_HIP_CHECK(hipMemcpyAsync(
              y_.get<float>() + r * d_, x_.get<float>() + r * d_,
              rows * d_ * sizeof(float), hipMemcpyDeviceToDevice, stream_));
        } else {
          const void* j = LayerMatrix(layer);
          Gemm(j, hi_.get<__half>() + r * d_, lo_.get<__half>() + r * d_,
               y_.get<float>() + r * d_, rows, d_, d_);
        }
        r = end;
      }

      rocm::RmsNormScale(y_.get<float>(), norm_.get<float>(),
                         static_cast<std::uint32_t>(n),
                         static_cast<std::uint32_t>(d_), eps_, output_scale_,
                         stream_);
      JLENS_HIP_CHECK(hipGetLastError());
      rocm::SplitHalf(y_.get<float>(), hi_.get<__half>(), lo_.get<__half>(),
                      n * d_, flag_overflow, stream_);
      JLENS_HIP_CHECK(hipGetLastError());
      Gemm(unembed_.get(), hi_.get<__half>(), lo_.get<__half>(),
           z_.get<float>(), n, vocab_, d_);
      if (softcap_ > 0.0F) {
        rocm::Softcap(z_.get<float>(), n * vocab_, softcap_, stream_);
        JLENS_HIP_CHECK(hipGetLastError());
      }
      rocm::LogSumExp(z_.get<float>(), lse_.get<float>(),
                      static_cast<std::uint32_t>(n),
                      static_cast<std::uint32_t>(vocab_), flag_nonfinite,
                      stream_);
      JLENS_HIP_CHECK(hipGetLastError());
      std::uint32_t flags[2] = {0, 0};
      JLENS_HIP_CHECK(hipMemcpyAsync(host_z.data(), z_.get(),
                                     n * vocab_ * sizeof(float),
                                     hipMemcpyDeviceToHost, stream_));
      JLENS_HIP_CHECK(hipMemcpyAsync(host_lse.data(), lse_.get(),
                                     n * sizeof(float), hipMemcpyDeviceToHost,
                                     stream_));
      JLENS_HIP_CHECK(hipMemcpyAsync(flags, flags_.get(), sizeof(flags),
                                     hipMemcpyDeviceToHost, stream_));
      JLENS_HIP_CHECK(hipStreamSynchronize(stream_));
      if (flags[0] != 0) {
        throw std::runtime_error(
            "jlens readout: " + std::to_string(flags[0]) +
            " activation value(s) are non-finite or beyond the binary16 range");
      }
      if (flags[1] != 0) {
        throw std::runtime_error("jlens readout: " + std::to_string(flags[1]) +
                                 " non-finite logit(s) in the chunk");
      }

      SelectTopK(host_z.data(), host_lse.data(), n, top_k, start, n_pos,
                 act.layers, positions, out);
    }
    return out;
  }

 private:
  void Validate(const HeadSpec& head,
                const std::vector<std::uint32_t>& source_layers) const {
    if (d_ == 0 || d_ % 32 != 0) {
      throw std::runtime_error(
          "jlens readout: d_model must be a positive multiple of 32, got " +
          std::to_string(d_));
    }
    if (head.d_model != d_) {
      throw std::runtime_error("jlens readout: head d_model " +
                               std::to_string(head.d_model) +
                               " differs from the lens d_model " +
                               std::to_string(d_));
    }
    if (vocab_ == 0) {
      throw std::runtime_error("jlens readout: empty vocabulary");
    }
    if (head.unembed_f16.size() != vocab_ * d_) {
      throw std::runtime_error(
          "jlens readout: unembedding has " +
          std::to_string(head.unembed_f16.size()) + " values, expected " +
          std::to_string(vocab_) + " x " + std::to_string(d_));
    }
    if (head.norm_weight.size() != d_) {
      throw std::runtime_error(
          "jlens readout: norm weight has " +
          std::to_string(head.norm_weight.size()) + " values, expected " +
          std::to_string(d_));
    }
    if (!(eps_ >= 0.0F) || !std::isfinite(output_scale_) ||
        !std::isfinite(softcap_) || softcap_ < 0.0F) {
      throw std::runtime_error(
          "jlens readout: norm_eps, output_scale and logit_softcap must be "
          "finite and non-negative (output_scale may be any finite value)");
    }
    if (!layer_source_) {
      throw std::runtime_error("jlens readout: no layer source");
    }
    (void)source_layers;
  }

  void CheckRequest(const Activations& act,
                    std::span<const std::uint32_t> positions,
                    std::size_t top_k) const {
    if (act.width != d_) {
      throw std::runtime_error("jlens readout: activations are " +
                               std::to_string(act.width) + " wide, lens is " +
                               std::to_string(d_));
    }
    if (act.values.size() != act.rows * act.layers.size() * act.width) {
      throw std::runtime_error(
          "jlens readout: activations hold " +
          std::to_string(act.values.size()) + " values, expected rows x layers"
          " x width = " +
          std::to_string(act.rows * act.layers.size() * act.width));
    }
    if (top_k == 0 || top_k > vocab_) {
      throw std::runtime_error("jlens readout: top_k " + std::to_string(top_k) +
                               " is outside 1.." + std::to_string(vocab_));
    }
    for (const std::uint32_t p : positions) {
      if (p >= act.rows) {
        throw std::runtime_error("jlens readout: position " +
                                 std::to_string(p) + " is past the " +
                                 std::to_string(act.rows) + " activation rows");
      }
    }
    for (const std::uint32_t layer : act.layers) {
      if (layer != anchor_ && lens_layers_.count(layer) == 0) {
        throw std::runtime_error("jlens readout: the lens has no matrix for layer " +
                                 std::to_string(layer));
      }
    }
  }

  /// out = W x for the n rows (hi, then += lo when splitting).
  void Gemm(const void* w, const __half* hi, const __half* lo, float* out,
            std::size_t rows, std::size_t m, std::size_t k) {
    if (!rocm::HalfGemm(w, hi, out, rows, m, k, false, stream_)) {
      throw std::runtime_error("jlens readout: GEMM shape not supported (k " +
                               std::to_string(k) + ")");
    }
    JLENS_HIP_CHECK(hipGetLastError());
    if (options_.split_activations) {
      rocm::HalfGemm(w, lo, out, rows, m, k, true, stream_);
      JLENS_HIP_CHECK(hipGetLastError());
    }
  }

  /// The device J matrix of `layer`, uploaded on first use.
  const void* LayerMatrix(std::uint32_t layer) {
    auto it = resident_.find(layer);
    if (it != resident_.end()) {
      lru_.splice(lru_.begin(), lru_, it->second.pos);
      return it->second.buffer.get();
    }
    const std::span<const std::uint16_t> j = layer_source_(layer);
    if (j.size() != d_ * d_) {
      throw std::runtime_error("jlens readout: J for layer " +
                               std::to_string(layer) + " has " +
                               std::to_string(j.size()) + " values, expected " +
                               std::to_string(d_ * d_));
    }
    const std::size_t cap = options_.max_resident_layers == 0
                                ? lens_layers_.size()
                                : options_.max_resident_layers;
    while (!lru_.empty() && resident_.size() >= std::max<std::size_t>(cap, 1)) {
      // hipFree synchronizes the device, so no queued kernel still reads it.
      resident_.erase(lru_.back());
      lru_.pop_back();
    }
    Resident entry;
    entry.buffer = DeviceBuffer(d_ * d_ * sizeof(std::uint16_t), "J layer");
    Upload(entry.buffer.get(), j.data(), d_ * d_ * sizeof(std::uint16_t));
    lru_.push_front(layer);
    entry.pos = lru_.begin();
    const void* ptr = entry.buffer.get();
    resident_.emplace(layer, std::move(entry));
    return ptr;
  }

  void SelectTopK(const float* z, const float* lse, std::size_t n,
                  std::size_t top_k, std::size_t start, std::size_t n_pos,
                  const std::vector<std::uint32_t>& layers,
                  std::span<const std::uint32_t> positions,
                  std::vector<ReadoutRow>& out) const {
    const auto work = [&](std::size_t lo, std::size_t hi) {
      for (std::size_t r = lo; r < hi; ++r) {
        const std::vector<Candidate> best = TopK(z + r * vocab_, vocab_, top_k);
        ReadoutRow& row = out[start + r];
        row.layer = layers[(start + r) / n_pos];
        row.position = positions[(start + r) % n_pos];
        row.ids.resize(top_k);
        row.logits.resize(top_k);
        row.logprobs.resize(top_k);
        for (std::size_t i = 0; i < top_k; ++i) {
          row.ids[i] = best[i].id;
          row.logits[i] = best[i].value;
          row.logprobs[i] = best[i].value - lse[r];
        }
      }
    };
    unsigned threads = options_.top_k_threads;
    if (threads == 0) {
      threads = std::min(16U, std::max(1U, std::thread::hardware_concurrency()));
    }
    threads = static_cast<unsigned>(std::min<std::size_t>(threads, n));
    if (threads <= 1) {
      work(0, n);
      return;
    }
    std::vector<std::thread> pool;
    pool.reserve(threads);
    for (unsigned t = 0; t < threads; ++t) {
      pool.emplace_back(work, n * t / threads, n * (t + 1) / threads);
    }
    for (auto& th : pool) {
      th.join();
    }
  }

  void DestroyStream() noexcept {
    if (stream_ != nullptr) {
      (void)hipStreamDestroy(stream_);
      stream_ = nullptr;
    }
  }

  struct Resident {
    DeviceBuffer buffer;
    std::list<std::uint32_t>::iterator pos;
  };

  std::size_t d_;
  std::size_t vocab_;
  float eps_;
  float output_scale_;
  float softcap_;
  std::uint32_t anchor_;
  HipOptions options_;
  LensLayerSource layer_source_;
  std::unordered_set<std::uint32_t> lens_layers_;
  std::size_t chunk_{kMaxChunkRows};
  hipStream_t stream_{nullptr};
  std::mutex run_mutex_;
  DeviceBuffer unembed_, norm_, x_, y_, hi_, lo_, z_, lse_, flags_;
  std::list<std::uint32_t> lru_;
  std::unordered_map<std::uint32_t, Resident> resident_;
};

}  // namespace

std::unique_ptr<Readout> CreateHip(std::size_t d_model,
                                   std::vector<std::uint32_t> source_layers,
                                   LensLayerSource layer_source,
                                   const HeadSpec& head,
                                   const HipOptions& options) {
  return std::make_unique<HipReadout>(d_model, std::move(source_layers),
                                      std::move(layer_source), head, options);
}

}  // namespace jlens
