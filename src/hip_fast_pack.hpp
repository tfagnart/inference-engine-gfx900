#pragma once

// Host-side weight packing for fast mode (HIP runtime required). Q8_0 and Q6_K blocks are only
// 2-byte aligned in the GGUF, so they are split into aligned structure-of-arrays at upload time.
// Same-width tensors of one type can be concatenated row-wise into a single device matrix.

#include "gguf.hpp"
#include "hip_fast_kernels.hpp"

#include <hip/hip_runtime_api.h>

#include <cstdint>
#include <cstring>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace gfx900 {

inline void hip_check(hipError_t status, const std::string& what) {
    if (status != hipSuccess) throw std::runtime_error(what + ": " + hipGetErrorString(status));
}

class DevBuf {
public:
    DevBuf() = default;
    explicit DevBuf(std::size_t bytes) : size_(bytes) {
        hip_check(hipMalloc(&ptr_, bytes ? bytes : 1), "hipMalloc " + std::to_string(bytes));
    }
    DevBuf(const DevBuf&) = delete;
    DevBuf& operator=(const DevBuf&) = delete;
    DevBuf(DevBuf&& o) noexcept : ptr_(std::exchange(o.ptr_, nullptr)), size_(std::exchange(o.size_, 0)) {}
    DevBuf& operator=(DevBuf&& o) noexcept {
        if (this != &o) {
            reset();
            ptr_ = std::exchange(o.ptr_, nullptr);
            size_ = std::exchange(o.size_, 0);
        }
        return *this;
    }
    ~DevBuf() { reset(); }
    void reset() {
        if (ptr_) (void)hipFree(ptr_);
        ptr_ = nullptr;
        size_ = 0;
    }
    template <class T = void>
    T* get() const {
        return static_cast<T*>(ptr_);
    }
    std::size_t size() const { return size_; }

private:
    void* ptr_ = nullptr;
    std::size_t size_ = 0;
};

struct DevWeight {
    WeightView view;
    DevBuf a, b;
    std::size_t rows = 0, width = 0, bytes = 0;
};

inline WFmt wfmt_from_ggml(std::uint32_t type) {
    switch (type) {
    case 0: return WFmt::F32;
    case 30: return WFmt::BF16;
    case 8: return WFmt::Q8_0;
    case 12: return WFmt::Q4_K;
    case 13: return WFmt::Q5_K;
    case 14: return WFmt::Q6_K;
    case 23: return WFmt::IQ4_XS;
    default: throw std::runtime_error("fast mode: unsupported dense tensor type " + std::to_string(type));
    }
}

inline std::size_t tensor_rows(const GgufTensor& t) {
    return t.shape.size() >= 2 ? static_cast<std::size_t>(t.shape[1]) : 1;
}

// Uploads one or more tensors (identical type and width) as one row-concatenated matrix.
inline DevWeight upload_weight(std::span<const GgufTensor* const> parts) {
    if (parts.empty()) throw std::runtime_error("upload_weight: no tensors");
    DevWeight out;
    const auto type = parts[0]->type;
    const auto fmt = wfmt_from_ggml(type);
    out.width = static_cast<std::size_t>(parts[0]->shape[0]);
    for (const auto* t : parts) {
        if (t->type != type || t->shape[0] != out.width || t->shape.size() > 2) {
            throw std::runtime_error("upload_weight: incompatible tensors: " + t->name);
        }
        out.rows += tensor_rows(*t);
    }
    out.view.fmt = fmt;
    if (fmt == WFmt::Q8_0) {
        std::vector<std::int8_t> qs;
        std::vector<std::uint16_t> sc;
        for (const auto* t : parts) {
            const std::size_t blocks = t->bytes.size() / 34;
            if (blocks * 34 != t->bytes.size()) throw std::runtime_error("bad Q8_0 size: " + t->name);
            const std::size_t base = qs.size(), sbase = sc.size();
            qs.resize(base + blocks * 32);
            sc.resize(sbase + blocks);
            const auto* src = reinterpret_cast<const std::uint8_t*>(t->bytes.data());
            for (std::size_t i = 0; i < blocks; ++i) {
                std::memcpy(&sc[sbase + i], src + i * 34, 2);
                std::memcpy(&qs[base + i * 32], src + i * 34 + 2, 32);
            }
        }
        out.a = DevBuf(qs.size());
        out.b = DevBuf(sc.size() * 2);
        hip_check(hipMemcpy(out.a.get(), qs.data(), qs.size(), hipMemcpyHostToDevice), "upload q8 qs");
        hip_check(hipMemcpy(out.b.get(), sc.data(), sc.size() * 2, hipMemcpyHostToDevice), "upload q8 scales");
        out.bytes = qs.size() + sc.size() * 2;
    } else if (fmt == WFmt::Q6_K) {
        std::vector<std::uint8_t> payload;
        std::vector<std::uint16_t> dh;
        for (const auto* t : parts) {
            const std::size_t blocks = t->bytes.size() / 210;
            if (blocks * 210 != t->bytes.size()) throw std::runtime_error("bad Q6_K size: " + t->name);
            const std::size_t base = payload.size(), dbase = dh.size();
            payload.resize(base + blocks * 208);
            dh.resize(dbase + blocks);
            const auto* src = reinterpret_cast<const std::uint8_t*>(t->bytes.data());
            for (std::size_t i = 0; i < blocks; ++i) {
                std::memcpy(&payload[base + i * 208], src + i * 210, 208);
                std::memcpy(&dh[dbase + i], src + i * 210 + 208, 2);
            }
        }
        out.a = DevBuf(payload.size());
        out.b = DevBuf(dh.size() * 2);
        hip_check(hipMemcpy(out.a.get(), payload.data(), payload.size(), hipMemcpyHostToDevice), "upload q6 payload");
        hip_check(hipMemcpy(out.b.get(), dh.data(), dh.size() * 2, hipMemcpyHostToDevice), "upload q6 d");
        out.bytes = payload.size() + dh.size() * 2;
    } else {
        std::size_t total = 0;
        for (const auto* t : parts) total += t->bytes.size();
        out.a = DevBuf(total);
        std::size_t off = 0;
        for (const auto* t : parts) {
            hip_check(hipMemcpy(out.a.get<std::uint8_t>() + off, t->bytes.data(), t->bytes.size(),
                                hipMemcpyHostToDevice),
                      "upload " + t->name);
            off += t->bytes.size();
        }
        out.bytes = total;
    }
    out.view.data = out.a.get();
    out.view.aux = out.b.get();
    return out;
}

inline DevWeight upload_weight(const GgufTensor& t) {
    const GgufTensor* one[1] = {&t};
    return upload_weight(std::span<const GgufTensor* const>(one, 1));
}

} // namespace gfx900
