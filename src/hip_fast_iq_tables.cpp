#include "hip_fast_iq.hpp"

#include <cstring>
#include <vector>

#define GGML_COMMON_DECL_CPP
#include "ggml-common.h"
#undef GGML_COMMON_DECL_CPP

#define GGML_COMMON_IMPL_CPP
#include "ggml-common.h"
#undef GGML_COMMON_IMPL_CPP

namespace gfx900 {

IqTableBuf upload_iq_tables() {
    constexpr std::size_t sz_iq3s = sizeof(iq3s_grid);     // 512 * 4 = 2048
    constexpr std::size_t sz_iq3xxs = sizeof(iq3xxs_grid); // 256 * 4 = 1024
    constexpr std::size_t sz_iq2xxs = sizeof(iq2xxs_grid); // 256 * 8 = 2048
    constexpr std::size_t sz_iq2xs = sizeof(iq2xs_grid);   // 512 * 8 = 4096
    constexpr std::size_t sz_iq2s = sizeof(iq2s_grid);     // 1024 * 8 = 8192
    constexpr std::size_t sz_iq1s = sizeof(iq1s_grid);     // 2048 * 8 = 16384
    constexpr std::size_t total = sz_iq3s + sz_iq3xxs + sz_iq2xxs + sz_iq2xs + sz_iq2s + sz_iq1s;

    std::vector<std::uint8_t> host(total);
    std::size_t off = 0;
    const std::size_t off_iq3s = off;
    std::memcpy(host.data() + off, iq3s_grid, sz_iq3s);
    off += sz_iq3s;
    const std::size_t off_iq3xxs = off;
    std::memcpy(host.data() + off, iq3xxs_grid, sz_iq3xxs);
    off += sz_iq3xxs;
    const std::size_t off_iq2xxs = off;
    std::memcpy(host.data() + off, iq2xxs_grid, sz_iq2xxs);
    off += sz_iq2xxs;
    const std::size_t off_iq2xs = off;
    std::memcpy(host.data() + off, iq2xs_grid, sz_iq2xs);
    off += sz_iq2xs;
    const std::size_t off_iq2s = off;
    std::memcpy(host.data() + off, iq2s_grid, sz_iq2s);
    off += sz_iq2s;
    const std::size_t off_iq1s = off;
    std::memcpy(host.data() + off, iq1s_grid, sz_iq1s);
    off += sz_iq1s;

    IqTableBuf out;
    out.mem = DevBuf(total);
    hip_check(hipMemcpy(out.mem.get(), host.data(), total, hipMemcpyHostToDevice), "upload iq tables");
    const auto* base = out.mem.get<std::uint8_t>();
    out.view.iq3s = reinterpret_cast<const std::uint32_t*>(base + off_iq3s);
    out.view.iq3xxs = reinterpret_cast<const std::uint32_t*>(base + off_iq3xxs);
    out.view.iq2xxs = reinterpret_cast<const std::uint64_t*>(base + off_iq2xxs);
    out.view.iq2xs = reinterpret_cast<const std::uint64_t*>(base + off_iq2xs);
    out.view.iq2s = reinterpret_cast<const std::uint64_t*>(base + off_iq2s);
    out.view.iq1s = reinterpret_cast<const std::uint64_t*>(base + off_iq1s);
    return out;
}

} // namespace gfx900
