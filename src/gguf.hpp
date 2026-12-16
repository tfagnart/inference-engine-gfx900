#pragma once

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <span>
#include <string>
#include <string_view>
#include <variant>
#include <vector>

namespace gfx900 {

struct GgufTensor {
    std::string name;
    std::vector<std::uint64_t> shape;
    std::uint32_t type;
    std::span<const std::byte> bytes;
};

// Reads little-endian GGUF v3. Views are valid while the reader and its backing file are unchanged.
class GgufFile {
public:
    explicit GgufFile(const std::filesystem::path& path);
    ~GgufFile();

    GgufFile(const GgufFile&) = delete;
    GgufFile& operator=(const GgufFile&) = delete;

    const GgufTensor& tensor(std::string_view name) const;
    std::span<const GgufTensor> tensors() const noexcept;
    std::optional<std::string_view> metadata_string(std::string_view key) const;
    std::optional<std::span<const std::string_view>> metadata_string_array(std::string_view key) const;
    std::optional<std::uint64_t> metadata_unsigned(std::string_view key) const;
    std::optional<std::int32_t> metadata_int32(std::string_view key) const;
    std::optional<float> metadata_float32(std::string_view key) const;
    std::optional<std::span<const std::uint64_t>> metadata_uint64_array(std::string_view key) const;
    std::optional<std::span<const std::int32_t>> metadata_int32_array(std::string_view key) const;
    std::optional<std::span<const float>> metadata_float32_array(std::string_view key) const;
    std::optional<std::span<const std::uint8_t>> metadata_bool_array(std::string_view key) const;

private:
    struct Mapping;
    using Metadata =
        std::variant<std::monostate, std::string_view, std::uint64_t, std::int32_t, float,
                     std::vector<std::uint64_t>, std::vector<std::int32_t>, std::vector<float>,
                     std::span<const std::uint8_t>, std::vector<std::string_view>>;

    template<typename Number>
    std::optional<std::span<const Number>> metadata_numeric_array(std::string_view key) const;

    std::unique_ptr<Mapping> mapping_;
    std::map<std::string_view, Metadata> metadata_;
    std::vector<GgufTensor> tensors_;
    std::map<std::string, std::size_t, std::less<>> tensor_index_;
};

} // namespace gfx900
