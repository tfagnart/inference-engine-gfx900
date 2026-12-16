#include "gguf.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cerrno>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <system_error>
#include <utility>

#include <fcntl.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <unistd.h>

namespace gfx900 {
namespace {

constexpr std::size_t header_size = 24;
constexpr std::size_t default_alignment = 32;
// shortcut: the known headers fit within 16 MiB, recheck when adding another GGUF export.
constexpr std::size_t max_header_size = 16 * 1024 * 1024;

class Cursor {
public:
    explicit Cursor(std::span<const std::byte> bytes) : remaining_(bytes) {}

    std::size_t remaining() const noexcept { return remaining_.size(); }

    std::span<const std::byte> take(std::uint64_t size) {
        if (size > remaining()) {
            throw std::runtime_error("truncated or oversized GGUF header");
        }
        const auto result = remaining_.first(static_cast<std::size_t>(size));
        remaining_ = remaining_.subspan(result.size());
        return result;
    }

    std::uint64_t number(std::size_t width) {
        const auto bytes = take(width);
        std::uint64_t value = 0;
        for (auto it = bytes.rbegin(); it != bytes.rend(); ++it) {
            value = (value << 8) | std::to_integer<unsigned>(*it);
        }
        return value;
    }

    std::string_view string() {
        const auto bytes = take(number(8));
        return {reinterpret_cast<const char*>(bytes.data()), bytes.size()};
    }

private:
    std::span<const std::byte> remaining_;
};

enum class ValueType : std::uint32_t {
    uint8 = 0,
    uint16 = 2,
    uint32 = 4,
    int32 = 5,
    float32 = 6,
    boolean = 7,
    string = 8,
    array = 9,
    uint64 = 10,
};

// Minimum bytes per value, including length and type prefixes.
std::size_t value_width(ValueType type) {
    constexpr std::array widths{1u, 1u, 2u, 2u, 4u, 4u, 4u, 1u, 8u, 12u, 8u, 8u, 8u};
    const auto index = static_cast<std::uint32_t>(type);
    if (index >= widths.size()) {
        throw std::runtime_error("invalid GGUF metadata type");
    }
    return widths[index];
}

void check_booleans(std::span<const std::byte> bytes) {
    if (std::ranges::any_of(bytes, [](std::byte value) { return value > std::byte{1}; })) {
        throw std::runtime_error("invalid GGUF boolean");
    }
}

template<typename Number, typename Bits>
std::vector<Number> read_numeric_array(Cursor& cursor, std::uint64_t count) {
    std::vector<Number> values;
    values.reserve(count);
    for (std::uint64_t i = 0; i < count; ++i) {
        const auto bits = static_cast<Bits>(cursor.number(sizeof(Bits)));
        values.push_back(std::bit_cast<Number>(bits));
    }
    return values;
}

// Expose the flat array types the engine reads; validate skipped arrays too.
void read_array(Cursor& cursor, auto& value) {
    // At every nesting level, a pending array starts with the same type/count header.
    constexpr std::size_t array_header_size = 12;
    std::uint64_t pending_arrays = 1;
    bool nested = false;
    while (pending_arrays != 0) {
        --pending_arrays;
        const auto type = static_cast<ValueType>(cursor.number(4));
        const auto count = cursor.number(8);
        const auto width = value_width(type);
        const auto remaining = cursor.remaining();
        if (pending_arrays > remaining / array_header_size ||
            count > (remaining - pending_arrays * array_header_size) / width) {
            throw std::runtime_error("invalid GGUF metadata array length");
        }
        if (type == ValueType::array) {
            nested = true;
            pending_arrays += count;
        } else if (type == ValueType::string) {
            if (nested) {
                for (std::uint64_t i = 0; i < count; ++i) {
                    cursor.string();
                }
            } else {
                std::vector<std::string_view> strings;
                strings.reserve(count);
                for (std::uint64_t i = 0; i < count; ++i) {
                    strings.push_back(cursor.string());
                }
                value = std::move(strings);
            }
        } else if (type == ValueType::uint64 && !nested) {
            value = read_numeric_array<std::uint64_t, std::uint64_t>(cursor, count);
        } else if (type == ValueType::int32 && !nested) {
            value = read_numeric_array<std::int32_t, std::uint32_t>(cursor, count);
        } else if (type == ValueType::float32 && !nested) {
            value = read_numeric_array<float, std::uint32_t>(cursor, count);
        } else {
            const auto bytes = cursor.take(count * width);
            if (type == ValueType::boolean) {
                check_booleans(bytes);
                if (!nested) {
                    value = std::span{reinterpret_cast<const std::uint8_t*>(bytes.data()), bytes.size()};
                }
            }
        }
    }
}

bool valid_key(std::string_view key) {
    if (key.size() > 65535) {
        return false;
    }
    bool has_segment = false;
    for (const char c : key) {
        if ((c >= 'a' && c <= 'z') || (c >= '0' && c <= '9') || c == '_') {
            has_segment = true;
        } else if (c == '.' && has_segment) {
            has_segment = false;
        } else {
            return false;
        }
    }
    return has_segment;
}

struct Block {
    std::uint64_t elements;
    std::uint64_t bytes;
};

// GGML type IDs and serialized block sizes from ggml.h and ggml-common.h.
Block block_size(std::uint32_t type) {
    switch (type) {
    case 0:  return {1, 4};     // F32
    case 1:  return {1, 2};     // F16
    case 8:  return {32, 34};   // Q8_0
    case 12: return {256, 144}; // Q4_K
    case 13: return {256, 176}; // Q5_K
    case 14: return {256, 210}; // Q6_K
    case 16: return {256, 66};  // IQ2_XXS
    case 17: return {256, 74};  // IQ2_XS
    case 18: return {256, 98};  // IQ3_XXS
    case 21: return {256, 110}; // IQ3_S
    case 22: return {256, 82};  // IQ2_S
    case 23: return {256, 136}; // IQ4_XS
    case 29: return {256, 56};  // IQ1_M
    case 30: return {1, 2};     // BF16
    default: throw std::runtime_error("unsupported GGUF tensor type: " + std::to_string(type));
    }
}

std::uint64_t checked_product(std::uint64_t left, std::uint64_t right) {
    if (left > std::numeric_limits<std::uint64_t>::max() / right) {
        throw std::runtime_error("GGUF tensor size overflows");
    }
    return left * right;
}

std::uint64_t alignment_padding(std::uint64_t offset, std::size_t alignment) {
    return (alignment - offset % alignment) % alignment;
}

} // namespace

struct GgufFile::Mapping {
    explicit Mapping(const std::filesystem::path& path) {
        const struct Descriptor {
            int fd;
            ~Descriptor() {
                if (fd >= 0) {
                    ::close(fd);
                }
            }
        } file{::open(path.c_str(), O_RDONLY | O_CLOEXEC | O_NONBLOCK)};
        if (file.fd < 0) {
            const int error = errno;
            throw std::system_error(error, std::generic_category(), "open " + path.string());
        }
        struct stat info {};
        if (::fstat(file.fd, &info) < 0) {
            const int error = errno;
            throw std::system_error(error, std::generic_category(), "fstat " + path.string());
        }
        if (!S_ISREG(info.st_mode) || info.st_size < static_cast<off_t>(header_size) ||
            !std::in_range<std::ptrdiff_t>(info.st_size)) {
            throw std::runtime_error("invalid GGUF file size or file type: " + path.string());
        }
        size = static_cast<std::size_t>(info.st_size);
        address = ::mmap(nullptr, size, PROT_READ, MAP_PRIVATE, file.fd, 0);
        if (address == MAP_FAILED) {
            const int error = errno;
            throw std::system_error(error, std::generic_category(), "mmap " + path.string());
        }
    }

    ~Mapping() { ::munmap(address, size); }

    void* address;
    std::size_t size;
};

GgufFile::GgufFile(const std::filesystem::path& path) : mapping_(std::make_unique<Mapping>(path)) {
    const std::span file{static_cast<const std::byte*>(mapping_->address), mapping_->size};
    const auto header = file.first(std::min(file.size(), max_header_size));
    Cursor cursor(header);
    if (std::memcmp(cursor.take(4).data(), "GGUF", 4) != 0) {
        throw std::runtime_error("invalid GGUF magic");
    }
    if (cursor.number(4) != 3) {
        throw std::runtime_error("expected little-endian GGUF version 3");
    }
    const auto tensor_count = cursor.number(8);
    const auto metadata_count = cursor.number(8);
    constexpr std::size_t min_tensor_info = 8 + 1 + 4 + 8 + 4 + 8;
    constexpr std::size_t min_metadata = 8 + 1 + 4 + 1;
    if (tensor_count > cursor.remaining() / min_tensor_info ||
        metadata_count > (cursor.remaining() - tensor_count * min_tensor_info) / min_metadata) {
        throw std::runtime_error("GGUF counts exceed file size");
    }

    std::size_t alignment = default_alignment;
    for (std::uint64_t i = 0; i < metadata_count; ++i) {
        const auto key = cursor.string();
        if (!valid_key(key)) {
            throw std::runtime_error("invalid GGUF metadata key");
        }
        const auto [it, inserted] = metadata_.try_emplace(key);
        if (!inserted) {
            throw std::runtime_error("duplicate GGUF metadata key: " + std::string(key));
        }
        const auto type = static_cast<ValueType>(cursor.number(4));
        const auto width = value_width(type);
        if (key == "general.alignment" && type != ValueType::uint32) {
            throw std::runtime_error("GGUF general.alignment must be uint32");
        }
        switch (type) {
        case ValueType::uint8:
        case ValueType::uint16:
        case ValueType::uint32:
        case ValueType::uint64:
            it->second = cursor.number(width);
            break;
        case ValueType::int32:
            it->second = std::bit_cast<std::int32_t>(static_cast<std::uint32_t>(cursor.number(width)));
            break;
        case ValueType::float32:
            it->second = std::bit_cast<float>(static_cast<std::uint32_t>(cursor.number(width)));
            break;
        case ValueType::string:
            it->second = cursor.string();
            break;
        case ValueType::array:
            read_array(cursor, it->second);
            break;
        case ValueType::boolean:
            check_booleans(cursor.take(width));
            break;
        default:
            cursor.take(width);
            break;
        }
        if (key == "general.alignment") {
            alignment = static_cast<std::size_t>(std::get<std::uint64_t>(it->second));
            if (alignment == 0 || alignment % 8 != 0) {
                throw std::runtime_error("GGUF alignment must be a positive multiple of 8");
            }
        }
    }

    std::vector<std::pair<std::uint64_t, std::uint64_t>> ranges;
    for (std::uint64_t i = 0; i < tensor_count; ++i) {
        const auto name = cursor.string();
        if (name.empty() || name.size() > 64) {
            throw std::runtime_error("invalid GGUF tensor name length");
        }
        const auto dimensions = cursor.number(4);
        if (dimensions == 0 || dimensions > 4) {
            throw std::runtime_error("invalid GGUF tensor dimension count");
        }
        GgufTensor tensor{std::string(name), std::vector<std::uint64_t>(dimensions), 0, {}};
        std::uint64_t elements = 1;
        for (auto& dimension : tensor.shape) {
            dimension = cursor.number(8);
            if (dimension == 0) {
                throw std::runtime_error("empty GGUF tensor dimension");
            }
            elements = checked_product(elements, dimension);
        }
        tensor.type = static_cast<std::uint32_t>(cursor.number(4));
        const auto block = block_size(tensor.type);
        if (tensor.shape.front() % block.elements != 0) {
            throw std::runtime_error("GGUF tensor row is not a multiple of its block size");
        }
        const auto offset = cursor.number(8);
        if (!tensor_index_.try_emplace(tensor.name, tensors_.size()).second) {
            throw std::runtime_error("duplicate GGUF tensor name: " + tensor.name);
        }
        ranges.emplace_back(offset, checked_product(elements / block.elements, block.bytes));
        tensors_.push_back(std::move(tensor));
    }

    if (ranges.empty()) {
        return;
    }
    cursor.take(alignment_padding(header.size() - cursor.remaining(), alignment));
    const auto data = file.subspan(header.size() - cursor.remaining());
    std::uint64_t expected_offset = 0;
    for (std::size_t i = 0; i < ranges.size(); ++i) {
        const auto [offset, size] = ranges[i];
        if (offset != expected_offset) {
            throw std::runtime_error("unexpected GGUF tensor offset: " + tensors_[i].name);
        }
        if (offset > data.size() || size > data.size() - offset) {
            throw std::runtime_error("GGUF tensor data exceeds file size: " + tensors_[i].name);
        }
        tensors_[i].bytes = data.subspan(static_cast<std::size_t>(offset), static_cast<std::size_t>(size));
        const auto end = offset + size;
        expected_offset = end + alignment_padding(end, alignment);
    }
}

GgufFile::~GgufFile() = default;

const GgufTensor& GgufFile::tensor(std::string_view name) const {
    const auto it = tensor_index_.find(name);
    if (it == tensor_index_.end()) {
        throw std::out_of_range("GGUF tensor not found: " + std::string(name));
    }
    return tensors_[it->second];
}

std::span<const GgufTensor> GgufFile::tensors() const noexcept {
    return tensors_;
}

std::optional<std::string_view> GgufFile::metadata_string(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it != metadata_.end()) {
        if (const auto value = std::get_if<std::string_view>(&it->second)) {
            return *value;
        }
    }
    return std::nullopt;
}

std::optional<std::span<const std::string_view>> GgufFile::metadata_string_array(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it != metadata_.end()) {
        if (const auto values = std::get_if<std::vector<std::string_view>>(&it->second)) {
            return std::span<const std::string_view>{*values};
        }
    }
    return std::nullopt;
}

std::optional<std::uint64_t> GgufFile::metadata_unsigned(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it != metadata_.end()) {
        if (const auto value = std::get_if<std::uint64_t>(&it->second)) {
            return *value;
        }
    }
    return std::nullopt;
}

std::optional<std::int32_t> GgufFile::metadata_int32(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it != metadata_.end()) {
        if (const auto value = std::get_if<std::int32_t>(&it->second)) {
            return *value;
        }
    }
    return std::nullopt;
}

std::optional<float> GgufFile::metadata_float32(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it != metadata_.end()) {
        if (const auto value = std::get_if<float>(&it->second)) {
            return *value;
        }
    }
    return std::nullopt;
}

template<typename Number>
std::optional<std::span<const Number>> GgufFile::metadata_numeric_array(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it != metadata_.end()) {
        if (const auto values = std::get_if<std::vector<Number>>(&it->second)) {
            return std::span<const Number>{*values};
        }
    }
    return std::nullopt;
}

std::optional<std::span<const std::uint64_t>> GgufFile::metadata_uint64_array(std::string_view key) const {
    return metadata_numeric_array<std::uint64_t>(key);
}

std::optional<std::span<const std::int32_t>> GgufFile::metadata_int32_array(std::string_view key) const {
    return metadata_numeric_array<std::int32_t>(key);
}

std::optional<std::span<const float>> GgufFile::metadata_float32_array(std::string_view key) const {
    return metadata_numeric_array<float>(key);
}

std::optional<std::span<const std::uint8_t>> GgufFile::metadata_bool_array(std::string_view key) const {
    const auto it = metadata_.find(key);
    if (it != metadata_.end()) {
        if (const auto values = std::get_if<std::span<const std::uint8_t>>(&it->second)) {
            return *values;
        }
    }
    return std::nullopt;
}

} // namespace gfx900
