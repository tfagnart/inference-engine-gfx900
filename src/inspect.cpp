#include "gguf.hpp"

#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

using gfx900::GgufFile;

constexpr auto weights_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
constexpr auto ngram_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf";
constexpr auto vision_name = "mmproj-Qwen4-35B-A3B-Q8_0.gguf";
constexpr std::uint32_t q8_0 = 8; // GGUF tensor type
constexpr std::uint32_t mostly_iq3_xxs = 23; // GGUF general.file_type
constexpr std::int32_t expected_model_tensors = 912;

void check(bool valid, std::string_view message) {
    if (!valid) {
        throw std::runtime_error(std::string(message));
    }
}

void inspect(const std::filesystem::path& directory) {
    const GgufFile weights(directory / weights_name);
    check(weights.metadata_string("general.architecture") == "qwen4exp"
              && weights.metadata_unsigned("general.file_type") == mostly_iq3_xxs
              && weights.metadata_unsigned("qwen4exp.embedding_length") == 2048
              && weights.metadata_unsigned("qwen4exp.block_count") == 41
              && weights.metadata_unsigned("qwen4exp.nextn_predict_layers") == 1,
          "unexpected Qwen4-35B-A3B IQ3_XXS model");

    const GgufFile ngram(directory / ngram_name);
    const auto tensor_count = weights.tensors().size() + ngram.tensors().size();
    check(weights.metadata_unsigned("split.no") == 0
              && ngram.metadata_unsigned("split.no") == 1
              && weights.metadata_unsigned("split.count") == 2
              && ngram.metadata_unsigned("split.count") == 2
              && weights.metadata_int32("split.tensors.count") == expected_model_tensors
              && ngram.metadata_int32("split.tensors.count") == expected_model_tensors
              && tensor_count == expected_model_tensors,
          "mismatched GGUF shards");
    const auto& table = ngram.tensor("per_layer_token_embd.weight");
    check(ngram.tensors().size() == 1 && table.type == q8_0
              && table.shape == std::vector<std::uint64_t>{128, 160003584},
          "unexpected Q8_0 n-gram table");

    const GgufFile vision(directory / vision_name);
    check(vision.metadata_string("general.architecture") == "clip"
              && vision.metadata_string("clip.projector_type") == "qwen3vl_merger"
              && vision.metadata_unsigned("clip.vision.projection_dim") == 2048
              && vision.tensor("mm.2.weight").type == q8_0,
          "unexpected Q8_0 vision projector");

    std::cout << "Qwen4-35B-A3B GSQ-RCO IQ3_XXS: " << weights.tensors().size()
              << " tensors, 40 model layers + 1 MTP layer\n"
              << "Q8_0 n-gram: " << table.shape[1] << " rows, "
              << table.bytes.size() << " mapped bytes\n"
              << "Q8_0 vision projector: " << vision.tensors().size() << " tensors\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc > 2) {
        std::cerr << "Usage: " << argv[0] << " [models-directory]\n";
        return EXIT_FAILURE;
    }
    try {
        inspect(argc == 2 ? std::filesystem::path(argv[1]) : std::filesystem::path("models"));
    } catch (const std::exception& error) {
        std::cerr << "GGUF inspection: " << error.what() << '\n';
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
