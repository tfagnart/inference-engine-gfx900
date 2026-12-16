#include "llama.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <array>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr int width = 2048;
constexpr int ple_heads = 16;
constexpr int n_vocab = 248320;

struct ImageShape {
    int width, height, nx, ny;
};

struct Capture {
    int rows = 0;
    std::exception_ptr error;
    std::vector<std::int32_t> ple, positions;
    std::vector<float> embedding, sparse_input, selection, pre_gate, attention_out, early_residual, last_residual;
};

template<typename T>
void capture(const ggml_tensor* tensor, ggml_type type, std::size_t count, std::vector<T>& output) {
    if (tensor->type != type || !ggml_is_contiguous(tensor) || ggml_nbytes(tensor) != count * sizeof(T)) {
        throw std::runtime_error(std::string("unexpected capture layout: ") + tensor->name);
    }
    output.resize(count);
    ggml_backend_tensor_get(tensor, output.data(), 0, ggml_nbytes(tensor));
}

bool callback(ggml_tensor* t, bool ask, void* data) noexcept {
    auto& result = *static_cast<Capture*>(data);
    const std::string_view name = t->name;
    const bool ple = result.ple.empty() && t->op == GGML_OP_GET_ROWS && t->src[0] &&
        t->src[0]->type == GGML_TYPE_Q8_0 && t->ne[0] == width / ple_heads &&
        t->src[1] && ggml_nelements(t->src[1]) == ple_heads * result.rows;
    const bool embedding = name == "hc_init";
    const bool sparse_input = name == "hc_mixed-3" && result.sparse_input.empty();
    const bool selection = name == "indexer_sel-3";
    const bool positions = name == "indexer_q-3";
    const bool pre_gate = name == "attn_pregate-3";
    const bool attention_out = name == "attn_output-3";
    const bool early = name == "l_last-3";
    const bool last = name == "l_last-39";
    if (ask) {
        return !result.error &&
            (ple || embedding || sparse_input || selection || positions || pre_gate || attention_out || early || last);
    }
    try {
        if (ple) capture(t->src[1], GGML_TYPE_I32, ple_heads * result.rows, result.ple);
        if (embedding) capture(t, GGML_TYPE_F32, 4 * width * result.rows, result.embedding);
        if (sparse_input) capture(t, GGML_TYPE_F32, width * result.rows, result.sparse_input);
        if (selection) capture(t, GGML_TYPE_F32, t->ne[0] * result.rows, result.selection);
        if (positions) capture(t->src[1], GGML_TYPE_I32, 4 * result.rows, result.positions);
        if (pre_gate) capture(t, GGML_TYPE_F32, 2 * width * result.rows, result.pre_gate);
        if (attention_out) capture(t, GGML_TYPE_F32, width * result.rows, result.attention_out);
        if (early) capture(t, GGML_TYPE_F32, 4 * width * result.rows, result.early_residual);
        if (last) capture(t, GGML_TYPE_F32, ggml_nelements(t), result.last_residual);
    } catch (...) {
        result.error = std::current_exception();
    }
    return true;
}

void write_trace(const Capture& cap, std::size_t& cell, const float* image = nullptr) {
    if (cap.error) std::rethrow_exception(cap.error);
    if (cap.ple.empty() || cap.positions.empty() || cap.embedding.empty() ||
        cap.early_residual.empty() || cap.sparse_input.empty() || cap.selection.empty() ||
        cap.pre_gate.empty() || cap.attention_out.empty() || cap.selection.size() % cap.rows != 0) {
        throw std::runtime_error("missing mixed-prompt capture");
    }
    if (!image && cap.last_residual.size() != static_cast<std::size_t>(cap.rows * 4 * width)) {
        throw std::runtime_error("missing final text residual");
    }
    const auto mask_width = cap.selection.size() / cap.rows;
    for (int i = 0; i < cap.rows; ++i, ++cell) {
        std::cout << "position\t" << cell;
        for (std::size_t plane = 0; plane < 4; ++plane) {
            std::cout << '\t' << cap.positions[plane * cap.rows + i];
        }
        std::cout << "\nple\t" << cell;
        for (int j = 0; j < ple_heads; ++j) std::cout << '\t' << cap.ple[i * ple_heads + j];
        std::cout << "\nselected\t" << cell;
        bool any = false;
        for (std::size_t j = 0; j < mask_width; ++j) {
            const auto value = cap.selection[i * mask_width + j];
            if (value == 0.0f && j <= cell) {
                std::cout << '\t' << j;
                any = true;
            } else if (value != -std::numeric_limits<float>::infinity()) {
                throw std::runtime_error("invalid causal mask in mixed prompt");
            }
        }
        if (!any) throw std::runtime_error("empty mixed-prompt selection");
        std::cout << '\n';
        const auto write_row = [&](const char* label, const float* values, int cols) {
            std::cout << label << '\t' << cell;
            for (int j = 0; j < cols; ++j) std::cout << '\t' << values[j];
            std::cout << '\n';
        };
        if (image) {
            const auto* row = image + i * width;
            for (int stream = 0; stream < 4; ++stream) {
                if (!std::equal(row, row + width, cap.embedding.data() + (i * 4 + stream) * width)) {
                    throw std::runtime_error("image projected row differs at decoder entry");
                }
            }
            write_row("image", row, width);
        }
        write_row("sparse_input", cap.sparse_input.data() + i * width, width);
        write_row("sparse_pre_gate", cap.pre_gate.data() + i * 2 * width, 2 * width);
        write_row("sparse_attention", cap.attention_out.data() + i * width, width);
        write_row("residual3", cap.early_residual.data() + i * 4 * width, 4 * width);
        if (cap.last_residual.size() == static_cast<std::size_t>(cap.rows * 4 * width)) {
            write_row("residual39", cap.last_residual.data() + i * 4 * width, 4 * width);
        }
    }
}

void run(const char* weights, const char* projector, bool short_budget, ImageShape image, bool repacked) {
    const int budget = short_budget ? 8 : 2048;
    const int image_rows = image.nx * image.ny;
    std::array<llama_model_kv_override, 2> overrides{};
    constexpr char key[] = "qwen4exp.attention.indexer.top_k";
    std::memcpy(overrides[0].key, key, sizeof(key));
    overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
    overrides[0].val_i64 = budget;
    ggml_backend_dev_t cpu_devices[] = {nullptr};
    auto mp = llama_model_default_params();
    mp.devices = cpu_devices;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.load_mtp = false;
    mp.use_extra_bufts = repacked;
    if (short_budget) mp.kv_overrides = overrides.data();
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(weights, mp), llama_model_free);
    if (!model || llama_vocab_n_tokens(llama_model_get_vocab(model.get())) != n_vocab) {
        throw std::runtime_error("unexpected reference model");
    }

    constexpr int threads = 6;
    Capture cap;
    auto cp = llama_context_default_params();
    cp.n_ctx = 256;
    cp.n_batch = cp.n_ubatch = image_rows;
    cp.n_seq_max = 1;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    cp.offload_kqv = cp.op_offload = false;
    cp.cb_eval = callback;
    cp.cb_eval_user_data = &cap;
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(model.get(), cp), llama_free);
    auto pp = mtmd_context_params_default();
    pp.use_gpu = false;
    pp.n_threads = 1;
    pp.warmup = false;
    pp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const std::unique_ptr<mtmd_context, decltype(&mtmd_free)> vision(
        mtmd_init_from_file(projector, model.get(), pp), mtmd_free);
    if (!ctx || !vision || !mtmd_decode_use_mrope(vision.get())) {
        throw std::runtime_error("cannot initialize reference contexts");
    }

    std::vector<unsigned char> rgb(image.width * image.height * 3);
    for (std::size_t i = 0; i < rgb.size(); ++i) rgb[i] = (i * 37 + i / 7) % 256;
    const std::unique_ptr<mtmd_bitmap, decltype(&mtmd_bitmap_free)> bitmap(
        mtmd_bitmap_init(image.width, image.height, rgb.data()), mtmd_bitmap_free);
    const std::unique_ptr<mtmd_input_chunks, decltype(&mtmd_input_chunks_free)> chunks(
        mtmd_input_chunks_init(), mtmd_input_chunks_free);
    const std::string text = std::string("Read this: ") + mtmd_default_marker() + "\nAnswer:";
    const mtmd_input_text input{text.c_str(), text.size(), true, false};
    const mtmd_bitmap* images[] = {bitmap.get()};
    if (mtmd_tokenize(vision.get(), chunks.get(), &input, images, 1) != 0 ||
        mtmd_input_chunks_size(chunks.get()) != 3) {
        throw std::runtime_error("could not tokenize mixed fixture");
    }

    const std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) throw std::runtime_error("cannot allocate text batch");
    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << "schema\tqwen4-mixed-v1\nbudget\t" << budget
              << "\ncpu_repack\t" << (repacked ? "enabled" : "disabled") << '\n';
    std::size_t cell = 0;
    llama_pos position = 0;
    for (std::size_t c = 0; c < 3; ++c) {
        const auto* chunk = mtmd_input_chunks_get(chunks.get(), c);
        if (c == 1) {
            const auto positions = std::max(image.nx, image.ny);
            if (!mtmd_input_chunk_get_tokens_image(chunk) ||
                mtmd_input_chunk_get_n_tokens(chunk) != static_cast<std::size_t>(image_rows) ||
                mtmd_input_chunk_get_n_pos(chunk) != positions ||
                mtmd_decode_use_non_causal(vision.get(), chunk) || mtmd_encode_chunk(vision.get(), chunk) != 0) {
                throw std::runtime_error("unexpected image grid or projection failure");
            }
            cap = {};
            cap.rows = image_rows;
            llama_pos next = 0;
            auto* encoded = mtmd_get_output_embd(vision.get());
            if (!encoded || mtmd_helper_decode_image_chunk(vision.get(), ctx.get(), chunk, encoded, position, 0,
                    image_rows, &next, nullptr, nullptr) != 0 || next != position + positions) {
                throw std::runtime_error("failed to decode a single image batch");
            }
            if (cap.error) std::rethrow_exception(cap.error);
            for (int i = 0; i < image_rows; ++i) {
                if (cap.positions.size() != static_cast<std::size_t>(4 * image_rows) || cap.positions[i] != position ||
                    cap.positions[image_rows + i] != position + i / image.nx ||
                    cap.positions[2 * image_rows + i] != position + i % image.nx ||
                    cap.positions[3 * image_rows + i] != 0) {
                    throw std::runtime_error("unexpected rectangular decoder position");
                }
            }
            write_trace(cap, cell, encoded);
            position = next;
            continue;
        }
        std::size_t count = 0;
        const auto* tokens = mtmd_input_chunk_get_tokens_text(chunk, &count);
        if (!tokens || count == 0) throw std::runtime_error("missing text chunk");
        for (std::size_t i = 0; i < count; ++i) {
            cap = {};
            cap.rows = 1;
            llama_batch_ext_clear(batch.get());
            if (llama_batch_ext_add_token(batch.get(), 0, tokens[i]) != 0 ||
                !llama_batch_ext_set_pos(batch.get(), 0, &position) ||
                !llama_batch_ext_set_output_logits(batch.get(), 0, true) ||
                llama_process(ctx.get(), LLAMA_PROCESS_TYPE_DECODE, batch.get()) != 0) {
                throw std::runtime_error("cannot decode text token");
            }
            if (cap.error) std::rethrow_exception(cap.error);
            if (cap.positions != std::vector<std::int32_t>{position, position, position, 0}) {
                throw std::runtime_error("unexpected text position");
            }
            std::cout << "token\t" << cell << '\t' << tokens[i] << '\n';
            write_trace(cap, cell);
            ++position;
        }
    }
    const float* logits = llama_get_logits_ith(ctx.get(), -1);
    if (!logits) throw std::runtime_error("missing last prompt logits");
    for (int i = 0; i < n_vocab; ++i) std::cout << "logit\t" << i << '\t' << logits[i] << '\n';
    std::cout << "greedy\t" << std::max_element(logits, logits + n_vocab) - logits << '\n';
    if (!std::cout.flush()) throw std::runtime_error("cannot write mixed fixture");
}

} // namespace

int main(int argc, char** argv) {
    const std::string_view mode = argc == 4 ? argv[3] : "";
    if (argc < 3 || argc > 4 || (argc == 4 && mode != "--short" && mode != "--wide-short" && mode != "--repacked")) {
        std::cerr << "usage: gfx900-reference-mixed FIRST_SHARD.gguf PROJECTOR.gguf [--short | --wide-short | --repacked]\n";
        return 2;
    }
    llama_backend_init();
    int status = 0;
    try {
        const auto image = mode == "--wide-short" ? ImageShape{452, 137, 14, 4} : ImageShape{80, 112, 2, 4};
        run(argv[1], argv[2], mode == "--short" || mode == "--wide-short", image, mode == "--repacked");
    } catch (const std::exception& error) {
        std::cerr << "mixed reference: " << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
