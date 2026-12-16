#include "llama.h"
#include "mtmd-helper.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <iomanip>
#include <iostream>
#include <memory>
#include <stdexcept>

int main(int argc, char** argv) try {
    if (argc != 5) {
        throw std::invalid_argument("usage: vega-vision FIRST_SHARD.gguf PROJECTOR.gguf IMAGE DEVICE");
    }

    ggml_backend_load_all();
    const auto device = ggml_backend_dev_by_name(argv[4]);
    if (!device) throw std::invalid_argument("requested vision device is unavailable");

    ggml_backend_dev_t cpu_devices[] = {nullptr};
    auto mp = llama_model_default_params();
    mp.devices = cpu_devices;
    mp.n_gpu_layers = 0;
    mp.vocab_only = true;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(argv[1], mp), llama_model_free);
    if (!model) throw std::runtime_error("cannot load model metadata and vocabulary");

    auto vp = mtmd_context_params_default();
    vp.use_gpu = ggml_backend_dev_type(device) != GGML_BACKEND_DEVICE_TYPE_CPU;
    vp.device = device;
    vp.n_threads = 6;
    vp.warmup = false;
    vp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    const mtmd::context_ptr vision(mtmd_init_from_file(argv[2], model.get(), vp));
    if (!vision) throw std::runtime_error("cannot load vision projector");

    const auto input = mtmd_helper_bitmap_init_from_file(vision.get(), argv[3], false,
                                                        mtmd_helper_init_opt_default());
    const mtmd::bitmap_ptr bitmap(input.bitmap);
    const mtmd_helper::video_ptr video(input.video_ctx);
    if (!bitmap || video || mtmd_bitmap_is_audio(bitmap.get())) {
        throw std::runtime_error("expected a still image");
    }
    const auto* marker = mtmd_default_marker();
    const mtmd_input_text text{marker, std::strlen(marker), false, true};
    const mtmd_bitmap* bitmaps[] = {bitmap.get()};
    const mtmd::input_chunks_ptr chunks(mtmd_input_chunks_init());
    if (mtmd_tokenize(vision.get(), chunks.get(), &text, bitmaps, 1) != 0) {
        throw std::runtime_error("image preprocessing failed");
    }
    const mtmd_input_chunk* image = nullptr;
    for (std::size_t i = 0; i < mtmd_input_chunks_size(chunks.get()); ++i) {
        const auto* chunk = mtmd_input_chunks_get(chunks.get(), i);
        if (mtmd_input_chunk_get_type(chunk) != MTMD_INPUT_CHUNK_TYPE_IMAGE) continue;
        if (image) throw std::runtime_error("expected exactly one image chunk");
        image = chunk;
    }
    if (!image) throw std::runtime_error("missing image chunk");

    const auto rows = mtmd_input_chunk_get_n_tokens(image);
    const auto values = rows * llama_model_n_embd_inp(model.get());
    for (int pass = 1; pass <= 3; ++pass) {
        const auto start = std::chrono::steady_clock::now();
        if (mtmd_encode_chunk(vision.get(), image) != 0) throw std::runtime_error("image encoding failed");
        const std::chrono::duration<double, std::milli> elapsed = std::chrono::steady_clock::now() - start;
        const auto* projected = mtmd_get_output_embd(vision.get());
        if (!projected || !std::all_of(projected, projected + values, [](float x) { return std::isfinite(x); })) {
            throw std::runtime_error("invalid projected image");
        }
        std::cout << argv[4] << "\tpass=" << pass << "\trows=" << rows << "\tencode_ms="
                  << std::fixed << std::setprecision(3) << elapsed.count() << '\n';
    }
    return 0;
} catch (const std::exception& error) {
    std::cerr << "vega-vision: " << error.what() << '\n';
    return 1;
}
