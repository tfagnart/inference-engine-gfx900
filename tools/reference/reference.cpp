#include "llama.h"

#include <algorithm>
#include <array>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <exception>
#include <iomanip>
#include <iostream>
#include <limits>
#include <memory>
#include <numeric>
#include <stdexcept>
#include <string>
#include <string_view>
#include <vector>

#ifndef LLAMA_REFERENCE_REVISION
#define LLAMA_REFERENCE_REVISION "unknown"
#endif

static constexpr char prompt[] = "The capital of France is";
static constexpr char layer1_prompt[] = "The capital of France is Paris, and the capital of Italy is Rome.";
static constexpr int context_size = 256;
static constexpr int threads = 6;
static constexpr int embedding_width = 2048;
static constexpr int ple_heads = 16;

struct embedding_capture {
    std::exception_ptr error;
    int n_tokens = 0;
    std::vector<float> token;
    std::vector<std::int32_t> rows;
    std::vector<float> ple;
};

struct layer_tensor {
    std::string_view name;
    std::string_view label;
    int width;
    std::vector<float> values;
};

struct layer_capture {
    std::exception_ptr error;
    int n_tokens = 0;
    bool capture_mask = false;
    std::vector<float> selected;
    std::vector<float> projection_input;
    std::vector<layer_tensor> tensors{
        {"hc_init", "hc_init", 8192, {}},
        {"hc_mixed-0", "hc_attn_input", 2048, {}},
        {"hc_inject-0", "hc_attn_inject", 4, {}},
        {"linear_attn_out-0", "linear_attn_out", 2048, {}},
        {"hc_combine-0", "hc_after_attn", 8192, {}},
        {"hc_mixed-0", "hc_ffn_input", 2048, {}},
        {"hc_inject-0", "hc_ffn_inject", 4, {}},
        {"ffn_moe_topk-0", "ffn_experts", 8, {}},
        {"ffn_out-0", "ffn_out", 2048, {}},
        {"l_last-0", "l_last", 8192, {}},
    };
};

template<typename T>
static void capture_tensor(const ggml_tensor * t, ggml_type type, std::size_t count, std::vector<T> & values) {
    if (t->type != type || !ggml_is_contiguous(t) || ggml_nbytes(t) != count * sizeof(T)) {
        throw std::runtime_error("unexpected embedding capture tensor type, layout or size");
    }
    values.resize(count);
    ggml_backend_tensor_get(t, values.data(), 0, count * sizeof(T));
}

static bool embedding_cb_eval(ggml_tensor * t, bool ask, void * user_data) noexcept {
    auto & cap = *static_cast<embedding_capture *>(user_data);
    // The pinned graph leaves the raw PLE gather unnamed.
    const bool token = cap.token.empty() && std::string_view(t->name) == "model.input_embed";
    const bool ple = cap.ple.empty() && t->op == GGML_OP_GET_ROWS
                     && t->src[0] && t->src[0]->type == GGML_TYPE_Q8_0
                     && t->ne[0] == embedding_width / ple_heads
                     && t->src[1] && ggml_nelements(t->src[1]) == ple_heads * cap.n_tokens;
    if (ask) {
        return !cap.error && (token || ple);
    }

    try {
        const auto count = embedding_width * cap.n_tokens;
        if (token) {
            capture_tensor(t, GGML_TYPE_F32, count, cap.token);
        } else if (ple) {
            capture_tensor(t->src[1], GGML_TYPE_I32, ple_heads * cap.n_tokens, cap.rows);
            capture_tensor(t, GGML_TYPE_F32, count, cap.ple);
        }
    } catch (...) {
        cap.error = std::current_exception();
    }
    return true;
}

template<typename T>
static void capture_rows(const ggml_tensor * t, ggml_type type, int width, int n_rows, std::vector<float> & values) {
    if (width <= 0 || width > 8 || t->type != type || t->ne[0] != width || t->ne[1] != n_rows ||
        ggml_nelements(t) != width * n_rows || t->nb[0] != sizeof(T)) {
        throw std::runtime_error("unexpected layer trace tensor view layout");
    }
    values.resize(width * n_rows);
    std::array<T, 8> row;
    for (int i = 0; i < n_rows; ++i) {
        ggml_backend_tensor_get(t, row.data(), i * t->nb[1], width * sizeof(T));
        std::copy_n(row.begin(), width, values.begin() + i * width);
    }
}

static bool layer_cb_eval(ggml_tensor * t, bool ask, void * user_data) noexcept {
    auto & cap = *static_cast<layer_capture *>(user_data);
    // Attention and FFN re-use the graph names; they run in that order.
    // The PLE residual ADD is unnamed, so match it by structure instead.
    // The QSA mask grows with n_kv, so it is captured outside the fixed-width list.
    const bool mask = cap.capture_mask && cap.selected.empty() && std::string_view(t->name) == "indexer_sel-3";
    const auto item = std::find_if(cap.tensors.begin(), cap.tensors.end(), [t](const auto & item) {
        if (!item.values.empty()) {
            return false;
        }
        if (!item.name.empty() && item.name == t->name) {
            return true;
        }
        return item.name.empty() && t->op == GGML_OP_ADD
            && t->src[0] && std::string_view(t->src[0]->name) == "l_last-0"
            && t->src[1] && t->src[1]->op == GGML_OP_ADD
            && t->src[1]->src[0] && std::string_view(t->src[1]->src[0]->name) == "ple_gated_value-1"
            && t->src[1]->src[1] && std::string_view(t->src[1]->src[1]->name) == "ple_conv_out-1";
    });
    if (ask) {
        return !cap.error && (item != cap.tensors.end() || mask);
    }
    if (item == cap.tensors.end()) {
        if (mask) {
            try {
                if (cap.n_tokens != 1 || t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t) ||
                    ggml_nelements(t) != t->ne[0] || t->ne[0] <= 0) {
                    throw std::runtime_error("unexpected QSA mask layout");
                }
                cap.selected.resize(t->ne[0]);
                ggml_backend_tensor_get(t, cap.selected.data(), 0, t->ne[0] * sizeof(float));
            } catch (...) {
                cap.error = std::current_exception();
            }
        }
        return true;
    }

    try {
        const auto count = item->width * cap.n_tokens;
        constexpr std::string_view expert_prefix = "ffn_moe_topk-";
        if (item->width == 4) {
            capture_rows<float>(t, GGML_TYPE_F32, item->width, cap.n_tokens, item->values);
        } else if (item->name.substr(0, expert_prefix.size()) == expert_prefix) {
            capture_rows<std::int32_t>(t, GGML_TYPE_I32, item->width, cap.n_tokens, item->values);
        } else {
            capture_tensor(t, GGML_TYPE_F32, count, item->values);
        }
        if (item->label == "layer2_attn_out") {
            if (t->op != GGML_OP_MUL_MAT || !t->src[1]) {
                throw std::runtime_error("layer2 attention output is not a matrix projection");
            }
            capture_tensor(t->src[1], GGML_TYPE_F32, 4096 * cap.n_tokens, cap.projection_input);
        }
    } catch (...) {
        cap.error = std::current_exception();
    }
    return true;
}

static void write_layer(const layer_capture & layer, std::size_t token_offset) {
    if (layer.error) {
        std::rethrow_exception(layer.error);
    }
    for (const auto & tensor : layer.tensors) {
        if (tensor.values.empty()) {
            throw std::runtime_error("missing layer tensor: " + std::string(tensor.label));
        }
        for (std::size_t i = 0; i < tensor.values.size(); ++i) {
            std::cout << tensor.label << '\t' << token_offset * tensor.width + i << '\t' << tensor.values[i] << '\n';
        }
    }
    for (std::size_t i = 0; i < layer.projection_input.size(); ++i) {
        std::cout << "layer2_projection_input\t" << token_offset * 4096 + i
                  << '\t' << layer.projection_input[i] << '\n';
    }
    // Only layer3 modes fill this; -inf positions are omitted, ascending.
    if (layer.capture_mask) {
        if (layer.selected.empty()) {
            throw std::runtime_error("missing layer3 QSA selection mask");
        }
        std::cout << "layer3_selected\t" << token_offset;
        bool any = false;
        for (std::size_t i = 0; i < layer.selected.size(); ++i) {
            if (layer.selected[i] == 0.0f) {
                if (i > token_offset) {
                    throw std::runtime_error("non-causal layer3 QSA selection");
                }
                std::cout << '\t' << i;
                any = true;
            } else if (layer.selected[i] != -std::numeric_limits<float>::infinity()) {
                throw std::runtime_error("invalid layer3 QSA mask value");
            }
        }
        std::cout << '\n';
        if (!any) {
            throw std::runtime_error("empty layer3 QSA selection mask");
        }
    }
}

static const float * decode(llama_context * ctx, llama_batch_ext * batch,
                            const llama_token * tokens, int count, llama_pos start) {
    llama_batch_ext_clear(batch);
    for (int i = 0; i < count; ++i) {
        const int idx = llama_batch_ext_add_token(batch, 0, tokens[i]);
        const llama_pos pos = start + i;
        if (idx != i || !llama_batch_ext_set_pos(batch, idx, &pos)) {
            throw std::runtime_error("could not add token to batch");
        }
    }

    // Request just the final input position's next-token scores.
    if (!llama_batch_ext_set_output_logits(batch, count - 1, true)) {
        throw std::runtime_error("could not request final logits");
    }
    const int status = llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch);
    if (status != 0) {
        throw std::runtime_error("decode failed (code " + std::to_string(status) + ")");
    }
    const float * logits = llama_get_logits_ith(ctx, -1);
    if (!logits) {
        throw std::runtime_error("no logits returned");
    }
    return logits;
}

static void run(const char * model_path, int steps, std::string_view mode) {
    constexpr std::string_view unpacked_marker = "-unpacked";
    const auto marker = mode.find(unpacked_marker);
    const bool unpacked = marker != std::string_view::npos;
    std::string unpacked_mode;
    if (unpacked) {
        unpacked_mode = mode;
        unpacked_mode.erase(marker, unpacked_marker.size());
        mode = unpacked_mode;
    }
    ggml_backend_dev_t offload_devices[] = {nullptr};
    auto mp = llama_model_default_params();
    mp.devices = offload_devices;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.load_mtp = false;
    if (unpacked) {
        mp.use_extra_bufts = false;
    }
    // The short-serial mode shrinks the indexer budget; declared here so it outlives the load.
    std::array<llama_model_kv_override, 2> kv_overrides{}; // terminated by an empty key
    if (mode == "--layer3-short-serial") {
        static constexpr char top_k_key[] = "qwen4exp.attention.indexer.top_k";
        std::memcpy(kv_overrides[0].key, top_k_key, sizeof(top_k_key));
        kv_overrides[0].tag = LLAMA_KV_OVERRIDE_TYPE_INT;
        kv_overrides[0].val_i64 = 8;
        mp.kv_overrides = kv_overrides.data();
    }
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("cannot load model");
    }

    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const bool trace_head = mode == "--head-serial";
    const bool trace_trunk = mode == "--trunk-serial";
    const bool serial = trace_head || trace_trunk || mode == "--layer1-serial" || mode == "--layer2-serial"
                     || mode == "--layer3-serial" || mode == "--layer3-short-serial";
    const bool trace_layer1 = mode == "--layer1" || mode == "--layer1-serial";
    const bool trace_layer2 = mode == "--layer2" || mode == "--layer2-serial";
    const bool trace_layer3 = mode == "--layer3-serial" || mode == "--layer3-short-serial";
    const bool trace_layers = trace_layer1 || trace_layer2 || trace_layer3 || trace_trunk;
    const std::string_view active_prompt = trace_layers ? layer1_prompt : prompt;
    const int n_prompt = -llama_tokenize(vocab, active_prompt.data(), active_prompt.size(), nullptr, 0, true, false);
    if (n_vocab <= 0 || n_prompt <= 0 || n_prompt + steps > context_size) {
        throw std::runtime_error("invalid vocabulary or prompt size");
    }
    std::vector<llama_token> prompt_ids(n_prompt);
    if (llama_tokenize(vocab, active_prompt.data(), active_prompt.size(), prompt_ids.data(), n_prompt, true, false) != n_prompt) {
        throw std::runtime_error("cannot tokenize prompt");
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = context_size;
    cp.n_seq_max = 1;
    cp.n_batch = cp.n_ubatch = n_prompt;
    if (serial) {
        cp.n_ubatch = 1;
    }
    if (trace_layer3 || trace_trunk || trace_head) {
        // Match the dense mask and FP16 KV dot path used by the CPU engine.
        cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_DISABLED;
    }
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = false;
    embedding_capture capture;
    layer_capture layer;
    if (mode == "--embeddings") {
        capture.n_tokens = n_prompt;
        cp.cb_eval = embedding_cb_eval;
        cp.cb_eval_user_data = &capture;
    } else if (mode == "--layer0" || trace_layers || trace_head) {
        layer.n_tokens = serial ? 1 : n_prompt;
        cp.cb_eval = layer_cb_eval;
        cp.cb_eval_user_data = &layer;
    }
    if (trace_head) {
        layer.tensors = {
            {"l_last-39", "head_residual", 8192, {}},
            {"result_norm", "head_mixed", 2048, {}},
        };
    } else if (trace_trunk) {
        layer.tensors = {
            {"l_last-7", "layer7_out", 8192, {}},
            {"hc_mixed-8", "layer8_attn_input", 2048, {}},
            {"linear_attn_out-8", "layer8_attn_out", 2048, {}},
            {"hc_mixed-8", "layer8_ffn_input", 2048, {}},
            {"ffn_moe_topk-8", "layer8_experts", 8, {}},
            {"ffn_out-8", "layer8_ffn_out", 2048, {}},
            {"l_last-8", "layer8_out", 8192, {}},
            {"l_last-38", "layer38_out", 8192, {}},
            {"hc_mixed-39", "layer39_attn_input", 2048, {}},
            {"attn_pregate-39", "layer39_attn_pregate", 4096, {}},
            {"attn_gated-39", "layer39_attn_gated", 4096, {}},
            {"attn_output-39", "layer39_attn_out", 2048, {}},
            {"hc_mixed-39", "layer39_ffn_input", 2048, {}},
            {"ffn_moe_topk-39", "layer39_experts", 8, {}},
            {"ffn_out-39", "layer39_ffn_out", 2048, {}},
            {"l_last-39", "layer39_out", 8192, {}},
        };
    } else if (trace_layer3) {
        // hc_mixed-3 runs twice per layer; list order maps the first occurrence to the attention input.
        layer.capture_mask = true;
        layer.tensors = {
            {"l_last-2", "layer2_out", 8192, {}},
            {"hc_mixed-3", "layer3_attn_input", 2048, {}},
            {"indexer_q-3", "layer3_index_q", 512, {}},
            {"indexer_k_raw-3", "layer3_index_k_raw", 128, {}},
            {"attn_pregate-3", "layer3_attn_pregate", 4096, {}},
            {"attn_output-3", "layer3_attn_out", 2048, {}},
            {"hc_mixed-3", "layer3_ffn_input", 2048, {}},
            {"ffn_moe_topk-3", "layer3_experts", 8, {}},
            {"ffn_out-3", "layer3_ffn_out", 2048, {}},
            {"l_last-3", "layer3_out", 8192, {}},
        };
    } else if (trace_layer2) {
        // hc_mixed-2 runs twice per layer: once for attention, once for the FFN.
        layer.tensors = {
            {"l_last-1", "layer1_out", 8192, {}},
            {"hc_mixed-2", "layer2_attn_input", 2048, {}},
            {"linear_attn_out-2", "layer2_attn_out", 2048, {}},
            {"hc_mixed-2", "layer2_ffn_input", 2048, {}},
            {"ffn_moe_topk-2", "layer2_experts", 8, {}},
            {"ffn_out-2", "layer2_ffn_out", 2048, {}},
            {"l_last-2", "layer2_out", 8192, {}},
        };
    } else if (trace_layer1) {
        layer.tensors = {
            {"l_last-0", "layer0_out", 8192, {}},
            {"", "ple_residual", 8192, {}},
            {"hc_mixed-1", "layer1_attn_input", 2048, {}},
            {"linear_attn_out-1", "layer1_attn_out", 2048, {}},
            {"hc_mixed-1", "layer1_ffn_input", 2048, {}},
            {"ffn_out-1", "layer1_ffn_out", 2048, {}},
            {"ffn_moe_topk-1", "layer1_experts", 8, {}},
            {"l_last-1", "layer1_out", 8192, {}},
        };
    }
    const std::unique_ptr<llama_context, decltype(&llama_free)> ctx(
        llama_init_from_model(model.get(), cp), llama_free);
    if (!ctx) {
        throw std::runtime_error("cannot create context");
    }
    const std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(
        llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    if (!batch) {
        throw std::runtime_error("cannot create batch");
    }

    std::cout << std::setprecision(std::numeric_limits<float>::max_digits10)
              << "schema\tqwen4-reference-v1\n"
              << "llama_version\t" << llama_version() << '\n'
              << "llama_revision\t" << LLAMA_REFERENCE_REVISION << '\n'
              << "prompt\t" << active_prompt << '\n'
              << "vocab_size\t" << n_vocab << '\n'
              << "steps_requested\t" << steps << '\n';
    if (unpacked || trace_head || trace_trunk) {
        std::cout << "cpu_repack\t" << (unpacked ? "disabled" : "enabled") << '\n';
    }
    if (trace_layer3) {
        // meta_val_str reads raw GGUF metadata, so report the per-mode constant instead.
        std::cout << "indexer_top_k\t" << (mode == "--layer3-short-serial" ? 8 : 2048) << '\n';
    }
    std::cout << "prompt_ids";
    for (const auto id : prompt_ids) {
        std::cout << '\t' << id;
    }
    std::cout << '\n';

    const float * logits = nullptr;
    if (serial) {
        for (int i = 0; i < n_prompt; ++i) {
            logits = decode(ctx.get(), batch.get(), &prompt_ids[i], 1, i);
            if (!trace_head || i + 1 == n_prompt) {
                write_layer(layer, trace_head ? 0 : i);
            }
            if (i + 1 < n_prompt) {
                layer.selected.clear();
                for (auto & tensor : layer.tensors) {
                    tensor.values.clear();
                }
            }
        }
    } else {
        logits = decode(ctx.get(), batch.get(), prompt_ids.data(), n_prompt, 0);
    }
    if (mode == "--embeddings") {
        if (capture.error) {
            std::rethrow_exception(capture.error);
        }
        if (capture.token.empty() || capture.ple.empty()) {
            throw std::runtime_error("embedding capture incomplete after the first decode");
        }
        for (size_t i = 0; i < capture.token.size(); ++i) {
            std::cout << "token_embedding\t" << i << '\t' << capture.token[i] << '\n';
        }
        for (size_t i = 0; i < capture.rows.size(); ++i) {
            std::cout << "ngram_row\t" << i << '\t' << capture.rows[i] << '\n';
        }
        for (size_t i = 0; i < capture.ple.size(); ++i) {
            std::cout << "ngram_embedding\t" << i << '\t' << capture.ple[i] << '\n';
        }
    } else if (mode == "--layer0" || (trace_layers && !serial)) {
        write_layer(layer, 0);
    }
    for (int step = 1; step <= steps; ++step) {
        llama_token best = 0;
        for (llama_token id = 0; id < n_vocab; ++id) {
            if (std::isnan(logits[id])) {
                throw std::runtime_error("NaN logit for token " + std::to_string(id));
            }
            if (logits[id] > logits[best]) {
                best = id;
            }
        }
        if (!std::isfinite(logits[best])) {
            throw std::runtime_error("no finite maximum logit");
        }

        if (step == 1) {
            std::vector<llama_token> ids(n_vocab);
            std::iota(ids.begin(), ids.end(), 0);
            const int top = std::min(n_vocab, 8);
            std::partial_sort(ids.begin(), ids.begin() + top, ids.end(), [logits](llama_token a, llama_token b) {
                return logits[a] == logits[b] ? a < b : logits[a] > logits[b];
            });
            assert(ids.front() == best);
            for (int rank = 0; rank < top; ++rank) {
                const auto id = ids[rank];
                std::cout << "top_logit\t" << id << '\t' << logits[id] << '\n';
            }
            if (mode == "--all-logits" || trace_head) {
                for (llama_token id = 0; id < n_vocab; ++id) {
                    std::cout << "logit\t" << id << '\t' << logits[id] << '\n';
                }
            }
        }
        std::cout << "greedy\t" << step << '\t' << best << '\t' << logits[best] << '\n';
        if (trace_head) {
            float runner_up = -std::numeric_limits<float>::infinity();
            for (llama_token id = 0; id < n_vocab; ++id) {
                if (id != best) {
                    runner_up = std::max(runner_up, logits[id]);
                }
            }
            std::cout << "greedy_margin\t" << step << '\t' << logits[best] - runner_up << '\n';
        }
        const bool eog = llama_vocab_is_eog(vocab, best);
        if (eog || step == steps) {
            std::cout << "stop\t" << (eog ? "eog" : "limit") << '\n';
            break;
        }
        logits = decode(ctx.get(), batch.get(), &best, 1, n_prompt + step - 1);
    }
    if (!std::cout.flush()) {
        throw std::runtime_error("cannot write output");
    }
}

int main(int argc, char ** argv) {
    int steps = 1;
    const std::string_view mode = argc == 4 ? argv[3] : "";
    bool valid = argc >= 2 && (argc <= 3 || mode == "--all-logits" || mode == "--embeddings"
                              || mode == "--layer0" || mode == "--layer1" || mode == "--layer1-serial"
                              || mode == "--layer2" || mode == "--layer2-serial"
                              || mode == "--layer3-serial" || mode == "--layer3-short-serial"
                              || mode == "--trunk-serial" || mode == "--head-serial"
                              || mode == "--trunk-unpacked-serial" || mode == "--head-unpacked-serial"
                              || mode == "--layer2-unpacked-serial" || mode == "--layer3-unpacked-serial"
                              || mode == "--layer3-short-unpacked-serial");
    if (argc >= 3) {
        const std::string_view arg(argv[2]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, steps);
        valid = valid && parsed.ec == std::errc{} && parsed.ptr == end && steps >= 1 && steps <= 32;
    }
    if (!valid) {
        std::cerr << "usage: " << argv[0]
                  << " FIRST_SHARD.gguf [STEPS [--all-logits | --embeddings | --layer0 | --layer1 | "
                      "--layer1-serial | --layer2 | --layer2-serial | --layer3-serial | "
                      "--layer3-short-serial | --trunk-serial | --head-serial | "
                      "--layer2-unpacked-serial | --layer3-unpacked-serial | --layer3-short-unpacked-serial | "
                      "--trunk-unpacked-serial | --head-unpacked-serial]]\n";
        return 2;
    }

    llama_backend_init();
    int status = 0;
    try {
        run(argv[1], steps, mode);
    } catch (const std::exception & error) {
        std::cerr << "reference: " << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
