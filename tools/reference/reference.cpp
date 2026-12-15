#include "llama.h"

#include <algorithm>
#include <cassert>
#include <charconv>
#include <cmath>
#include <cstdint>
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

static void run(const char * model_path, int steps, bool all_logits, bool embeddings) {
    ggml_backend_dev_t offload_devices[] = {nullptr};
    auto mp = llama_model_default_params();
    mp.devices = offload_devices;
    mp.n_gpu_layers = 0;
    mp.load_mode = LLAMA_LOAD_MODE_MMAP;
    mp.lazy_mode = LLAMA_LAZY_MODE_ON;
    mp.load_mtp = false;
    const std::unique_ptr<llama_model, decltype(&llama_model_free)> model(
        llama_model_load_from_file(model_path, mp), llama_model_free);
    if (!model) {
        throw std::runtime_error("cannot load model");
    }

    const llama_vocab * vocab = llama_model_get_vocab(model.get());
    const int n_vocab = llama_vocab_n_tokens(vocab);
    const int n_prompt = -llama_tokenize(vocab, prompt, sizeof(prompt) - 1, nullptr, 0, true, false);
    if (n_vocab <= 0 || n_prompt <= 0 || n_prompt + steps > context_size) {
        throw std::runtime_error("invalid vocabulary or prompt size");
    }
    std::vector<llama_token> prompt_ids(n_prompt);
    if (llama_tokenize(vocab, prompt, sizeof(prompt) - 1, prompt_ids.data(), n_prompt, true, false) != n_prompt) {
        throw std::runtime_error("cannot tokenize prompt");
    }

    auto cp = llama_context_default_params();
    cp.n_ctx = context_size;
    cp.n_seq_max = 1;
    cp.n_batch = cp.n_ubatch = n_prompt;
    cp.n_threads = cp.n_threads_batch = threads;
    cp.offload_kqv = cp.op_offload = false;
    embedding_capture capture;
    if (embeddings) {
        capture.n_tokens = n_prompt;
        cp.cb_eval = embedding_cb_eval;
        cp.cb_eval_user_data = &capture;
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
              << "prompt\t" << prompt << '\n'
              << "vocab_size\t" << n_vocab << '\n'
              << "steps_requested\t" << steps << '\n'
              << "prompt_ids";
    for (const auto id : prompt_ids) {
        std::cout << '\t' << id;
    }
    std::cout << '\n';

    const float * logits = decode(ctx.get(), batch.get(), prompt_ids.data(), n_prompt, 0);
    if (embeddings) {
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
            if (all_logits) {
                for (llama_token id = 0; id < n_vocab; ++id) {
                    std::cout << "logit\t" << id << '\t' << logits[id] << '\n';
                }
            }
        }
        std::cout << "greedy\t" << step << '\t' << best << '\t' << logits[best] << '\n';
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
    const bool all_logits = argc == 4 && std::string_view(argv[3]) == "--all-logits";
    const bool embeddings = argc == 4 && std::string_view(argv[3]) == "--embeddings";
    bool valid = argc >= 2 && (argc <= 3 || all_logits || embeddings);
    if (argc >= 3) {
        const std::string_view arg(argv[2]);
        const auto end = arg.data() + arg.size();
        const auto parsed = std::from_chars(arg.data(), end, steps);
        valid = valid && parsed.ec == std::errc{} && parsed.ptr == end && steps >= 1 && steps <= 32;
    }
    if (!valid) {
        std::cerr << "usage: " << argv[0] << " FIRST_SHARD.gguf [STEPS [--all-logits | --embeddings]]\n";
        return 2;
    }

    llama_backend_init();
    int status = 0;
    try {
        run(argv[1], steps, all_logits, embeddings);
    } catch (const std::exception & error) {
        std::cerr << "reference: " << error.what() << '\n';
        status = 1;
    }
    llama_backend_free();
    return status;
}
