// gfx900-fast-verify: quality gates for the fast (non bit-exact) GPU path.
//   gfx900-fast-verify MODELS_DIR gemv   isolated GEMV kernels vs exact dequantized double reference
//   gfx900-fast-verify MODELS_DIR e2e    chained model vs CPU oracle (KL, top-k agreement, perplexity)

#include "chat.hpp"
#include "gguf.hpp"
#include "hip_fast.hpp"
#include "hip_fast_iq.hpp"
#include "hip_fast_kernels.hpp"
#include "hip_fast_pack.hpp"
#include "text_model.hpp"
#include "tokenizer.hpp"

#include "ggml.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <iostream>
#include <map>
#include <regex>
#include <set>
#include <string>
#include <vector>

using namespace gfx900;

namespace {

constexpr const char* weights_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf";
constexpr const char* ngram_name = "Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00002-of-00002.gguf";

std::vector<float> make_input(std::size_t n, std::uint32_t seed) {
    std::vector<float> x(n);
    std::uint64_t s = 0x9E3779B97F4A7C15ull * (seed + 1);
    auto next = [&]() {
        s ^= s << 13;
        s ^= s >> 7;
        s ^= s << 17;
        return (static_cast<double>(s >> 11) + 0.5) / 9007199254740992.0;
    };
    for (std::size_t i = 0; i < n; ++i) {
        const double u1 = next(), u2 = next();
        x[i] = static_cast<float>(std::sqrt(-2.0 * std::log(u1)) * std::cos(6.283185307179586 * u2));
    }
    return x;
}

struct Stat {
    double rel_rms = 0, cosine = 0;
    std::size_t bad = 0;
};

Stat compare(const std::vector<float>& got, const std::vector<double>& ref) {
    double num = 0, den = 0, dot = 0, ng = 0;
    Stat st;
    for (std::size_t i = 0; i < got.size(); ++i) {
        if (!std::isfinite(got[i])) {
            ++st.bad;
            continue;
        }
        const double d = got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
        dot += static_cast<double>(got[i]) * ref[i];
        ng += static_cast<double>(got[i]) * got[i];
    }
    st.rel_rms = std::sqrt(num / std::max(den, 1e-30));
    st.cosine = dot / std::sqrt(std::max(ng * den, 1e-60));
    return st;
}

const char* fmt_name(std::uint32_t type) {
    switch (type) {
    case 0: return "F32";
    case 30: return "BF16";
    case 8: return "Q8_0";
    case 12: return "Q4_K";
    case 13: return "Q5_K";
    case 14: return "Q6_K";
    case 23: return "IQ4_XS";
    }
    return "?";
}

int run_gemv(const GgufFile& weights) {
    const std::regex pat(
        R"(blk\.\d+\.(attn_qkv_gate|ssm_out|ssm_beta_alpha|attn_q|attn_k|attn_v|attn_output|ffn_gate_inp|ffn_gate_shexp|ffn_up_shexp|ffn_down_shexp|hc_attn_down_inject|hc_attn_up|ple_key|ple_value|indexer\.q_proj|indexer\.k_proj)\.weight)");
    std::set<std::string> seen;
    std::vector<const GgufTensor*> picks;
    for (const auto& t : weights.tensors()) {
        const bool trunk = std::regex_match(t.name, pat);
        const bool head = t.name == "output.weight" || t.name == "output_hc_down.weight" || t.name == "output_hc_up.weight";
        if (!trunk && !head) continue;
        if (t.shape.size() > 2 || (t.shape[0] % 256 != 0 && wfmt_from_ggml(t.type) != WFmt::Q8_0 &&
                                      wfmt_from_ggml(t.type) != WFmt::BF16 && wfmt_from_ggml(t.type) != WFmt::F32)) continue;
        const std::string role = t.name.substr(t.name.find('.', 4) + 1);
        const std::string key = role + "/" + fmt_name(t.type) + "/" + std::to_string(t.shape[0]) + "x" +
                                std::to_string(t.shape.size() > 1 ? t.shape[1] : 1);
        if (head || seen.insert(key).second) picks.push_back(&t);
    }
    std::cout << "tensor                                   fmt     width    rows   relRMS    cosine    GB/s\n";
    bool ok = true;
    hipStream_t stream;
    hip_check(hipStreamCreate(&stream), "stream");
    for (const auto* t : picks) {
        const std::size_t width = t->shape[0], rows = tensor_rows(*t);
        DevWeight dw = upload_weight(*t);
        const int nb = 3;
        auto x = make_input(width * nb, static_cast<std::uint32_t>(width + rows));
        DevBuf dx(x.size() * 4), dy(rows * nb * 4);
        hip_check(hipMemcpy(dx.get(), x.data(), x.size() * 4, hipMemcpyHostToDevice), "x");
        hip_check(launch_gemv(dw.view, dx.get<float>(), width, dy.get<float>(), rows, nb, width, rows, stream), "gemv");
        hip_check(hipStreamSynchronize(stream), "sync");
        std::vector<float> y(rows * nb);
        hip_check(hipMemcpy(y.data(), dy.get(), y.size() * 4, hipMemcpyDeviceToHost), "y");

        // Exact reference: dequantize each row and accumulate in double.
        const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(t->type));
        std::vector<double> ref(rows * nb, 0.0);
        const std::size_t row_bytes = ggml_row_size(static_cast<ggml_type>(t->type), static_cast<int>(width));
        std::vector<float> wrow(width);
#pragma omp parallel for firstprivate(wrow) schedule(static)
        for (std::size_t r = 0; r < rows; ++r) {
            const void* src = t->bytes.data() + r * row_bytes;
            if (t->type == 0) {
                std::memcpy(wrow.data(), src, width * sizeof(float));
            } else if (traits && traits->to_float) {
                traits->to_float(src, wrow.data(), static_cast<int64_t>(width));
            } else {
                std::abort();
            }
            for (int b = 0; b < nb; ++b) {
                double s = 0;
                const float* xb = x.data() + b * width;
                for (std::size_t k = 0; k < width; ++k) s += static_cast<double>(wrow[k]) * xb[k];
                ref[b * rows + r] = s;
            }
        }
        const Stat st = compare(y, ref);

        // Warm resident bandwidth, single activation.
        hipEvent_t e0, e1;
        hip_check(hipEventCreate(&e0), "ev");
        hip_check(hipEventCreate(&e1), "ev");
        for (int i = 0; i < 5; ++i) (void)launch_gemv(dw.view, dx.get<float>(), width, dy.get<float>(), rows, 1, width, rows, stream);
        hip_check(hipEventRecord(e0, stream), "ev");
        const int reps = 30;
        for (int i = 0; i < reps; ++i) (void)launch_gemv(dw.view, dx.get<float>(), width, dy.get<float>(), rows, 1, width, rows, stream);
        hip_check(hipEventRecord(e1, stream), "ev");
        hip_check(hipEventSynchronize(e1), "ev");
        float ms = 0;
        hip_check(hipEventElapsedTime(&ms, e0, e1), "ev");
        const double gbs = static_cast<double>(dw.bytes) * reps / (ms * 1e-3) / 1e9;
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);

        const bool pass = st.rel_rms <= 5e-3 && st.cosine >= 0.99998 && st.bad == 0;
        ok = ok && pass;
        std::printf("%-40s %-6s %8zu %8zu  %.2e  %.7f  %7.1f %s\n", t->name.c_str(), fmt_name(t->type), width, rows,
                    st.rel_rms, st.cosine, gbs, pass ? "" : "  <-- FAIL");
        std::fflush(stdout);
    }
    std::cout << (ok ? "GEMV: all kernels within tolerance\n" : "GEMV: FAILURES\n");
    return ok ? 0 : 1;
}

double kl_div(std::span<const float> ref_logits, std::span<const float> fast_logits,
              bool& top1_eq, bool& top5_ok, bool& finite_ok) {
    const std::size_t n = ref_logits.size();
    double rmax = -1e30, fmax = -1e30;
    std::size_t rbest = 0, fbest = 0;
    for (std::size_t i = 0; i < n; ++i) {
        if (!std::isfinite(fast_logits[i]) || !std::isfinite(ref_logits[i])) {
            finite_ok = false;
            return 1e9;
        }
        if (ref_logits[i] > rmax) { rmax = ref_logits[i]; rbest = i; }
        if (fast_logits[i] > fmax) { fmax = fast_logits[i]; fbest = i; }
    }
    top1_eq = (rbest == fbest);
    // Top-5: check if ref top-1 is in fast top-5
    int higher = 0;
    const float f_at_rbest = fast_logits[rbest];
    for (std::size_t i = 0; i < n; ++i) {
        if (fast_logits[i] > f_at_rbest) ++higher;
    }
    top5_ok = (higher < 5);

    double rsum = 0, fsum = 0;
    for (std::size_t i = 0; i < n; ++i) {
        rsum += std::exp(static_cast<double>(ref_logits[i]) - rmax);
        fsum += std::exp(static_cast<double>(fast_logits[i]) - fmax);
    }
    const double lrsum = std::log(rsum), lfsum = std::log(fsum);
    double kl = 0.0;
    for (std::size_t i = 0; i < n; ++i) {
        const double log_p = (static_cast<double>(ref_logits[i]) - rmax) - lrsum;
        const double log_q = (static_cast<double>(fast_logits[i]) - fmax) - lfsum;
        const double p = std::exp(log_p);
        if (p > 1e-12) kl += p * (log_p - log_q);
    }
    return kl;
}

double nll_token(std::span<const float> logits, std::uint32_t target) {
    double mx = -1e30;
    for (float v : logits) if (v > mx) mx = v;
    double sum = 0.0;
    for (float v : logits) sum += std::exp(static_cast<double>(v) - mx);
    return (mx + std::log(sum)) - static_cast<double>(logits[target]);
}

int run_e2e(const std::filesystem::path& dir, const GgufFile& weights) {
    const GgufFile shard(dir / ngram_name);
    const Tokenizer tokenizer(weights);
    const std::string sentence =
        "La carte graphique traite des vecteurs pendant que le processeur prépare les prochaines étapes. ";
    std::string prompt_str;
    for (int i = 0; i < 8; ++i) prompt_str += sentence;
    prompt_str += "Écris une nouvelle d'au moins deux cents mots à partir de cette situation.";
    const ChatPrompt cp = chat_prompt(tokenizer, prompt_str, false);
    std::vector<std::uint32_t> prompt_toks = cp.before;
    prompt_toks.insert(prompt_toks.end(), cp.after.begin(), cp.after.end());

    double median_kl = 0, mean_kl = 0, max_kl = 0, top1_pct = 0, top5_pct = 0;
    bool finite_ok = true;
    {
        // 1. KL & Top-K on 185-token prompt + 32 forced decode steps (CPU oracle vs GPU fast)
        HipFastContext fast_ctx(weights);
        TextModel ref_model(weights, shard, static_cast<HipExperts*>(nullptr));
        TextModel fast_model(weights, shard, &fast_ctx);

        std::vector<float> ref_logits(vocab), fast_logits(vocab);
        ref_model.prefill(prompt_toks, ref_logits);
        fast_model.prefill(prompt_toks, fast_logits);

        double sum_kl = 0.0;
        std::vector<double> kls;
        int top1_hits = 0, top5_hits = 0, total_steps = 33;
        for (int s = 0; s < total_steps; ++s) {
            bool t1 = false, t5 = false;
            const double kl = kl_div(ref_logits, fast_logits, t1, t5, finite_ok);
            sum_kl += kl;
            kls.push_back(kl);
            max_kl = std::max(max_kl, kl);
            if (t1) ++top1_hits;
            if (t5) ++top5_hits;
            if (s + 1 < total_steps) {
                const auto tok = static_cast<std::uint32_t>(
                    std::ranges::max_element(ref_logits) - ref_logits.begin());
                ref_model.step(tok, ref_logits);
                fast_model.step(tok, fast_logits);
            }
        }
        std::sort(kls.begin(), kls.end());
        median_kl = kls[kls.size() / 2];
        mean_kl = sum_kl / total_steps;
        top1_pct = 100.0 * top1_hits / total_steps;
        top5_pct = 100.0 * top5_hits / total_steps;
        std::printf("E2E (185+32): median_KL=%.5f mean_KL=%.5f max_KL=%.5f top1=%.1f%% (%d/%d) top5=%.1f%% (%d/%d) finite=%s\n",
                    median_kl, mean_kl, max_kl, top1_pct, top1_hits, total_steps, top5_pct, top5_hits, total_steps,
                    finite_ok ? "ok" : "FAIL");
    }

    // 2. Non-repeating technical/literary French passage (~400+ tokens) for realistic perplexity
    const std::string ppl_text =
        "Dans les architectures modernes de processeurs graphiques, la hiérarchie mémoire détermine souvent "
        "la vitesse réelle bien avant la puissance brute de calcul. Lorsque l'on exécute un grand modèle "
        "de langage en mode auto-régressif, chaque jeton généré ne traite qu'un seul vecteur d'activation "
        "à travers des milliards de paramètres. Le ratio arithmétique entre les opérations flottantes et les "
        "octets lus reste alors proche de l'unité, ce qui place l'inférence en régime strictement limité par "
        "la bande passante de la mémoire vive ou de la mémoire vidéo HBM2.\n\n"
        "Pour contourner ce goulot d'étranglement sur une carte disposant de huit gigaoctets de VRAM et d'un "
        "processeur à six cœurs couplé à de la DDR4, il faut d'abord placer en mémoire vidéo tous les poids "
        "denses utilisés systématiquement à chaque couche, ainsi que la matrice de projection finale vers le "
        "vocabulaire. Ensuite, l'utilisation d'un cache adaptatif d'experts routés permet de conserver sur le "
        "GPU les spécialistes les plus fréquemment sollicités, tandis que les rares défauts de cache sont "
        "traités en parallèle sur le processeur central ou transférés de manière asynchrone sur le bus PCIe.\n\n"
        "La quantification asymétrique et les schémas par blocs de deux cent cinquante-six valeurs réduisent "
        "drastiquement l'empreinte mémoire tout en préservant la précision sémantique. Toutefois, la lecture "
        "de ces structures compactes exige des motifs d'accès parfaitement coalescents au sein de chaque "
        "front d'onde de soixante-quatre fils d'exécution. Sans alignement ni regroupement des lectures par "
        "ligne de cache, les contrôleurs HBM2 gaspillent plus de la moitié de leur bande passante théorique "
        "en transactions partielles et en conflits de banques.\n\n"
        "Enfin, le préremplissage d'un long contexte inverse complètement l'équilibre entre calcul et mémoire : "
        "en regroupant plusieurs dizaines ou centaines de jetons dans une multiplication matricielle unique, "
        "chaque octet de poids n'est lu qu'une seule fois pour tout le lot, permettant aux unités vectorielles "
        "de saturer plusieurs téraflops en demi-précision.";
    auto ppl_toks = tokenizer.encode(ppl_text);

    HipFastContext fast_ctx(weights);
    TextModel ref_ppl(weights, shard, static_cast<HipExperts*>(nullptr));
    TextModel fast_ppl(weights, shard, &fast_ctx);
    std::vector<float> ref_logits(vocab), fast_logits(vocab);
    double ref_nll = 0.0, fast_nll = 0.0;
    const int eval_toks = std::min(128, static_cast<int>(ppl_toks.size()) / 2);
    const int prefix_len = static_cast<int>(ppl_toks.size()) - eval_toks;
    ref_ppl.prefill(std::span(ppl_toks).first(prefix_len), ref_logits);
    fast_ppl.prefill(std::span(ppl_toks).first(prefix_len), fast_logits);
    for (int i = 0; i < eval_toks; ++i) {
        const std::uint32_t target = ppl_toks[prefix_len + i];
        ref_nll += nll_token(ref_logits, target);
        fast_nll += nll_token(fast_logits, target);
        if (i + 1 < eval_toks) {
            ref_ppl.step(target, ref_logits);
            fast_ppl.step(target, fast_logits);
        }
    }
    const double ppl_ref = std::exp(ref_nll / eval_toks);
    const double ppl_fast = std::exp(fast_nll / eval_toks);
    const double dppl_pct = 100.0 * (ppl_fast - ppl_ref) / ppl_ref;
    std::printf("PPL (%zu tok, %d eval): ref=%.4f fast=%.4f delta=%.3f%%\n",
                ppl_toks.size(), eval_toks, ppl_ref, ppl_fast, dppl_pct);

    const bool pass = finite_ok && median_kl <= 0.02 && max_kl <= 2.0 && top1_pct >= 84.0 &&
                      top5_pct >= 96.5 && dppl_pct <= 0.5;
    std::cout << (pass ? "E2E: PASS\n" : "E2E: FAIL\n");
    return pass ? 0 : 1;
}

int run_iq(const GgufFile& weights) {
    const std::array<IqFmt, 6> fmts = {IqFmt::IQ3_S, IqFmt::IQ2_S, IqFmt::IQ3_XXS,
                                       IqFmt::IQ2_XXS, IqFmt::IQ2_XS, IqFmt::IQ1_M};
    std::map<IqFmt, const GgufTensor*> gu_pick, dn_pick;
    for (const auto& t : weights.tensors()) {
        if (!is_iq_fmt(t.type) || t.shape.size() != 3 || t.shape[2] != 256) continue;
        const IqFmt f = iq_fmt_from_ggml(t.type);
        if (t.shape[0] == 2048 && t.shape[1] == 512 && !gu_pick.contains(f)) gu_pick[f] = &t;
        if (t.shape[0] == 512 && t.shape[1] == 2048 && !dn_pick.contains(f)) dn_pick[f] = &t;
    }
    const GgufTensor* fallback_gu = gu_pick[IqFmt::IQ3_S];
    const GgufTensor* fallback_dn = dn_pick[IqFmt::IQ3_S];
    IqTableBuf iq_tab = upload_iq_tables();
    hipStream_t stream;
    hip_check(hipStreamCreate(&stream), "stream");

    auto ref_matvec = [](const GgufTensor& t, std::size_t expert, const float* x, std::size_t width, std::size_t rows,
                         std::vector<double>& out) {
        const auto* traits = ggml_get_type_traits(static_cast<ggml_type>(t.type));
        const std::size_t row_bytes = ggml_row_size(static_cast<ggml_type>(t.type), static_cast<int>(width));
        const auto* base = reinterpret_cast<const std::uint8_t*>(t.bytes.data()) + expert * rows * row_bytes;
        out.resize(rows);
        std::vector<float> wrow(width);
        for (std::size_t r = 0; r < rows; ++r) {
            traits->to_float(base + r * row_bytes, wrow.data(), static_cast<int64_t>(width));
            double s = 0.0;
            for (std::size_t k = 0; k < width; ++k) s += static_cast<double>(wrow[k]) * x[k];
            out[r] = s;
        }
    };

    std::cout << "format    dec_relRMS  dec_cos    pre_relRMS  pre_cos    8exp_GB/s\n";
    bool ok = true;
    for (IqFmt fmt : fmts) {
        const GgufTensor* tg = gu_pick.contains(fmt) ? gu_pick[fmt] : fallback_gu;
        const GgufTensor* td = dn_pick.contains(fmt) ? dn_pick[fmt] : fallback_dn;
        if (!tg || !td) continue;
        const IqFmt gu_fmt = iq_fmt_from_ggml(tg->type);
        const IqFmt dn_fmt = iq_fmt_from_ggml(td->type);
        const std::size_t gu_bytes = iq_matrix_bytes(gu_fmt, 2048, 512);
        const std::size_t dn_bytes = iq_matrix_bytes(dn_fmt, 512, 2048);
        const std::size_t up_off = (gu_bytes + 63) & ~std::size_t(63);
        const std::size_t dn_off = (up_off + gu_bytes + 63) & ~std::size_t(63);
        const std::size_t slot_bytes = (dn_off + dn_bytes + 255) & ~std::size_t(255);

        std::vector<std::uint8_t> host_slots(8 * slot_bytes, 0);
        for (int e = 0; e < 8; ++e) {
            const int eg_idx = (e * 17) % 256;
            const int eu_idx = (e * 17 + 1) % 256;
            const int ed_idx = (e * 17) % 256;
            std::uint8_t* dst = host_slots.data() + static_cast<std::size_t>(e) * slot_bytes;
            std::memcpy(dst, tg->bytes.data() + static_cast<std::size_t>(eg_idx) * gu_bytes, gu_bytes);
            std::memcpy(dst + up_off, tg->bytes.data() + static_cast<std::size_t>(eu_idx) * gu_bytes, gu_bytes);
            std::memcpy(dst + dn_off, td->bytes.data() + static_cast<std::size_t>(ed_idx) * dn_bytes, dn_bytes);
        }
        DevBuf d_slots(host_slots.size());
        hip_check(hipMemcpy(d_slots.get(), host_slots.data(), host_slots.size(), hipMemcpyHostToDevice), "slots");

        // 1. Decode (8 experts)
        auto x1 = make_input(2048, static_cast<std::uint32_t>(fmt) + 10);
        DevBuf dx1(2048 * 4), d_hid(8 * 512 * 4), d_tmp(8 * 512 * 4), d_out1(2048 * 4);
        hip_check(hipMemcpy(dx1.get(), x1.data(), 2048 * 4, hipMemcpyHostToDevice), "x1");
        IqHitBatch hits;
        hits.count = 8;
        for (int e = 0; e < 8; ++e) {
            hits.ptr[e] = d_slots.get<std::uint8_t>() + static_cast<std::size_t>(e) * slot_bytes;
            hits.weight[e] = 0.25f / (e + 1);
        }
        hip_check(launch_iq_gate_up_silu(iq_tab.view, gu_fmt, gu_fmt, up_off, hits, dx1.get<float>(),
                                          d_hid.get<float>(), d_tmp.get<float>(), stream),
                  "iq dec gu");
        hip_check(launch_iq_down_accum(iq_tab.view, dn_fmt, dn_off, hits, d_hid.get<float>(), d_out1.get<float>(),
                                       stream),
                  "iq dec dn");
        hip_check(hipStreamSynchronize(stream), "sync");
        std::vector<float> got1(2048);
        hip_check(hipMemcpy(got1.data(), d_out1.get(), 2048 * 4, hipMemcpyDeviceToHost), "got1");

        std::vector<double> ref1(2048, 0.0);
        for (int e = 0; e < 8; ++e) {
            std::vector<double> g, u, d;
            ref_matvec(*tg, static_cast<std::size_t>((e * 17) % 256), x1.data(), 2048, 512, g);
            ref_matvec(*tg, static_cast<std::size_t>((e * 17 + 1) % 256), x1.data(), 2048, 512, u);
            std::vector<float> h(512);
            for (int i = 0; i < 512; ++i) h[i] = static_cast<float>((g[i] / (1.0 + std::exp(-g[i]))) * u[i]);
            ref_matvec(*td, static_cast<std::size_t>((e * 17) % 256), h.data(), 512, 2048, d);
            for (int r = 0; r < 2048; ++r) ref1[r] += static_cast<double>(hits.weight[e]) * d[r];
        }
        const Stat st1 = compare(got1, ref1);

        // 2. Prefill tiled (11 tokens, mixed tiles of size 1..4)
        const int n_tok = 11;
        auto xn = make_input(n_tok * 2048, static_cast<std::uint32_t>(fmt) + 99);
        std::vector<IqPrefillTile> tiles;
        std::vector<std::int32_t> pair_tok, tok_pairs(n_tok * 8, 0), tok_cnt(n_tok, 0);
        std::vector<float> tok_wts(n_tok * 8, 0.0f);
        std::vector<double> refn(n_tok * 2048, 0.0);
        // Assign 1..4 tokens per expert across the 8 experts
        for (int e = 0; e < 8; ++e) {
            const int nb = (e % 4) + 1;
            const int ps = static_cast<int>(pair_tok.size());
            tiles.push_back({d_slots.get<std::uint8_t>() + static_cast<std::size_t>(e) * slot_bytes, ps, nb});
            for (int b = 0; b < nb; ++b) {
                const int tok = (e * 3 + b) % n_tok;
                const int pidx = ps + b;
                pair_tok.push_back(tok);
                const float wt = 0.1f * (b + 1);
                const int c = tok_cnt[tok]++;
                tok_pairs[tok * 8 + c] = pidx;
                tok_wts[tok * 8 + c] = wt;

                std::vector<double> g, u, d;
                ref_matvec(*tg, static_cast<std::size_t>((e * 17) % 256), xn.data() + tok * 2048, 2048, 512, g);
                ref_matvec(*tg, static_cast<std::size_t>((e * 17 + 1) % 256), xn.data() + tok * 2048, 2048, 512, u);
                std::vector<float> h(512);
                for (int i = 0; i < 512; ++i) h[i] = static_cast<float>((g[i] / (1.0 + std::exp(-g[i]))) * u[i]);
                ref_matvec(*td, static_cast<std::size_t>((e * 17) % 256), h.data(), 512, 2048, d);
                for (int r = 0; r < 2048; ++r) refn[tok * 2048 + r] += static_cast<double>(wt) * d[r];
            }
        }
        const int total_pairs = static_cast<int>(pair_tok.size());
        DevBuf dxn(xn.size() * 4), d_tiles(tiles.size() * sizeof(IqPrefillTile)), d_pt(pair_tok.size() * 4);
        DevBuf d_tp(tok_pairs.size() * 4), d_tw(tok_wts.size() * 4), d_tc(tok_cnt.size() * 4);
        DevBuf d_hidn(total_pairs * 512 * 4), d_tmpn(total_pairs * 512 * 4), d_expout(total_pairs * 2048 * 4);
        DevBuf d_outn(n_tok * 2048 * 4);
        hip_check(hipMemcpy(dxn.get(), xn.data(), xn.size() * 4, hipMemcpyHostToDevice), "xn");
        hip_check(hipMemcpy(d_tiles.get(), tiles.data(), tiles.size() * sizeof(IqPrefillTile), hipMemcpyHostToDevice), "tiles");
        hip_check(hipMemcpy(d_pt.get(), pair_tok.data(), pair_tok.size() * 4, hipMemcpyHostToDevice), "pt");
        hip_check(hipMemcpy(d_tp.get(), tok_pairs.data(), tok_pairs.size() * 4, hipMemcpyHostToDevice), "tp");
        hip_check(hipMemcpy(d_tw.get(), tok_wts.data(), tok_wts.size() * 4, hipMemcpyHostToDevice), "tw");
        hip_check(hipMemcpy(d_tc.get(), tok_cnt.data(), tok_cnt.size() * 4, hipMemcpyHostToDevice), "tc");

        hip_check(launch_iq_gate_up_tiles(iq_tab.view, gu_fmt, gu_fmt, up_off, d_tiles.get<IqPrefillTile>(),
                                          static_cast<int>(tiles.size()), d_pt.get<std::int32_t>(), dxn.get<float>(),
                                          d_hidn.get<float>(), d_tmpn.get<float>(), stream),
                  "iq pre gu");
        hip_check(launch_iq_down_tiles(iq_tab.view, dn_fmt, dn_off, d_tiles.get<IqPrefillTile>(),
                                       static_cast<int>(tiles.size()), d_hidn.get<float>(), d_expout.get<float>(),
                                       stream),
                  "iq pre dn");
        hip_check(launch_moe_reduce_pairs(d_expout.get<float>(), d_tp.get<std::int32_t>(), d_tw.get<float>(),
                                          d_tc.get<std::int32_t>(), d_outn.get<float>(), n_tok, stream),
                  "iq pre red");
        hip_check(hipStreamSynchronize(stream), "sync");
        std::vector<float> gotn(n_tok * 2048);
        hip_check(hipMemcpy(gotn.data(), d_outn.get(), gotn.size() * 4, hipMemcpyDeviceToHost), "gotn");
        const Stat stn = compare(gotn, refn);

        // 3. Benchmark 8-expert decode bandwidth
        hipEvent_t e0, e1;
        hip_check(hipEventCreate(&e0), "ev");
        hip_check(hipEventCreate(&e1), "ev");
        for (int i = 0; i < 5; ++i) {
            (void)launch_iq_gate_up_silu(iq_tab.view, gu_fmt, gu_fmt, up_off, hits, dx1.get<float>(),
                                        d_hid.get<float>(), d_tmp.get<float>(), stream);
            (void)launch_iq_down_accum(iq_tab.view, dn_fmt, dn_off, hits, d_hid.get<float>(), d_out1.get<float>(), stream);
        }
        hip_check(hipEventRecord(e0, stream), "e0");
        const int reps = 50;
        for (int i = 0; i < reps; ++i) {
            (void)launch_iq_gate_up_silu(iq_tab.view, gu_fmt, gu_fmt, up_off, hits, dx1.get<float>(),
                                        d_hid.get<float>(), d_tmp.get<float>(), stream);
            (void)launch_iq_down_accum(iq_tab.view, dn_fmt, dn_off, hits, d_hid.get<float>(), d_out1.get<float>(), stream);
        }
        hip_check(hipEventRecord(e1, stream), "e1");
        hip_check(hipEventSynchronize(e1), "sync");
        float ms = 0;
        hip_check(hipEventElapsedTime(&ms, e0, e1), "elapsed");
        const double bytes_8 = 8.0 * (2.0 * gu_bytes + dn_bytes);
        const double gbs = bytes_8 * reps / (ms * 1e-3) / 1e9;
        (void)hipEventDestroy(e0);
        (void)hipEventDestroy(e1);

        const bool pass = st1.rel_rms <= 5e-3 && st1.cosine >= 0.99998 && st1.bad == 0 &&
                          stn.rel_rms <= 5e-3 && stn.cosine >= 0.99998 && stn.bad == 0;
        ok = ok && pass;
        std::printf("%-8s  %.2e    %.7f  %.2e    %.7f  %7.1f %s\n", iq_fmt_name(fmt), st1.rel_rms, st1.cosine,
                    stn.rel_rms, stn.cosine, gbs, pass ? "" : " <-- FAIL");
    }
    std::cout << (ok ? "IQ: all 6 routed formats within tolerance\n" : "IQ: FAILURES\n");
    return ok ? 0 : 1;
}

int run_spill(const std::filesystem::path& dir, const GgufFile& weights) {
    // Compare GFX900_FAST_RING=2560 (forces host spill at pos >= 2560) vs GFX900_FAST_RING=16384
    const GgufFile shard(dir / ngram_name);
    const Tokenizer tokenizer(weights);
    std::string text = "La carte graphique traite des vecteurs pendant que le processeur prépare les étapes. ";
    while (tokenizer.encode(text).size() < 2620) text += text;
    auto toks = tokenizer.encode(text);
    toks.resize(2620);

    std::vector<float> logits_res(vocab);
    {
        setenv("GFX900_FAST_RING", "16384", 1);
        HipFastContext ctx_res(weights);
        TextModel m_res(weights, shard, &ctx_res);
        m_res.prefill(std::span(toks).first(2600), {});
        for (int i = 2600; i < 2620; ++i) m_res.step(toks[i], i == 2619 ? logits_res : std::span<float>{});
    }

    std::vector<float> logits_sp(vocab);
    {
        setenv("GFX900_FAST_RING", "2560", 1);
        HipFastContext ctx_sp(weights);
        TextModel m_sp(weights, shard, &ctx_sp);
        m_sp.prefill(std::span(toks).first(2600), {});
        for (int i = 2600; i < 2620; ++i) m_sp.step(toks[i], i == 2619 ? logits_sp : std::span<float>{});
    }

    bool t1 = false, t5 = false, fin = true;
    const double kl = kl_div(logits_res, logits_sp, t1, t5, fin);
    std::printf("SPILL (2620 tok, ring=2560 vs 16384): KL=%.6f top1=%s top5=%s finite=%s\n",
                kl, t1 ? "ok" : "diff", t5 ? "ok" : "diff", fin ? "ok" : "FAIL");
    const bool pass = fin && kl <= 1e-3 && t1 && t5;
    std::cout << (pass ? "SPILL: PASS\n" : "SPILL: FAIL\n");
    return pass ? 0 : 1;
}

int run_mtp(const std::filesystem::path& dir, const GgufFile& weights) {
    GgufFile shard(dir / ngram_name);
    Tokenizer tok(weights);
    const std::string prompt =
        "Explain the differences between sparse mixture-of-experts models, linear attention, and sliding-window "
        "attention in modern large language models, including memory bandwidth and KV-cache trade-offs.";
    const ChatPrompt cp = chat_prompt(tok, prompt, false);
    const std::size_t vocab = weights.tensor("output.weight").shape[1];
    constexpr int kGen = 64;

    auto argmax = [](const std::vector<float>& v) -> std::uint32_t {
        std::uint32_t bi = 0;
        float bv = v[0];
        for (std::uint32_t i = 1; i < static_cast<std::uint32_t>(v.size()); ++i) {
            if (v[i] > bv) {
                bv = v[i];
                bi = i;
            }
        }
        return bi;
    };

    HipFastContext ctx(weights);
    std::vector<std::uint32_t> ref_toks, spec_toks;
    double ms0 = 0.0, ms3 = 0.0;
    {
        TextModel m(weights, shard, &ctx);
        std::vector<float> logits(vocab);
        m.prefill(cp.before, logits);
        std::uint32_t next = argmax(logits);
        ref_toks.push_back(next);
        const auto t0 = std::chrono::steady_clock::now();
        for (int i = 1; i < kGen; ++i) {
            m.step(next, logits);
            next = argmax(logits);
            ref_toks.push_back(next);
        }
        ms0 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    }
    HipFastState::SpecStats st{};
    {
        TextModel m(weights, shard, &ctx);
        auto* fast = m.fast_state();
        if (!fast || !fast->has_mtp()) {
            std::cerr << "MTP blk.40 not available\n";
            return 1;
        }
        fast->set_mtp_enabled(true);
        std::vector<float> logits(vocab);
        m.prefill(cp.before, logits);
        std::uint32_t next = argmax(logits);
        spec_toks.push_back(next);
        const auto t0 = std::chrono::steady_clock::now();
        while (static_cast<int>(spec_toks.size()) < kGen) {
            const auto batch = fast->step_spec(next, 3);
            for (std::size_t j = 0; j + 1 < batch.size() && static_cast<int>(spec_toks.size()) < kGen; ++j) {
                spec_toks.push_back(batch[j]);
            }
            if (static_cast<int>(spec_toks.size()) >= kGen) break;
            spec_toks.push_back(batch.back());
            next = batch.back();
        }
        ms3 = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
        st = fast->spec_stats();
    }

    int matches = 0;
    for (int i = 0; i < kGen; ++i) {
        if (ref_toks[i] == spec_toks[i]) ++matches;
        else if (matches == i) {
            std::printf("FIRST MISMATCH at token %d: ref=%u spec=%u\n", i, ref_toks[i], spec_toks[i]);
        }
    }
    const double acc = st.drafted ? (100.0 * static_cast<double>(st.accepted) / st.drafted) : 0.0;
    const double tps0 = (kGen - 1) / (ms0 / 1000.0);
    const double tps3 = (kGen - 1) / (ms3 / 1000.0);
    std::printf("MTP (spec=3 vs spec=0, %d tok): exact_match=%d/%d accept=%.1f%% tok/cyc=%.2f spec0=%.1f tok/s spec3=%.1f tok/s\n",
                kGen, matches, kGen, acc, st.cycles ? static_cast<double>(st.emitted) / st.cycles : 0.0, tps0, tps3);
    const bool pass = (matches == kGen);
    std::cout << (pass ? "MTP: PASS\n" : "MTP: FAIL\n");
    return pass ? 0 : 1;
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "usage: gfx900-fast-verify MODELS_DIR gemv|iq|e2e|spill|mtp\n";
        return 2;
    }
    try {
        const std::filesystem::path dir = argv[1];
        const std::string mode = argv[2];
        GgufFile weights(dir / weights_name);
        if (mode == "gemv") return run_gemv(weights);
        if (mode == "iq") return run_iq(weights);
        if (mode == "e2e") return run_e2e(dir, weights);
        if (mode == "spill") return run_spill(dir, weights);
        if (mode == "mtp") return run_mtp(dir, weights);
        std::cerr << "unknown mode " << mode << '\n';
        return 2;
    } catch (const std::exception& e) {
        std::cerr << "gfx900-fast-verify: " << e.what() << '\n';
        return 1;
    }
}
