# Vega 56 reference measurements

Use the [pinned `llama.cpp` revision](README.md#build-and-run-on-debian)
for both builds. The Vulkan build uses RADV; the HIP build targets
`gfx900` with the ROCm SDK that includes Vega bitcode and rocBLAS kernels.
Run on Debian after Strata's slot goes idle. Pause Strata for the measurements
and restore the observed `GSQ-RCO-IQ3_XXS 128K` service afterward.

## Vision

`vega_vision.cpp` loads the text vocabulary and metadata in `vocab_only`
mode. It preprocesses one PNG and then times three independent
`mtmd_encode_chunk` calls on the same input in the same context.
The times include the tower, projection, and transfer back to the host.
Model load, PNG decode, image preprocessing and text decoding are outside
the timed region. The first call includes initial graph allocation and
kernel setup; the subsequent calls reuse the initialized backend. Both
backends use six CPU threads and flash attention off.

```sh
project="$HOME/Projects/inference-engine-gfx900"
llama="$HOME/llama.cpp"
hip="$project/build/pinned-hip.tmxy6JT1"
sdk="$HOME/strata-amd/terminal/.venv/lib/python3.13/site-packages/_rocm_sdk_devel"
weights="$project/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
projector="$project/models/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
image="$project/build/ocr-fixtures.AYn1v4y4/reference.png"
test "$(git -C "$llama" rev-parse HEAD)" = ad4b0a3092d6ceec471ec6c973adbba817380351

build_vision() {
    bin=$1
    c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
        -I"$llama/include" -I"$llama/ggml/include" -I"$llama/tools/mtmd" \
        "$project/tools/reference/vega_vision.cpp" \
        -L"$bin" -Wl,-rpath,"$bin" -Wl,-rpath-link,"$sdk/lib" \
        -lmtmd -lllama -lggml -lggml-base -o "$2"
}

build_vision "$hip/bin" ./hip-vision
build_vision "$llama/build/bin" ./vulkan-vision
LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./hip-vision "$weights" "$projector" "$image" ROCm0
env -u GGML_DISABLE_VULKAN ./vulkan-vision "$weights" "$projector" "$image" Vulkan0
```

For `reference.png` regeneration and its transcription, see
[Standalone CLI and OCR](README.md#standalone-cli-and-ocr).

On the RX Vega 56 (`gfx900:xnack-`, 8,176 MiB VRAM), both backends
encoded 70 rows with finite outputs. Mesa/RADV was 25.0.7. These timings
are for pinned `mtmd`, separate from the standalone CPU OCR numbers:

| Backend | First encode (ms) | Same image again (ms) |
|---|---:|---:|
| HIP (`ROCm0`) | 220.18 | 105.48, 72.12 |
| Vulkan (`Vulkan0`) | 293.25 | 95.14, 95.05 |

## Text: matched HIP and Vulkan

Use the same weights and run the pinned `llama-bench` with each `bin`
and its environment as above. Request advisory eviction of both model
shards with `posix_fadvise(POSIX_FADV_DONTNEED)` before each process.
The first sample follows model load with warm-up disabled; later samples
reuse the process but reset the inference state. The rates exclude load time.

```sh
"$bin/llama-bench" -m "$weights" -ngl 16 -t 6 -fa off -lm mmap -lzm on \
    --repack 0 -b 128 -ub 128 --no-warmup -r 3 -o json -p 128 -n 0
"$bin/llama-bench" -m "$weights" -ngl 16 -t 6 -fa off -lm mmap -lzm on \
    --repack 0 -b 128 -ub 128 --no-warmup -r 3 -o json -p 0 -n 32
```

| Backend | Prefill, 128 tokens (tok/s) | Decode, 32 steps (tok/s) |
|---|---:|---:|
| HIP | 118.81, 142.18, 163.08 | 17.17, 18.62, 18.80 |
| Vulkan | 88.80, 108.83, 118.90 | 14.58, 15.09, 15.20 |

`llama-bench` uses synthetic token IDs; its decode test starts at an empty
context. Strata's restored 131,072-context, one-slot runtime serves a
different workload via `/v1/chat/completions`. On three 193-token requests
with zero cached prompt tokens and 32 completion tokens, the server's own
counters reported **62.6, 63.3, 63.8 tok/s prefill** and **36.7, 51.0, 53.4
tok/s decode**. Speculative decoding was active (16/26, 18/26 and 17/24
drafts accepted). The endpoint attributed all completions to reasoning
despite the request's top-level `enable_thinking: false`; these are preset
baseline timings, not matched non-reasoning response timings. Strata had
images disabled. Its results are not directly comparable to `llama-bench`.

### Strata with reasoning off

Run this baseline on Debian with the same preset running and its slot idle:

```sh
scratch=$(mktemp -d "$project/build/strata-vega.XXXXXXXX")
python3 "$project/tools/reference/strata_baseline.py" "$scratch" | tee "$scratch/timings.log"
```

Strata AMD `22e949f14`, context 131,072, one slot, images disabled. The
preset used `qwen4_mtp_mode: auto`, `qwen4_mtp_spec: 3`, and `drafting: off`
(separate from MTP). With `reasoning_effort: "off"`, each request had 194
uncached prompt tokens, 32 generated tokens, visible output and zero
reasoning tokens.

| Trial | Prefill (tok/s) | Decode (tok/s) | Drafts accepted | First visible text (s) |
|---|---:|---:|---:|---:|
| 1 | 63.4 | 37.5 | 10/23 | 3.094 |
| 2 | 65.5 | 40.0 | 9/22 | 2.993 |
| 3 | 64.8 | 40.7 | 10/26 | 3.025 |

Raw API requests, SSE chunks, and timings: `build/strata-vega.JZeYYwaO/`.

## Isolated matrix multiplication

`vega_matmul.cpp` compares pinned CPU and actual GPU `ggml_mul_mat`
on 13 GGUF text tensors (one expert slice where applicable, one and 16
activation rows) and three real Q8_0 projector tensors (56 activation
rows). It reports max, RMS, relative RMS and the count outside
`5e-6 + 2e-6 * abs(cpu)`. Times cover synchronized compute on resident
weights and activations, excluding copies: the first execution of each
graph and the mean of ten subsequent executions. CPU uses six threads.

```sh
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
    -I"$project/src" -isystem "$llama/ggml/include" \
    "$project/tools/reference/vega_matmul.cpp" "$project/src/gguf.cpp" \
    -L"$llama/build/bin" -Wl,-rpath,"$llama/build/bin" \
    -lggml -lggml-base -lggml-cpu -o vulkan-matmul
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -DGFX900_HIP \
    -I"$project/src" -isystem "$llama/ggml/include" \
    "$project/tools/reference/vega_matmul.cpp" "$project/src/gguf.cpp" \
    -L"$hip/bin" -Wl,-rpath,"$hip/bin" -Wl,-rpath-link,"$sdk/lib" \
    -lggml-hip -lggml-base -lggml-cpu -o hip-matmul
env -u GGML_DISABLE_VULKAN ./vulkan-matmul "$weights" "$projector"
LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./hip-matmul "$weights" "$projector"
```

| Tensor and activation rows | HIP max / RMS | Vulkan max / RMS |
|---|---:|---:|
| F32 router, 1 | `4.77e-7 / 1.89e-7` | `5.96e-7 / 2.01e-7` |
| Q8_0 shared down, 1 | `2.38e-7 / 2.81e-8` | `5.18e-3 / 8.90e-4` |
| IQ3_XXS expert down, 1 | `7.06e-3 / 1.75e-3` | `6.16e-3 / 1.56e-3` |
| IQ3_XXS expert down, 16 | `1.33e-2 / 2.06e-3` | `1.33e-2 / 2.08e-3` |
| Q8_0 vision QKV, 56 | `2.95e-2 / 2.36e-3` | `3.47e-2 / 2.34e-3` |

For IQ3_XXS at batch one, HIP's kernel uses Q8_1 activations
([`mmvq.cu` at the pinned revision][mmvq]); the CPU dot uses Q8_K.
The two backends each missed the isolated limit on over 99% of this
fixture's outputs. The standalone HIP kernel below preserves the pinned
CPU activation quantization.

Raw logs on Debian are under `build/vega-bench.hyRT3nJj/` (HIP and Vulkan
benchmarks), `build/generate-check.jricCL1R/*-matmul.tsv` (isolated ops),
and `build/strata-vega.XmqDi0sD/` (Strata).

## Standalone HIP IQ3_XXS × Q8_K

`hip_iq3_xxs.cpp` uses GGUF IQ3_XXS weights directly and uploads activations
quantized to Q8_K by the pinned CPU library. The checker now requires
bitwise agreement with the Ryzen AVX2/FMA dot product, including for a
37-row slice with three GGUF blocks per row. Build from the project root
with the variables defined above, then pause Strata to run the check:

```sh
"$sdk/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror \
    --offload-arch=gfx900 --rocm-path="$sdk" -x hip \
    -isystem "$llama/ggml/src" -c src/hip_iq3_xxs.hip -o hip_iq3_xxs.o
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -D__HIP_PLATFORM_AMD__ \
    -Isrc -isystem "$llama/ggml/include" -isystem "$sdk/include" \
    tools/reference/hip_iq3_xxs.cpp src/cpu_matvec.cpp src/gguf.cpp hip_iq3_xxs.o \
    -L"$llama/build/bin" -L"$sdk/lib" -Wl,-rpath,"$llama/build/bin:$sdk/lib" \
    -Wl,-rpath-link,"$sdk/lib" -lggml-cpu -lggml-base -lamdhip64 -o hip-iq3-xxs
GGML_DISABLE_VULKAN=1 LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./hip-iq3-xxs "$weights"
```

The original GPU kernel followed ggml's generic block-sum order. All
36,864 output values passed `5e-6 + 2e-6 * abs(cpu)` on `gfx900`, but
the end-to-end text test exceeded the existing max logit bound (`1.25442`
vs `0.95`) and diverged at greedy token 6 (`9338` vs `9564`). This is why
the integrated kernel follows the pinned Ryzen AVX2/FMA order.

The original isolated results below used experts 0, 7 and 255 with a zero
activation and three signed deterministic inputs per tensor. The error
columns give the largest max and RMS across the three experts. Resident
timings average queued launches with a final synchronization and exclude copies.

| Tensor | Width × rows | Max | RMS | Resident (µs) |
|---|---:|---:|---:|---:|
| `blk.8.ffn_down_exps.weight` | 512 × 2048 | `1.19e-7` | `1.17e-8` | 62.22–65.03 |
| `blk.13.ffn_gate_exps.weight` | 2048 × 512 | `4.77e-7` | `5.24e-8` | 35.32–35.34 |
| `blk.13.ffn_up_exps.weight` | 2048 × 512 | `4.77e-7` | `5.87e-8` | 35.35–35.45 |

Original raw logs: `build/hip-iq3-check.sy6RN1O3/parity.tsv` (isolated)
and `build/hip-engine.0ROgdnfi/hip-head.log` (chained).

With the AVX2/FMA order, all **37,012** values are bitwise identical to
the pinned CPU, including the 37-row slice. Resident down projections
take 14.21–14.40 µs, gate 36.20–36.24 µs and up 36.19–36.25 µs.
Raw log: `build/hip-engine.StqGqzMY/parity.tsv`.

## Standalone decoder with HIP experts

These results were measured at `a07a368`, when `--hip` accelerated the
routed IQ3_XXS projections and vision ran on CPU. Build both variants
from that revision on Debian to reproduce the measurements. Use the
same oracle inputs for the CPU and HIP checks, with Strata paused as above.

```bash
scratch=$(mktemp -d "$project/build/hip-engine.XXXXXXXX")
export GGML_DISABLE_VULKAN=1
export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
ngram="${weights%-00001-of-00002.gguf}-00002-of-00002.gguf"
bf16="$project/models/mmproj-Qwen4-35B-A3B-BF16.gguf"
head_ref="$project/build/trunk-check.VzRv6onA/head-serial.tsv"
mixed_q8="$project/build/mixed-reference.BUEkANXw/native.tsv"
mixed_bf16="$project/build/mixed-model-check.AKGaVZ7W/bf16.tsv"

for mode in cpu hip; do
    cmake_flags=()
    run_flags=()
    if [[ $mode == hip ]]; then
        cmake_flags=(-DGFX900_ROCM_SDK="$sdk")
        run_flags=(--hip)
    fi
    bin="$scratch/$mode"
    cmake -S "$project" -B "$bin" -DCMAKE_BUILD_TYPE=Release \
        -DCMAKE_CXX_FLAGS=-Werror -DGFX900_LLAMA_CPP="$llama" "${cmake_flags[@]}"
    cmake --build "$bin" --target gguf-test gfx900-generate gfx900-check-head gfx900-check-mixed
    ctest --test-dir "$bin" --output-on-failure
    "$bin/gfx900-check-head" "$weights" "$ngram" "$head_ref" "${run_flags[@]}"
    "$bin/gfx900-check-mixed" "$weights" "$ngram" "$projector" "$mixed_q8" "${run_flags[@]}"
    "$bin/gfx900-check-mixed" "$weights" "$ngram" "$bf16" "$mixed_bf16" "${run_flags[@]}"
done
```

For OCR, run the [same three fixtures and same prompt](README.md#standalone-cli-and-ocr)
with both projectors, adding `--hip` for the HIP run. Compare the output files
with `cmp` and score both projectors with `ocr_score.py`.

The CPU and HIP oracle checks emitted identical logs. The five-token
text prompt has max/RMS logit error `0.782427 / 0.127865` versus the
pinned series and reproduces all 32 greedy IDs. The mixed fixtures
reproduce all 272 PLE IDs, all 16,384 vision values, and greedy ID `1061`
for each projector. The mixed final-logit errors versus the batched
oracle are `2.81387 / 0.534125` (Q8_0) and `2.91341 / 0.545428` (BF16).

The CLI reports 10 tensors and 1,027,604,480 bytes (980 MiB) in VRAM.
All six OCR output files match the earlier CPU run byte for byte.
Both projectors transcribe all 108 characters without edits. The vision
phase below runs on CPU and includes projector load, preprocessing, the
tower and projection:

| Fixture | Image rows | Q8_0 (ms) | BF16 (ms) |
|---|---:|---:|---:|
| `reference.png` | 70 | 2744.4 | 3368.8 |
| `receipt.png` | 70 | 2684.2 | 3348.0 |
| `light-print.png` | 60 | 2311.9 | 2932.4 |

Measure text with the following literal prompt, alternating CPU-first and
HIP-first pairs. Each trial is a fresh process. `prefill_ms` includes the
first token's logits; `decode_ms` covers 32 subsequent steps when all 33
tokens are emitted. These phase timings exclude model load and weight upload.

```bash
sentence='La carte graphique traite des vecteurs pendant que le processeur prépare les prochaines étapes. '
printf -v prompt '%s' "$sentence" "$sentence" "$sentence" "$sentence" \
    "$sentence" "$sentence" "$sentence" "$sentence" \
    "Écris une nouvelle d'au moins deux cents mots à partir de cette situation."
TIMEFORMAT='elapsed_s=%3R'
for trial in 1 2 3; do
    order=(cpu hip)
    if [[ $trial == 2 ]]; then order=(hip cpu); fi
    for mode in "${order[@]}"; do
        run_flags=()
        if [[ $mode == hip ]]; then run_flags=(--hip); fi
        {
            time "$scratch/$mode/gfx900-generate" "${run_flags[@]}" --models "$project/models" \
                --tokens 33 -- "$prompt" >"$scratch/$mode-$trial.txt"
        } 2>"$scratch/$mode-$trial.time"
    done
    cmp "$scratch/cpu-$trial.txt" "$scratch/hip-$trial.txt"
done
```

All six text runs processed 185 prompt tokens and emitted 33 tokens
(32 decode steps). CPU and HIP output matched byte for byte in all
three pairs. Rates are tokens/s; the median is across the three trials.

| Backend | Prefill 1 / 2 / 3 | Median prefill | Decode 1 / 2 / 3 | Median decode |
|---|---:|---:|---:|---:|
| Standalone CPU | 4.899 / 5.499 / 5.667 | 5.499 | 4.751 / 4.865 / 4.889 | 4.865 |
| Standalone HIP experts | 5.758 / 5.627 / 5.676 | 5.676 | 5.072 / 4.793 / 5.075 | 5.072 |

Offloading the ten tensors improved median prefill by 3.2% and median
decode by 4.3%. The differences varied by pair, and HIP decode was
slower in trial 2. These serial CLI rates use a different workload from
the pinned HIP/Vulkan benchmarks and the Strata serving runs above.

Raw logs on Debian: `build/hip-engine.StqGqzMY/` contains
`{cpu,hip}-{1,2,3}.{time,txt}`, the head and mixed oracle logs,
`{Q8_0,BF16}/` OCR outputs and timings, `ocr.tsv`, and `restored.log`.
The original Strata ISTA 128K runtime was verified after the runs.

### Text profile before CPU expert parallelism

At `7b9445c`, one instrumented `--hip` run used the same 185 prompt
tokens and 32 decode steps as above. Debian's unprivileged `perf` was
unavailable (`perf_event_paranoid=3`). The probe relinks the existing
Release objects with GNU ld `--wrap` and times calls to `cpu_matvec`,
`HipExperts::matvec`, `Ngram::gather` and `TextModel::step` with
`steady_clock`. The first step that produces logits belongs to prefill.

| Work on the standalone HIP path | Prefill | Decode |
|---|---:|---:|
| Routed experts on CPU | 16.87 s (49%) | 2.91 s (43%) |
| Other CPU matvecs, excluding routing, shared experts and head | 12.10 s (35%) | 2.11 s (31%) |
| HIP expert calls, including transfers | 1.12 s (3.3%) | 0.19 s (2.8%) |
| Q6_K output head | 0.03 s | 0.59 s |
| On-demand n-gram gather | 0.16 s | 0.12 s |
| Whole step time | 34.28 s | 6.82 s |

`IQ3_S` accounts for 11.82 s of the CPU routed prefill time. Both
instrumented builds produce identical input IDs and generated text.
These are diagnostic timings from one run per backend; the CPU run
followed HIP and its n-gram cache was warmer. Raw probe source, token
IDs, timings and restoration log: `build/profile-text.BCbsmVQa/` on
Debian.

### Six CPU threads for routed experts

OpenMP evaluates the eight routed experts concurrently in blocks whose
expert projections all run on CPU, then combines their outputs in the
original order. Blocks using GPU scratch remain serial. On both CPU and
HIP builds, the old revision, `OMP_NUM_THREADS=1`, and
`OMP_NUM_THREADS=6` gave identical expert IDs and 245,760 identical
F32 values across 40 blocks and three inputs per block. In-place outputs
also matched. The text head and Q8_0/BF16 mixed verifier logs are
byte-identical to the previous run.

On the 185/32-token workload above, compare `7b9445c` and this build
with `OMP_NUM_THREADS=6`, both using `--hip`. Three fresh-process pairs
alternated starting order and gave byte-identical text output.

| Backend | Prefill 1 / 2 / 3 (tok/s) | Median | Decode 1 / 2 / 3 (tok/s) | Median |
|---|---:|---:|---:|---:|
| Old standalone HIP | 5.768 / 5.744 / 5.771 | 5.768 | 5.076 / 5.055 / 5.064 | 5.064 |
| Standalone HIP + CPU experts in parallel | 8.356 / 8.321 / 8.355 | 8.355 | 6.930 / 6.884 / 6.949 | 6.930 |

Median speedups are **1.45× prefill** and **1.37× decode**. For a
matched-input throughput comparison, the pinned HIP and Vulkan builds
replay the exact 185 prompt and 32 decode input IDs in `hip.tsv`, with
16 GPU layers, six CPU threads, 128-token prefill batches, 4,096 context,
flash attention and repacking off, mmap/lazy on and MTP off. This uses
the model's own logits with the same forced decode inputs each time.
The pinned GPU argmax matched the replay on 27–29 of 32 steps, so
these are speed comparisons; the serial CPU trace remains the
numerical oracle.

| Pinned backend | Prefill (tok/s), three passes | Decode (tok/s), three passes |
|---|---:|---:|
| HIP | 102.609 / 118.433 / 117.252 | 17.814 / 18.522 / 18.662 |
| Vulkan | 73.658 / 76.033 / 75.478 | 14.269 / 14.639 / 14.976 |

Raw isolated and paired logs: `build/hip-engine.zw1lameS/` on Debian.
The pinned replay source and logs are `pinned.cpp` and
`pinned-{ROCm0,Vulkan0}.{tsv,log}` in `build/profile-text.BCbsmVQa/`.
The original Strata service was verified after the window.

### Text profile after CPU expert parallelism

The `84588b7` HIP build was replayed with six CPU threads on the same
185/32-token workload. The standalone probe relinks the Release objects
with GNU ld `--wrap`; it times the complete MoE layer so parallel calls
are counted once in wall time. The prompt and decode input IDs and the
generated text matched the earlier trace byte for byte.

| Work on the standalone HIP path | Prefill | Decode |
|---|---:|---:|
| CPU matvecs outside MoE and the output head | 13.445 s (50.7%) | 2.133 s (43.7%) |
| MoE, including routing, shared experts and HIP | 9.963 s | 1.415 s |
| HIP expert calls (included in the MoE row) | 1.121 s | 0.195 s |
| Q6_K output head | 0.385 s | 0.594 s |
| On-demand n-gram gather | 0.245 s | 0.120 s |
| Whole step time | 26.525 s | 4.881 s |

Two warm replays measured all 17,360 HIP projections. The first saw
314 ms for 28.4 MB of host-to-device activations, 22 ms to enqueue the
kernels, and 967 ms to wait and copy 78.2 MB back. On the second replay,
HIP events measured 870 ms of kernel time, and the full wall time rose
from 26.93 to 27.24 s with instrumentation. Time blocked in the
device-to-host call includes waiting for the kernel, so it cannot be
attributed entirely to PCIe. The event run isn't a throughput baseline.

The selected expert IDs also bound how much input reuse is possible.
Grouping 4, 8 and 32 prompt positions by layer and expert would touch
34.1%, 48.0% and 73.0% fewer distinct CPU expert bytes than touching
each selected expert once per token. This is a calculation from the
routing trace, not a measured bandwidth or throughput gain.

On Debian, `build/profile-text.yoGJ8tJq/` holds `routed-profile.cpp`,
`hip-copies.cpp`, and `hip.tsv`. The instrumented commands were run
with `OMP_NUM_THREADS=6`, `GGML_DISABLE_VULKAN=1` and `--hip --tokens 33`.
The copy probe adds `--wrap=hipMemcpy` and wraps the kernel launch;
its event replay sets `GFX900_PROFILE_GPU_EVENTS=1`. Copy timings and
the verified Strata restoration are in `build/openai.h4kIFOiT/`.

### Standalone OpenAI-compatible text endpoint

The CPU and HIP Release builds passed the OpenAI Python SDK 3.72.0
tests on Debian: discovery, invalid inputs (including images and the
131,072-token context cap), JSON usage, exact CLI text, concurrent
independent requests, SSE `[DONE]`, and cancellation in prefill and
decode. After disconnect, the worker answered `/v1/models` within
41–158 ms on HIP and 70–129 ms on CPU. The HIP server reported
1,027,604,480 bytes of resident expert weights before listening.
Neither build linked `libllama` or `libmtmd`.

Two requests after server startup replayed the 185-token prompt and
generated 33 tokens with identical text. Server timers count the first
argmax toward prefill and 32 further steps toward decode:

| HIP server run | Prefill (tok/s) | Decode (tok/s) | First text (s) |
|---|---:|---:|---:|
| 1 | 7.816 | 6.532 | 23.674 |
| 2 | 8.415 | 6.945 | 21.990 |

CPU and HIP 32-ID head traces and the HIP Q8_0 and BF16 mixed traces
matched the earlier verification logs byte for byte. The CLI's Q8_0
OCR regression also matched, with 1.694 s for image encoding and
separate text times of 16.036 s prefill and 2.403 s decode.

Logs and SDK test commands: `build/openai.h4kIFOiT/` on Debian
(`openai-128k-{cpu,hip}/` and `run-openai-{check,regression}.sh`).
The original Strata service was verified after the window.

### Dense CPU row parallelism

On the HIP path, the rows of two-dimensional CPU matrices of at least
512 KiB now run on up to six OpenMP threads. Each row still uses the
same pinned ggml dot product and the activation is quantized once.
Routed expert matrices keep the existing expert-level parallelism.

Debian Release builds ran three alternating fresh-process pairs against
`3bff64b`, with the 185-token prompt above, `OMP_NUM_THREADS=6`,
`GGML_DISABLE_VULKAN=1` and `--hip --tokens 33`. An instrumented replay
of each binary warmed the files before the timed runs.

| HIP CLI | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| Before | 8.236 / 8.182 / 8.164 | 6.808 / 6.795 / 6.749 |
| Dense rows | 11.932 / 12.036 / 12.012 | 10.050 / 10.120 / 10.079 |
| Median throughput gain | **46.8%** | **48.3%** |

Both CPU and HIP builds matched all 1,918,543 isolated F32 values
across 522 matrices, including a 3,079-row tail. The HIP replays matched
317,787 trace records, including input and output hashes for projections,
logit hashes and decode IDs. The 32-ID CPU/HIP head and mixed Q8_0/BF16
logs matched prior runs byte for byte. Q8_0 OCR text matched, with
1.699 s for image encoding, 11.214 s for text prefill and 1.629 s for
text decode; these are separate single-run timings.

The original relink produced different text once in an exploratory run.
The same binary and cutoff reproduced the reference text on two later
runs. The discrepant run was not reproduced. A single-pass cutoff
screen favored 512 KiB over 128 KiB and 2 MiB; initializing ggml once
and using pinned HIP staging both remained near the warm baseline.

Logs and commands are in Debian `build/openai.H51RiRTw/`
(`run-dense-validation.sh`, `trace-*.tsv`, `base-*.time`,
`candidate-*.time`) and `build/dense-trace.EMPJRghz/`
(`gfx900-run-dense-sweep.sh`). The original Strata preset was verified
after each window.

### Layer-major text prefill

The CLI and server prefill up to 32 text cells at a time, keeping cell
order within each layer. PLE runs between blocks 0 and 1 and retains its
history across chunks and the CLI's image prefix. The head runs on the
last text cell; the decode loop still advances one token at a time.

Debian Release builds ran three alternating fresh-process pairs against
`448ba68`, with the 185-token prompt, `OMP_NUM_THREADS=6`,
`GGML_DISABLE_VULKAN=1` and `--hip --tokens 33`. Both binaries were
warmed before timing. All generated text matched.

| HIP CLI | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| Before | 11.994 / 12.059 / 12.077 | 10.127 / 10.111 / 10.129 |
| Layer-major | 15.385 / 15.220 / 15.287 | 10.147 / 10.104 / 10.079 |
| Median throughput change | **+26.8%** | **−0.2%** |

Variable-width replay matched all 185 prompt residuals, the final
logits and 32 more residuals and logits bit for bit. Both CPU and HIP
passed in plain text and with a Q8_0 image prefix and a reduced QSA
budget of eight, which exercises sparse selection. The mixed Q8_0
and BF16 regressions and the 32-ID head checks matched prior logs.
Q8_0 OCR text matched, taking 1.697 s for the image, 10.064 s for
text prefill and 1.623 s for text decode.

OpenAI SDK tests passed in both builds, including SSE `[DONE]`,
request isolation and cancellation during prefill. The two 185/32
HIP streaming requests delivered first text at 12.076 and 12.024 s.
Logs and commands are in Debian `build/openai.x8LY17L8/`
(`run-prefill-integration.sh`, `openai-{cpu,hip}/`) and
`build/openai.8FnWGU1M/` (`check-prefill.cpp`, `prefill-{cpu,hip}.log`).
The original Strata preset was verified after both windows.

### CPU expert grouping during prefill

CPU-only blocks process attention in cell order, then evaluate routed FFN
projections grouped by expert ID. Each cell still accumulates the same
top eight in rank order, then adds its shared expert. Blocks with HIP
projections and one-cell batches keep the per-cell path.

Isolated checks across all 40 blocks matched 3,604,480 F32 values
bit for bit per build at batch widths 1, 3, 8 and 32. The 120 single-cell
checks also matched the original expert IDs and 245,760 F32 values per
build. The CPU and HIP 185/32 replay matched every residual and checked
logit bitwise in plain text and after the Q8_0 image prefix with QSA
budget eight.

Three alternating warm fresh-process pairs used the same HIP CLI
command as above, this time against `8cf85a6`. Generated text matched.

| HIP CLI | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| Before | 14.943 / 15.235 / 15.235 | 9.890 / 10.073 / 10.058 |
| CPU expert grouping | 16.155 / 16.232 / 16.090 | 10.095 / 10.075 / 10.031 |
| Median throughput change | **+6.0%** | **+0.2%** |

Q8_0 OCR matched the reference, with 1.704 s for the image, 9.850 s
for text prefill and 1.627 s for text decode. Both builds passed the
OpenAI SDK tests, including SSE cancellation during prefill. The two
185/32 HIP SSE runs reached first text at 11.308 and 11.352 s.

Debian `build/openai.G5AAxqog/` contains `check-moe-prefill.cpp`,
`run-moe-prefill.sh` and `moe-prefill-{cpu,hip}.log`.
`build/openai.6q2EMrRB/` contains the exact and integration runners,
the comparison timings and API logs. The original Strata preset was
verified after each window.

### Resident Q6_K output projection

`--hip` uploads `output.weight` once and runs its Q6_K × Q8_K projection
on Vega. The BF16 hyper-connection mix and pinned Q8_K quantization run
on CPU. CLI and server report 1,444,782,080 resident weight bytes across
11 tensors, including the 417,177,600-byte head (397.852 MiB). A fresh
server request model reused the same resident weights in the checker.

The isolated probe matched 2,234,880 logits bit for bit and measured
a median 9.611 ms on CPU and 2.271 ms on Vega, including quantization,
launch and copies. The integrated head matched all of those logits and
the final prefill and 32 continuation logits in each of the text and
mixed replays. Residuals, greedy IDs, Q8_0 and BF16 checks, and OpenAI
SDK regressions also matched.

Three alternating warm fresh-process pairs used the same HIP CLI
185/32-token workload against `1543725`. Generated text matched.

| HIP CLI | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| CPU head | 16.357 / 16.177 / 16.192 | 10.013 / 10.142 / 10.152 |
| HIP head | 16.244 / 16.284 / 16.224 | 10.847 / 10.992 / 10.843 |
| Median throughput change | **+0.3%** | **+6.9%** |

Q8_0 OCR matched the BF16 CPU reference text: 1.684 s for image
encoding, 9.694 s for text prefill and 1.492 s for text decode.
The two HIP SSE runs reached first text at 11.322 and 11.203 s.

On the forced-input diagnostic, the HIP target took 91.529 ms per
single-cell call and 162.265 ms per two-cell call with both logits.
The pinned CPU draft agreed with this target on 21/32 positions. At
that rate, a pair would need to cost less than 151.594 ms **including**
the draft and rollback; the target pair already exceeds that budget.
The pinned draft itself took 23.011 ms median on one thread with the
CPU head. These timings do not measure an integrated speculative decode.

Debian `build/q6-head.rHZ34HlB/results.log` records the isolated probe.
`build/openai.afV021CR/` contains the exact and integration runners,
`q6-head.log`, `pair-cost.log`, `profile-delta.log` and SDK logs. The
original Strata preset was verified after all three windows.

### Parallel DeltaNet heads

The recurrent loop runs DeltaNet's 32 independent heads with up to six
OpenMP threads. A head retains the same state layout and dot/FMA order.
The convolution ring, cell order and dense projections are unchanged.

Debian Release CPU and HIP builds passed `-Werror` and CTest. At
`OMP_NUM_THREADS=1` and `6`, all 983,040 outputs from 16 consecutive
cells in each of the 30 recurrent blocks matched `4d901d1` bit for bit
in both builds. The text and mixed 185/32 replays matched the archived
builds: 80,351,232 bytes per build across both fixtures, including
residuals and every logit checked. CLI text, head/projector fixtures and
OpenAI SDK regressions also matched.

Three alternating warm fresh-process pairs used the same HIP CLI
185/32-token workload against `4d901d1` with `OMP_NUM_THREADS=6`.

| HIP CLI | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| Before | 16.269 / 16.229 / 16.300 | 10.997 / 10.917 / 10.866 |
| Parallel heads | 17.441 / 17.582 / 17.326 | 11.383 / 11.357 / 11.331 |
| Median throughput change | **+7.2%** | **+4.0%** |

Q8_0 OCR matched the BF16 CPU reference text: 1.688 s for image
encoding, 9.398 s for text prefill and 1.440 s for text decode.
HIP SSE reached first text at 10.582 and 10.622 s on the 185/32 workload.
In the diagnostic profile, DeltaNet core time (excluding projections)
went from 1,030 to 278 ms in prefill and from 182 to 67 ms in decode.

Timed HIP replays measured 87.676–88.639 ms for one cell and
154.098–156.131 ms for two cells (medians 88.185 and 155.643 ms over
five runs), with the archived target IDs on every run. Three fresh
processes and the archived CPU build produced identical 78,315,520-byte
F32 dumps at both widths (SHA-256 `684abecf…8b2ca0`). At 21/32
agreement with the pinned CPU draft, whose measured 23.011 ms already
includes the CPU head, the median pair budget is 146.056 ms including
draft and rollback; the measured pair already exceeds it by 9.6 ms, so
speculative decoding remains outside the budget even with free rollback.

Debian `build/openai.dSnCkWHT/` holds the isolated checker, F32 dumps,
replay, CLI and SDK logs, pair runs and `profile-delta.log`. One first
`--pairs` invocation in this window reported a differing greedy ID at
width 2; it was not reproduced in the five runs above (all exact) or in
`run-delta-replay.sh`. The original Strata preset was verified after
each window.

### Mixed-block CPU expert projections

Five routed MoE blocks mix CPU expert formats with uploaded IQ3_XXS
tensors: blocks 8, 10 and 26 run gate/up on CPU and down on Vega;
blocks 13 and 34 run gate/up on Vega and down on CPU. `Moe::step` now
splits their gate/up and down phases and runs CPU projections across
the eight routed experts with up to six OpenMP threads, while HIP calls
remain serial on the caller thread because they share scratch. The
expert arithmetic, SiLU gating, accumulation order and final output
copy are unchanged.

Debian Release CPU and HIP builds passed `-Werror` and CTest. At
`OMP_NUM_THREADS=1` and `6`, 120 `Moe::step` calls across all 40
layers in both builds matched the archived `4d901d1` binaries bit for
bit: identical expert IDs and all 245,760 F32 outputs. Full text and
mixed 185/32 replays matched `4d901d1` bit for bit across 80,351,232
bytes of residuals, head mixes and logits (SHA-256
`25e6a83be2e62e0417aa2144ec9d706a0e5e64e1b460472fbbb724c9929125d5`
for CPU and HIP). Head, Q8_0/BF16 projector and OpenAI SDK regressions
also matched, including cancellation.

Three alternating warm fresh-process pairs against `0ae3011` used the
HIP CLI 185/32-token workload with `OMP_NUM_THREADS=6`.

| HIP CLI | Prefill (tok/s) | Decode (tok/s) |
|---|---:|---:|
| Before (`0ae3011`) | 17.474 / 17.350 / 17.580 | 11.392 / 11.416 / 11.388 |
| Mixed CPU projections parallel | 18.712 / 18.928 / 18.822 | 11.773 / 11.813 / 11.795 |
| Median throughput change | **+7.7%** | **+3.5%** |

Q8_0 OCR matched the BF16 CPU reference text: 1.683 s for image
encoding, 8.836 s for text prefill and 1.397 s for text decode.
HIP SSE reached first text at 9.771 and 9.805 s on the 185/32 workload.

The updated forced HIP pair takes 84.820 ms for one cell and 147.727 ms
for two cells. At 21/32 agreement with the pinned CPU draft, the
break-even budget is 140.484 ms, still 7.243 ms below the pair cost.

Debian `build/openai.LC2NRPTN/` holds both builds, validation logs,
exact dumps and pair runs. The original Strata preset was verified
after each hardware window.

## Standalone Q8_0 vision projections

`hip_q8_vision.cpp` compares native Q8_0 weights and activations against
the pinned CPU `ggml_mul_mat` graph with one thread. The checker quantizes
the input on CPU, checks the CPU graph against an explicit AVX2 reduction,
then compares the Vega output bit for bit. Build and run from the project
root with the variables defined above, pausing Strata for the run:

```sh
"$sdk/lib/llvm/bin/clang++" -std=c++20 -O3 -Wall -Wextra -Wpedantic -Werror \
    --offload-arch=gfx900 --rocm-path="$sdk" -x hip \
    -isystem "$llama/ggml/src" -c src/hip_q8_vision.hip -o hip_q8_vision.o
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -D__HIP_PLATFORM_AMD__ \
    -Isrc -isystem "$llama/ggml/include" -isystem "$llama/ggml/src" -isystem "$sdk/include" \
    tools/reference/hip_q8_vision.cpp src/gguf.cpp hip_q8_vision.o \
    -L"$llama/build/bin" -L"$sdk/lib" -Wl,-rpath,"$llama/build/bin" \
    -Wl,-rpath,"$sdk/lib" -Wl,-rpath-link,"$sdk/lib" \
    -lggml-cpu -lggml-base -lamdhip64 -o hip-q8-vision
GGML_DISABLE_VULKAN=1 LD_LIBRARY_PATH="$sdk/lib:$llama/build/bin${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}" \
    ./hip-q8-vision "$projector"
```

All **4,456,992** outputs match bit for bit (max and RMS both zero).
The check uses five real matrices with batches of 1, 7, 32 and 56,
plus 280 patches for the tower matrices and 70 merged rows for the
projector. A 37-row slice tests the partial wavefront.

| Weight tensor | Batch | CPU graph (ms) | Resident Vega (ms) |
|---|---:|---:|---:|
| `v.blk.0.attn_qkv.weight` | 280 | 21.411 | 5.972 |
| `v.blk.0.attn_out.weight` | 280 | 7.068 | 3.375 |
| `v.blk.0.ffn_up.weight` | 280 | 27.662 | 6.637 |
| `mm.0.weight` | 70 | 28.103 | 12.712 |
| `mm.2.weight` | 70 | 12.966 | 5.806 |

CPU timings average five warm graph runs and include the activation
quantization. Vega timings average 20 warm launches with a final
synchronization; they exclude quantization and copies. The small
37-row slice is slower on Vega (318 µs versus 40 µs). These isolated
results are separate from the full vision phase above.

Raw logs: `build/hip-q8-vision.G5agZsZa/{parity.tsv,restored.log}` on
Debian. The original Strata ISTA 128K runtime was verified afterward.

## Standalone vision with HIP projections

The CLI's `--hip` option also offloads the Q8_0 QKV, attention output,
and FFN up projections in each block, plus `mm.0` and `mm.2`. The
83 vision tensors occupy 327,111,552 bytes (312 MiB) and are released
before the routed text weights are uploaded. BF16 vision runs on CPU.

Build both variants from the current revision, then build the tower
verifier against each version of `libgfx900-vision.a`. This verifier
uses the one-thread pinned `mtmd` CPU graph as its oracle:

```bash
for mode in cpu hip; do
    flags=()
    if [[ $mode == hip ]]; then
        flags=(-L"$sdk/lib" -Wl,-rpath,"$sdk/lib" -Wl,-rpath-link,"$sdk/lib" -lamdhip64)
    fi
    bin="$scratch/$mode"
    c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
        -I"$project/src" -isystem "$llama/include" -isystem "$llama/ggml/include" \
        -isystem "$llama/tools/mtmd" -isystem "$llama/common" -isystem "$llama/src" \
        "$project/tools/reference/vision_patch.cpp" \
        "$bin/libgfx900-vision.a" "$bin/libgfx900-gguf.a" \
        -L"$llama/build/bin" -Wl,-rpath,"$llama/build/bin" -lmtmd -lggml -lggml-cpu -lggml-base \
        "${flags[@]}" -o "$bin/gfx900-check-vision-patch"
done
export GGML_DISABLE_VULKAN=1
export LD_LIBRARY_PATH="$sdk/lib${LD_LIBRARY_PATH:+:$LD_LIBRARY_PATH}"
bf16="$project/models/mmproj-Qwen4-35B-A3B-BF16.gguf"
for weight in "$projector" "$bf16"; do
    "$scratch/cpu/gfx900-check-vision-patch" "$weight" --tower
    "$scratch/hip/gfx900-check-vision-patch" "$weight" --tower --hip
done
```

Use the [same three OCR fixtures and prompt](README.md#standalone-cli-and-ocr)
with both Q8_0 binaries, adding `--hip` to the HIP run. Run the HIP binary
with the BF16 projector as a CPU vision reference. Compare the output
files and score with `ocr_score.py`. At this CLI entry point `image_ms`
includes projector load, image preparation, the tower, projection and
any input or output transfers. `prefill_ms` and `decode_ms` remain
separate text timings.

On the three tower cases, the last block and post-normalization
(336,384 values each) and final projected rows (149,504 values) all
have zero max and RMS error with either projector. The mixed and text
verifiers produce identical logs to the expert-only run above.
A separate check injected a non-finite value into a HIP projection:
the graph aborted, reported the error, and returned exact zeros on a
valid follow-up graph using the same backend.

| Fixture | Image rows | Q8_0 CPU (ms) | Q8_0 HIP (ms) | BF16 CPU (ms) |
|---|---:|---:|---:|---:|
| `reference.png` | 70 | 2626.5 | 1702.8 | 3358.7 |
| `receipt.png` | 70 | 2617.2 | 1703.4 | 3364.2 |
| `light-print.png` | 60 | 2202.6 | 1436.8 | 2849.0 |

These are one CPU/HIP pair per fixture, with the order reversed for
`receipt.png`. Median speedup across the three Q8_0 pairs is **1.54×**
(35% lower image latency). The BF16 timings come from the same
`--hip` CLI with only the text experts on Vega. All nine OCR outputs
match the original CPU transcriptions byte for byte: zero edits
over 108 expected characters for each configuration.

Raw logs: `build/hip-engine.vvjOL7EB/` on Debian contains the tower,
mixed, head and linkage checks, `vision-abort.{cpp,log}`,
`{CPU-Q8_0,Q8_0,BF16}/` output and timing files, `ocr.tsv`, and
`restored.log`. The original Strata ISTA 128K runtime was verified
after the runs.

[mmvq]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/ggml/src/ggml-cuda/mmvq.cu
