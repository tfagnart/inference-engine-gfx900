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
quantized to Q8_K by the pinned CPU library. Build from the project root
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

All 36,864 output values passed `5e-6 + 2e-6 * abs(cpu)` on `gfx900`.
For each tensor, the oracle used experts 0, 7 and 255 with a zero
activation and three signed deterministic inputs. The error columns
give the largest max and RMS across the three experts. Resident timings
average queued launches with a final synchronization and exclude copies.

| Tensor | Width × rows | Max | RMS | Resident (µs) |
|---|---:|---:|---:|---:|
| `blk.8.ffn_down_exps.weight` | 512 × 2048 | `1.19e-7` | `1.17e-8` | 62.22–65.03 |
| `blk.13.ffn_gate_exps.weight` | 2048 × 512 | `4.77e-7` | `5.24e-8` | 35.32–35.34 |
| `blk.13.ffn_up_exps.weight` | 2048 × 512 | `4.77e-7` | `5.87e-8` | 35.35–35.45 |

Raw log: `build/hip-iq3-check.sy6RN1O3/parity.tsv`.

[mmvq]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/ggml/src/ggml-cuda/mmvq.cu
