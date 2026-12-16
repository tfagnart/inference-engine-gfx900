# CPU reference for Qwen4

This standalone development tool uses llama.cpp to produce comparison fixtures
for literal text prompts. It is built separately from the inference engine.

## Build and run on Debian

Use the headers and shared libraries from the same llama.cpp build. The target
checkout is `ad4b0a3092d6ceec471ec6c973adbba817380351`. The version check below
guards against an older binary in `build/bin`; the tool prints the library's
`llama_version()` and the checked source revision. An ad hoc build without
`LLAMA_REFERENCE_REVISION` prints `unknown` for the revision.

From the project directory on the development machine, stream the source to a
scratch directory on Debian. Both model shards must already be in the model
directory with their standard filenames. The link line includes
`libggml-base.so` for the ggml tensor reads. On the 32 GiB host, run the CPU
reference with Strata stopped. The command prints the compact fixture and
leaves the full TSV and diagnostic log in the reported scratch directory.

```sh
ssh -o BatchMode=yes -o StrictHostKeyChecking=yes -o ConnectTimeout=5 \
    -o ClearAllForwardings=yes tomf@debian '
    set -eu
    project="$HOME/Projects/inference-engine-gfx900"
    mkdir -p "$project/build"
    scratch=$(mktemp -d "$project/build/reference.XXXXXXXX")
    cd "$scratch"
    cat > reference.cpp
    llama="$HOME/llama.cpp"
    model="$project/models/Qwen4-35B-A3B-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf"
    export GGML_DISABLE_VULKAN=1
    revision=$(git -C "$llama" rev-parse HEAD)
    if [ "$revision" != ad4b0a3092d6ceec471ec6c973adbba817380351 ]; then
        echo "Unexpected llama.cpp revision: $revision" >&2
        exit 1
    fi
    "$llama/build/bin/llama-cli" --version 2>&1 |
        grep -F "commit $(git -C "$llama" rev-parse --short=9 HEAD))"
    c++ -std=c++17 -O2 -Wall -Wextra -Werror \
        -I"$llama/include" -I"$llama/ggml/include" \
        -DLLAMA_REFERENCE_REVISION=\""$revision"\" \
        reference.cpp "$llama/build/bin/libllama.so" "$llama/build/bin/libggml-base.so" \
        -Wl,-rpath,"$llama/build/bin" -o qwen4-reference
    LC_ALL=C
    export LC_ALL
    TIMEFORMAT="elapsed_seconds=%3R"
    { time ./qwen4-reference "$model" 3 --all-logits > reference.tsv 2> reference.log; } 2> reference.time
    grep -v "^logit[[:space:]]" reference.tsv
    cat reference.time
    echo "Scratch directory: $scratch"
' < tools/reference/reference.cpp
```

Usage: `qwen4-reference FIRST_SHARD.gguf [STEPS [MODE]]`.
Modes: `--all-logits`, `--embeddings`, `--layer0`, `--layer1`,
`--layer1-serial`, `--layer2`, `--layer2-serial`, `--layer3-serial`,
`--layer3-short-serial`, `--trunk-serial`, `--head-serial`,
`--layer2-unpacked-serial`, `--layer3-unpacked-serial`,
`--layer3-short-unpacked-serial`, `--trunk-unpacked-serial`,
`--head-unpacked-serial`.
The default is one greedy step; `STEPS` accepts 1–32. The tool uses one sequence,
six CPU threads, a 256-token context, mmap, and lazy PLE. It makes no warm-up
request and does not use MTP or speculative decoding. `GGML_DISABLE_VULKAN=1`
also prevents the installed Vulkan-enabled ggml from registering that backend.

## Output

UTF-8 TSV on stdout, llama.cpp diagnostics on stderr. A successful result ends
with a `stop` row. Use the same GGUF files and prompt IDs for numeric
comparisons; compare logits with a tolerance across CPU/kernel builds.
The default prompt is `The capital of France is`.

| Row | Fields after row name |
| --- | --- |
| `schema` | `qwen4-reference-v1` |
| `llama_version`, `llama_revision` | One value each |
| `prompt` | Literal input prompt, without a trailing newline |
| `vocab_size`, `steps_requested` | One integer each |
| `prompt_ids` | One token ID per field, in prompt order |
| `top_logit` | Token ID, raw logit; eight rows ordered by descending logit, then ascending ID |
| `logit` | Token ID, raw logit; with `--all-logits`, one row per vocabulary ID in ascending order |
| `greedy` | One-based generation step, selected token ID, raw logit |
| `stop` | `eog` if the last selected token is end-of-generation (the token is included), otherwise `limit` |

With `--embeddings`, the scheduler callback captures two tensors from
the first decode of the [pinned Qwen4 graph][graph]. Their values and row IDs
appear after `prompt_ids`:

| Row | Fields after row name |
| --- | --- |
| `token_embedding` | Flat index, `model.input_embed` value (float32) |
| `ngram_row` | Flat index, PLE `GET_ROWS` row ID from the index tensor (`src[1]`, int32) |
| `ngram_embedding` | Flat index, PLE `GET_ROWS` result value (float32) |

Indices ascend from 0 within each family, with values grouped by token. PLE
rows are in head order, and each row's 128 float values are contiguous. The
unnamed PLE gather is identified by its Q8_0 source, 128 columns and 16 row
indices per prompt token.

Tokenization uses the GGUF vocabulary and its model-defined special-token
insertion, with special-token parsing off. There is no chat template. The
prompt logits come from its final input position, before any generated token
is fed back. Greedy selection takes the maximum raw logit over the entire
vocabulary, choosing the smallest ID on a tie. Decimal logits have enough
digits to round-trip float32; negative infinity is written as `-inf`.

## Upstream cross-check

[`llama-debug --save-logits`][debug] can export prompt IDs and the raw final
position's logits without this tool. Run the following in a scratch directory
on Debian, with `llama` and `model` set as above. It writes `*-tokens.bin` and
`*.bin` in `upstream/` as native-endian int32 token IDs and float32 logits,
respectively, plus text copies. The reference combines this measurement and
greedy continuation in the same model context.

```sh
GGML_DISABLE_VULKAN=1 "$llama/build/bin/llama-debug" \
    -m "$model" -p 'The capital of France is' -c 256 -b 5 -ub 5 -t 6 -tb 6 \
    --device none -ngl 0 -nkvo --no-op-offload --fit off --no-warmup \
    --load-mode mmap --lazy-mode on --save-logits --logits-output-dir upstream
```

The Debian smoke run with `3 --all-logits` (llama.cpp `1.1.1-dev`, build
`13191`, GCC `14.2.0`) took 9.927 s wall time including model load and TSV
serialization. It produced 248,320 logits and the following IDs:

```text
prompt_ids  760 6511 314 9338 369
greedy IDs  11751 13 561
```

The highest prompt logit was `17.5585594` for token `11751`. A second run
completed all 32 requested greedy steps. The five prompt IDs and all 248,320
final-prompt logits matched upstream `llama-debug` byte for byte after
converting the TSV values back to float32.

For the embedding comparison, run from the reference scratch directory with
`project` and `model` set as above:

```sh
cmake -S "$project" -B "$project/build" -DCMAKE_BUILD_TYPE=Release
cmake --build "$project/build" --target gfx900-check-embeddings
GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 1 --embeddings \
    > embeddings.tsv 2> embeddings.log
"$project/build/gfx900-check-embeddings" "$model" \
    "${model%-00001-of-00002.gguf}-00002-of-00002.gguf" embeddings.tsv
```

On the ISTA shards, all 80 PLE row IDs and all 20,480 float values matched
exactly for the five prompt tokens (10,240 values per embedding family).

`--layer0` captures the first decode's residual streams, mixed inputs,
injection logits, DeltaNet/MoE outputs and routed expert IDs. Use the same
scratch setup:

```sh
cmake -S "$project" -B "$project/build" -DCMAKE_BUILD_TYPE=Release -DGFX900_LLAMA_CPP="$llama"
cmake --build "$project/build" --target gfx900-check-hyper-connection
GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 1 --layer0 \
    > layer0.tsv 2> layer0.log
"$project/build/gfx900-check-hyper-connection" "$model" layer0.tsv
```

The checker feeds the captured DeltaNet and MoE outputs into the engine's
hyper-connections. On the five ISTA prompt tokens, the initial streams,
mixed inputs, injection logits and recombined streams match exactly with
ggml's CPU kernels.

To also execute the entire first layer in the engine, build its CPU
matrix-vector path against `libggml-cpu` and `libggml-base` from the pinned
checkout:

```sh
cmake --build "$project/build" --target gfx900-check-layer0
"$project/build/gfx900-check-layer0" "$model" layer0.tsv
```

The checker starts with an empty recurrent state and processes the five
tokens in order. Only the trace generator uses `libllama` or loads the PLE
shard; the first-layer check maps the first GGUF and reads layer-0 weights.

On the Debian CPU build, the 40 routed expert IDs matched in order. The
maximum absolute errors were `1.07e-6` for the DeltaNet output, `1.19e-7` for
the MoE output, and `4.77e-7` for the complete layer's 40,960 output values.

`--layer1` uses `The capital of France is Paris, and the capital of Italy is Rome.`
to exercise all four PLE convolution taps across 15 prompt tokens. To verify
the PLE injection and the first two layers, use the same scratch setup and CPU
ggml build:

```sh
cmake --build "$project/build" --target gfx900-check-layer1
GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 1 --layer1 \
    > layer1.tsv 2> layer1.log
"$project/build/gfx900-check-layer1" "$model" \
    "${model%-00001-of-00002.gguf}-00002-of-00002.gguf" layer1.tsv
```

The checker compares the isolated PLE, DeltaNet and MoE outputs as well
as the complete two-layer output. The engine executes one token at a time
with persistent sequence state; the reference captures the whole prompt
in one batch. `--layer1-serial` captures the same prompt one token at a time
with unchanged tensor labels, and its TSV can be passed to the same checker.

The two `llama.cpp` traces differ by up to `8.44e-4` (`7.32e-5` RMS) at
the second-layer output: float rounding can shift an activation across a
quantization boundary, changing later values. The integrated check allows
`1e-3` max absolute error and `1e-4` RMS on this fixture. Isolated operations
retain the tighter `5e-6` absolute plus `2e-6` relative tolerance and the
expert IDs must match exactly.

On the Debian CPU build the checker matched all 120 expert IDs. Across
122,880 output values, the maximum absolute error was `7.77e-4` against the
batched trace (`6.76e-5` RMS) and `8.95e-4` against the serial trace
(`3.80e-5` RMS). Release and ASan/UBSan builds gave the same results.

The `--layer2` modes use the same 15-token prompt. They capture
`layer1_out` as input to the third block (`blk.2`), its mixed attention and
FFN inputs, the DeltaNet output and the input to its Q4_K output projection,
the expert IDs and MoE output, and `layer2_out`. Generate the traces with
the same CPU build:

```sh
cmake --build "$project/build" --target gfx900-check-layer2
for mode in layer2 layer2-serial layer2-unpacked-serial; do
    GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 1 "--$mode" \
        > "$mode.tsv" 2> "$mode.log"
done
ngram="${model%-00001-of-00002.gguf}-00002-of-00002.gguf"
"$project/build/gfx900-check-layer2" "$model" "$ngram" layer2-serial.tsv
"$project/build/gfx900-check-layer2" "$model" "$ngram" layer2.tsv --batch
"$project/build/gfx900-check-layer2" "$model" "$ngram" layer2-unpacked-serial.tsv
```

The checker retains `5e-6` absolute plus `2e-6` relative for serial DeltaNet,
the replayed Q4_K projection, MoE, and hyper-connection recombination with
captured sublayer outputs. The 120 routed IDs matched exactly in each
mode. With CPU repacking enabled, the Q4_K replay differs by at most
`1.43e-6` in serial and `2.38e-6` in batch. The unpacked trace exercises
the same projection layout as the engine.

In the repacked oracle alone, the serial and batch traces differ by
`3.94e-3` max and `2.28e-4` RMS at this block's output, and by four
expert IDs in rank order. The batch-only DeltaNet limit is `1.6e-3`.
For repacked traces, the isolated block's max limit is `5e-4`.

| Oracle | Chained max | Chained RMS | Limits (max / RMS) |
| --- | ---: | ---: | ---: |
| Serial, unpacked | `0` | `0` | strict / `1e-6` |
| Serial, repacked | `1.63e-2` | `5.47e-4` | `1.8e-2` / `6.5e-4` |
| Batch, repacked | `1.70e-2` | `5.78e-4` | `1.8e-2` / `6.5e-4` |

For `blk.3`, the serial modes use FP16 caches and disable Flash Attention
to capture the causal selection as positions. The short mode temporarily
overrides the reference indexer's budget to 8, exercising pool exclusion
on the same prompt without changing the model files:

```sh
cmake --build "$project/build" --target gfx900-check-sparse
for mode in layer3-serial layer3-short-serial layer3-unpacked-serial layer3-short-unpacked-serial; do
    GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 1 "--$mode" \
        > "$mode.tsv" 2> "$mode.log"
    "$project/build/gfx900-check-sparse" "$model" "$mode.tsv" \
        "${model%-00001-of-00002.gguf}-00002-of-00002.gguf"
done
```

In the short trace, token index 11 selects positions 0–7 and excludes the
newly completed third pool. Token index 12 adds position 12 as the
incomplete tail. The engine matches the selected positions for all 15
tokens in both modes. The checker feeds captured
inputs into the isolated attention, indexer and MoE, and replays both
hyper-connections with the captured sublayer outputs. It also executes
the complete sparse block on captured residuals. Pass the n-gram shard
to check the four-block chain starting from prompt IDs.

The 120 routed IDs are exact on captured FFN inputs, and recombining
captured sublayer outputs gives the exact residual. The full isolated
block stays within `5e-6` absolute plus `2e-6` relative. The same strict
threshold and a `1e-6` RMS limit apply to the unpacked four-block chain.
Its maximum error is `5.96e-8` at both budgets.
Against the repacked oracle, both budgets give `3.03e-2` max and about
`9.94e-4` RMS for the chain (limits `3.3e-2` and `1.1e-3`).
Exclusion at the native budget is covered separately below.

`--trunk-serial` captures 15 tokens with FP16 caches and Flash Attention
disabled. The comparison checks the residual after `blk.7` and `blk.39`
from prompt IDs, plus `blk.8` and `blk.39` on captured inputs and residuals.
The same check exercises the last sparse indexer beyond the native
budget by repeating captured input rows through token 2,053. This last
case checks pool exclusion and the tail; it does not use a long
`llama.cpp` trace.

The `--*-unpacked-serial` variants set
`llama_model_params.use_extra_bufts = false`. They keep the same GGUF,
prompt and cache settings while disabling the x86 CPU weight repacking
that the standalone engine does not use. The TSV marks the selected
configuration in `cpu_repack`.

On Debian, these two `llama.cpp` paths differ by `1.90` max / `0.210`
RMS at `blk.39` on the 15-token prompt. On the five-token prompt they
differ by `0.951` max / `0.172` RMS across the first-step logits, but
produce the same 32 greedy token IDs. These comparisons use identical
weights and show the effect of changing the CPU projection kernels.

```sh
cmake --build "$project/build" --target gfx900-check-trunk
GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 1 --trunk-unpacked-serial \
    > trunk-serial.tsv 2> trunk-serial.log
ngram="${model%-00001-of-00002.gguf}-00002-of-00002.gguf"
"$project/build/gfx900-check-trunk" "$model" "$ngram" trunk-serial.tsv
```

Against the unpacked oracle, both sampled blocks pass the strict
isolated limits (`5e-6` absolute + `2e-6` relative). The 240 ordered
expert IDs match across `blk.8` and `blk.39`; hyper-connection replay
with captured outputs is exact in both blocks. The `blk.39` Q4_K
projection replay is exact, and its complete isolated residual differs
by at most `3.81e-6` after using the pinned softmax and FP16 × FP32 dot.

| Chained residual | Max error | RMS error | Fixture limits (max / RMS) |
| --- | ---: | ---: | ---: |
| `blk.7` | `0.002083` | `0.0002252` | `0.0025` / `0.0003` |
| `blk.39` | `2.7445` | `0.20915` | `2.9` / `0.23` |

These are residual checks on one prompt. Quantization can amplify small
arithmetic differences over many blocks; the residual result alone
does not validate the engine's logits or token choices.

For the output head, `--head-serial` uses the five-token prompt with the
same serial CPU attention path. It records the last prompt residual,
the final hyper-connection output, all first-step logits, and the greedy
token and top-two margin at each requested step:

```sh
cmake --build "$project/build" --target gfx900-check-head
for mode in head-serial head-unpacked-serial; do
    GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 32 "--$mode" \
        > "$mode.tsv" 2> "$mode.log"
    "$project/build/gfx900-check-head" "$model" "$ngram" "$mode.tsv"
done
```

The BF16 mixer and all `248320` Q6_K logits are bit-exact on the
captured residual in both modes. Starting from the five prompt IDs,
the first-step max/RMS errors are `0.7824` / `0.1279` against the
unpacked oracle and `0.8017` / `0.1542` against the repacked oracle
(limits `0.95` / `0.17`). The engine feeds back its own token and
matches all 32 greedy IDs in both modes. This fixture uses token IDs
and does not test the chat template, OCR or other prompts.

## Vision preprocessing

The verifier links `libmtmd` only as an oracle. The engine's
`gfx900-vision` library performs RGB preprocessing without `libmtmd`
or `libllama`:

```sh
cmake --build "$project/build" --target gfx900-vision
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
    -I"$project/src" -isystem "$llama/include" -isystem "$llama/ggml/include" \
    -isystem "$llama/tools/mtmd" -isystem "$llama/common" -isystem "$llama/src" \
    "$project/tools/reference/vision_preprocess.cpp" \
    "$project/build/libgfx900-vision.a" "$project/build/libgfx900-gguf.a" \
    -L"$llama/build/bin" -Wl,-rpath,"$llama/build/bin" -lmtmd -lggml-base \
    -o "$project/build/gfx900-check-vision-image"
for type in Q8_0 BF16; do
    "$project/build/gfx900-check-vision-image" "$project/models/mmproj-Qwen4-35B-A3B-$type.gguf"
done
```

In Release and ASan/UBSan, both projectors match the pinned processor
exactly in dimensions and normalized channels on six inputs. These
cover no resize, half-even alignment, minimum-area upscaling and
maximum-area downscaling. The non-square `452×137` input yields
`448×128`. In a separate Pillow 13 comparison, all RGB channels match
for `80×112`; the pinned processor and Pillow differ by at most one
8-bit value per channel for `452×137`. The pinned processor is the
engine's reference.

## Vision patches and learned positions

Configure with `-DGFX900_LLAMA_CPP="$llama"` to build the patch path
alongside preprocessing in `gfx900-vision`. The reference loads only
the projector and runs `mtmd` on CPU with one thread and flash attention
disabled, stopping the graph at `inp_pos_emb`:

```sh
cmake -S "$project" -B "$project/build" -DCMAKE_BUILD_TYPE=Release -DGFX900_LLAMA_CPP="$llama"
cmake --build "$project/build" --target gfx900-vision
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
    -I"$project/src" -isystem "$llama/include" -isystem "$llama/ggml/include" \
    -isystem "$llama/tools/mtmd" -isystem "$llama/common" -isystem "$llama/src" \
    "$project/tools/reference/vision_patch.cpp" \
    "$project/build/libgfx900-vision.a" "$project/build/libgfx900-gguf.a" \
    -L"$llama/build/bin" -Wl,-rpath,"$llama/build/bin" -lmtmd -lggml -lggml-cpu -lggml-base \
    -o "$project/build/gfx900-check-vision-patch"
for type in Q8_0 BF16; do
    GGML_DISABLE_VULKAN=1 "$project/build/gfx900-check-vision-patch" \
        "$project/models/mmproj-Qwen4-35B-A3B-$type.gguf"
done
```

`GGML_DISABLE_VULKAN=1` keeps the CPU verifier from probing the Vulkan
device at startup; the pinned Vulkan registry otherwise reports a
leak under LeakSanitizer, even though no GPU graph is run.
For the sanitizer run, use a separate Debug build with
`-O1 -fsanitize=address,undefined -fno-omit-frame-pointer -fno-pie`
and link the verifier with `-fsanitize=address,undefined -no-pie`.

The verifier checks every value of `patch_bias` and `inp_pos_emb` at
the same patch index. It tests position addition with both the captured
and engine-generated patches, using `5e-6 + 2e-6 * abs(reference)`.
The 768×768 case exercises the native 48×48 grid without interpolation;
32×1024 interpolates down to two patches on one axis and up to 64 on the
other.
Both projectors store identical F32 bytes for the two patch kernels,
their shared bias, and the learned grid.

On the Debian Ryzen 5600X, all five inputs (`96×96`, `80×112`,
`452×137`, `32×1024`, `768×768`) give zero max and RMS error for all
three comparisons, for both projectors in Release and ASan/UBSan.
Each comparison covers 3,138,048 values per projector across the five
inputs. Misaligned, truncated and overflowing RGB dimensions and a
wrong-sized patch buffer are rejected. Strata stayed active.

## First vision encoder block

Use the same verifier with `--block` to capture `layer_out-0` and its
checkpoints for `96×96`, `80×112`, and `452×137`:

```sh
for type in Q8_0 BF16; do
    GGML_DISABLE_VULKAN=1 "$project/build/gfx900-check-vision-patch" \
        "$project/models/mmproj-Qwen4-35B-A3B-$type.gguf" --block
done
```

The verifier requires exact RoPE position IDs in the four `(y, x, y, x)`
planes. It compares `ln1-0`, both rotated projections, `attn_out-0`,
`ffn_out-0`, and `layer_out-0` using the captured `inp_pos_emb`. The last
comparison starts from the engine's own preprocessed and projected
patches. The floating-point bound is `5e-6 + 2e-6 * abs(reference)`.

On the Debian Ryzen 5600X, all 1,168 position IDs match exactly and the
max and RMS errors are zero at every checkpoint, including the block
chained after patch projection. Each float checkpoint covers 336,384
values across the three inputs. Both Q8_0 and BF16 pass in Release and
ASan/UBSan, along with the patch-only regression.

## Full vision encoder and projection

Run the same cases through all 27 blocks and the final projector:

```sh
for type in Q8_0 BF16; do
    GGML_DISABLE_VULKAN=1 "$project/build/gfx900-check-vision-patch" \
        "$project/models/mmproj-Qwen4-35B-A3B-$type.gguf" --tower
done
```

The verifier compares `layer_out-26` from the captured `inp_pos_emb`.
Starting separately from the captured last residual, it compares
`norm_b-27` and the projected rows. The last check starts at RGB8 and
compares the final 2,048-wide rows returned by `mtmd`. All comparisons
use `5e-6 + 2e-6 * abs(reference)`.

The Debian Release and ASan/UBSan runs give zero maximum and RMS error
at `layer_out-26`, `norm_b-27`, and the final rows, for both projectors.
The three cases emit 9, 8, and 56 rows, for 149,504 output values per
projector. The patch-only and first-block checks also pass.

## Decoder IM-RoPE

The verifier builds a one-thread ggml graph for RMS normalization,
learned gain, and `ggml_rope_multi` in IM-RoPE mode. It uses the real
`blk.3` gains at widths 128 and 256 without reading any expert weights.
`model`, `project`, and `llama` use the paths from the first section:

```sh
test "$(git -C "$llama" rev-parse HEAD)" = ad4b0a3092d6ceec471ec6c973adbba817380351
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror -ffp-contract=off \
    -I"$project/src" -isystem "$llama/ggml/include" \
    "$project/tools/reference/text_rope.cpp" "$project/src/gguf.cpp" \
    -L"$llama/build/bin" -Wl,-rpath,"$llama/build/bin" -lggml-cpu -lggml-base \
    -o "$project/build/gfx900-check-text-rope"
"$project/build/gfx900-check-text-rope" "$model"
```

The input covers four text positions (including position 131,071 and
resumption after an image) and all eight rows of a 2×4 merged image grid.
It requires bit-exact equality between scalar and four-plane text calls,
and `5e-6 + 2e-6 * abs(reference)` for all 9,216 ggml comparisons, including
the normalized channels outside the first 64. Use the same sanitizer
flags as for vision to check the engine and verifier under ASan/UBSan.

On Debian, Release and ASan/UBSan pass with identical results: maximum
error `2.38e-7` at both widths, RMS `2.35e-8` at width 128 and `2.00e-8`
at width 256. All tested scalar positions match bit for bit. Strata stays
active during this isolated check.

## Mixed prompt reference

The CPU oracle uses the same pinned revision, with repacking and flash
attention disabled. It sends `Read this: `, a synthetic `80×112` RGB8 image
and `\nAnswer:` through `mtmd` and `llama.cpp`. Text tokens decode serially;
all eight projected image rows enter one decode batch. Run with Strata
stopped for the full-model capture:

```sh
test "$(git -C "$llama" rev-parse HEAD)" = ad4b0a3092d6ceec471ec6c973adbba817380351
c++ -std=c++20 -O2 -Wall -Wextra -Wpedantic -Werror \
    -I"$llama/include" -I"$llama/ggml/include" -I"$llama/tools/mtmd" \
    "$project/tools/reference/mixed.cpp" -L"$llama/build/bin" \
    -Wl,-rpath,"$llama/build/bin" -lmtmd -lllama -lggml-base -o gfx900-reference-mixed
projector="$project/models/mmproj-Qwen4-35B-A3B-Q8_0.gguf"
GGML_DISABLE_VULKAN=1 ./gfx900-reference-mixed "$model" "$projector" > native.tsv 2> native.log
GGML_DISABLE_VULKAN=1 ./gfx900-reference-mixed "$model" "$projector" --short > short.tsv 2> short.log
GGML_DISABLE_VULKAN=1 ./gfx900-reference-mixed "$model" "$projector" --wide-short > wide-short.tsv 2> wide-short.log
```

In the 17-cell fixture, cells 5–12 hold the image. Cell 13 resumes text
at `[9,9,9,0]`. Each projected row must match the decoder's initial
residual in all four streams. The TSV records `position`, `ple` and
`selected` as per-cell rows, plus projected image rows, `blk.3` attention
input, pre-gate and output, `blk.3` residuals, text `blk.39` residuals,
and the final suffix logits. With budget 8, cell 12 retains cells 0–7
and its own incomplete tail; the native budget retains 0–12. Both
reference runs choose greedy ID `1061`.

The wider `452×137` fixture produces 56 image rows and 65 cells overall.
It exercises pool ranking at budget 8, including pools that straddle the
text/image boundaries:

```sh
cmake --build "$project/build" --target gfx900-check-mixed-sparse
for fixture in native short wide-short; do
    "$project/build/gfx900-check-mixed-sparse" "$model" "$fixture.tsv"
done
```

The checker calls the engine's indexer and attention on captured `blk.3`
inputs. It requires exact cell selections, using the reference selections
for the separate attention replay. The full image's reference projections
use a matrix-matrix kernel, whereas the engine projects each cell
separately. On the first eight image rows, an isolated pinned
`ggml_mul_mat` versus `cpu_matvec` comparison found up to `1.19e-6` and
`6.56e-7` of error in K and V before rotation or caching, respectively.
For each tensor, four values crossed an FP16 rounding boundary.

Release and ASan/UBSan give identical results on Debian:

| Fixture | Pre-gate max / RMS | Projection max / RMS |
| --- | ---: | ---: |
| `native` | `5.59e-5` / `3.50e-7` | `9.24e-7` / `6.24e-8` |
| `short` | `6.21e-5` / `3.71e-7` | `4.17e-7` / `5.78e-8` |
| `wide-short` | `1.33e-4` / `9.79e-7` | `4.39e-4` / `1.50e-5` |

The batched comparison uses fixture-specific max and RMS bounds in
`tests/reference_mixed_sparse.cpp`. The existing isolated serial check
retains its strict tolerance. In the wider fixture, replacing every RoPE
position with the cell index changes 18 selections; rotating only pooled
keys at their last member instead of their first changes four selections.

To feed the image through the engine from RGB8, use the native-budget
fixture and the projector it was captured with:

```sh
cmake --build "$project/build" --target gfx900-check-mixed
ngram="${model%-00001-of-00002.gguf}-00002-of-00002.gguf"
GGML_DISABLE_VULKAN=1 "$project/build/gfx900-check-mixed" "$model" "$ngram" "$projector" native.tsv
```

The checker verifies the exact projected rows and PLE row IDs, then runs
the four-block trunk on the mixed prompt. It also exercises the full
`TextModel` image entry point and compares all final suffix logits and
the greedy ID. Use the same command with a BF16 capture and projector
to verify that path independently.

On Debian, Release and ASan/UBSan give identical results. For each
projector, all 16,384 projected float values and 272 PLE IDs are exact.
The four-block check keeps the strict limit on the five text prefix
cells. The last image row and four text suffix cells use a chained
bound of `0.006` max and `0.0004` RMS. The full suffix logits are
checked at `3.3` max and `0.61` RMS, with greedy ID `1061` exactly
matched for both projectors:

| Projector | `blk.3` max / RMS | Final logits max / RMS |
| --- | ---: | ---: |
| Q8_0 | `0.00399` / `0.000285` | `2.814` / `0.534` |
| BF16 | `0.00465` / `0.000293` | `2.913` / `0.545` |

These are fixture bounds for the serial engine versus the batched-image
oracle. In the oracle alone, enabling weight repacking (`--repacked`)
changes the logits by `3.167` max / `0.550` RMS for Q8_0 and `3.641`
max / `0.709` RMS for BF16, with the same greedy ID. The text-only
five-token regression still matches all 32 greedy IDs in both builds.

For a serial diagnostic, replay the whole-image fixture's exact PLE
indices in each of eight one-row image decodes in the upstream CPU
graph. This avoids changing the PLE history when splitting the image.
The controlled run on Debian (`build/mixed-model-check.AKGaVZ7W/serial-control.cpp`)
reduces the maximum `blk.3` residual error to `4.47e-8` for Q8_0 and
`8.57e-8` for BF16. Final-logit RMS errors are `0.599` and `0.609`,
respectively, with greedy ID `1061` in both cases.

## Qwen4 tokenizer

The standalone BPE tokenizer reads the ISTA vocabulary, merge table
and token types from GGUF. It builds the pinned Unicode splitter from
source and runs independently of the inference libraries. The tracked
fixture stores literal UTF-8 bytes as hex, followed by token IDs from
the pinned `llama-tokenize`:

```sh
cmake --build "$project/build" --target gfx900-check-tokenizer
"$project/build/gfx900-check-tokenizer" "$model" "$project/tests/fixtures/qwen4-tokenizer.tsv"
```

For literal inputs, the reference command is
`GGML_DISABLE_VULKAN=1 "$llama/build/bin/llama-tokenize" -m "$model" --stdin --no-escape --no-parse-special --ids`,
with the decoded bytes on stdin. The control rows omit
`--no-parse-special`. Literal encode/decode must round-trip every byte
in the fixture, including combining marks, whitespace and an embedded
NUL. Explicit controls are looked up separately.

Release and ASan/UBSan on Debian match all 229 IDs in the tracked cases,
and 4,570 IDs after adding 64 generated multilingual cases (seed 211).
Every literal case round-trips exactly. `ldd` shows no dependency on
`libllama`, `libmtmd` or ggml for the tokenizer verifier.

Sources: [Qwen model card][qwen], [Qwen tokenizer notes][tokenizer],
[ggml Qwen4 support][qwen4], and the pinned [llama.cpp C API][api].
Qwen's reference chat tokenizer distinguishes control IDs from literal text;
this GGUF smoke test does not compare the chat encodings.

## Standalone CLI and OCR

Build `gfx900-generate` with the pinned checkout and its CPU ggml libraries:

```sh
cmake -S "$project" -B "$project/build" -DCMAKE_BUILD_TYPE=Release \
    -DGFX900_LLAMA_CPP="$llama"
cmake --build "$project/build" --target gfx900-generate
cli="$project/build/gfx900-generate"
"$cli" --models "$project/models" --tokens 24 -- \
    'Réponds en un mot : quelle est la capitale de la France ?'
```

The CLI runs a single greedy turn with reasoning off. User text is literal,
including strings that spell control tokens. An optional PNG or JPEG is
inserted before it. The CLI writes decoded text to stdout and prints timings
on stderr. `image_ms` includes the projector and image load and the vision
tower; `prefill_ms` includes all decoder input cells and the first logits.
The first token is chosen from those logits. `decode_steps` counts subsequent
forward passes, including the pass that produces the stop token when present.
The real GGUF's five end-of-generation IDs are `248044`, `248046`, `248063`,
`248064` and `248065`. The executable links ggml CPU/base without `libllama`
or `libmtmd`.

Run OCR with Strata paused after its slot goes idle; restore its observed
preset afterward. Use Pillow 13.0.0 and `JetBrainsMonoNerdFont-Regular.ttf`
(SHA-256 `1c680e8cde9fcf8b88a5605ce8d1fb94dd3fb15841f7ca7bf4c55664855e5611`)
to reproduce the images:

```sh
font=/path/to/JetBrainsMonoNerdFont-Regular.ttf
scratch=$(mktemp -d "$project/build/ocr.XXXXXXXX")
python3 "$project/tools/reference/ocr_fixtures.py" "$scratch/fixtures" "$font"
prompt="Transcris uniquement le texte visible. Respecte les majuscules, les accents et les sauts de ligne. N’ajoute rien d’autre."
for type in Q8_0 BF16; do
    mkdir "$scratch/$type"
    for name in reference receipt light-print; do
        "$cli" --models "$project/models" --tokens 64 \
            --image "$scratch/fixtures/$name.png" \
            --projector "$project/models/mmproj-Qwen4-35B-A3B-$type.gguf" -- "$prompt" \
            >"$scratch/$type/$name.txt" 2>"$scratch/$type/$name.time"
    done
done
python3 "$project/tools/reference/ocr_score.py" "$scratch/fixtures/expected.json" \
    "$scratch/Q8_0" "$scratch/BF16"
```

Character error rate (CER) is Levenshtein edits divided by ground-truth
characters after NFC and line-ending normalization and removal of one
terminal newline. Internal whitespace is significant. The aggregate divides
total edits by total reference characters.

On the Ryzen 5 5600X, the text smoke test produced `Paris`. Q8_0 and
BF16 returned byte-identical text across the three OCR cases, with zero
edits out of 108 reference characters. The ASan/UBSan Q8_0 run on
`reference.png` matched the Release output byte for byte.

| Fixture | Image rows | Q8_0 vision / prefill / decode (s) | BF16 vision / prefill / decode (s) |
|---|---:|---:|---:|
| `reference` | 70 | 2.89 / 24.59 / 3.28 | 3.66 / 22.35 / 3.11 |
| `receipt` | 70 | 2.63 / 22.88 / 6.24 | 3.36 / 22.38 / 6.11 |
| `light-print` | 60 | 2.22 / 20.78 / 4.61 | 2.89 / 20.62 / 4.50 |

These are single CPU runs per fixture and projector, with 58 text tokens
and 16, 31 and 23 decode steps respectively. They measure three synthetic
images, so equal CER here does not establish general OCR equivalence.

[qwen]: https://huggingface.co/Qwen/Qwen4-35B-A3B
[tokenizer]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md
[qwen4]: https://github.com/ggml-org/llama.cpp/pull/33626
[api]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/include/llama.h
[debug]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/examples/debug/debug.cpp
[graph]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/src/models/qwen4exp.cpp
