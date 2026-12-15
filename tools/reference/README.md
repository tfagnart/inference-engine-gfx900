# CPU reference for Qwen4

This standalone development tool uses llama.cpp to produce a comparison fixture
for one literal text prompt. It is built separately from the inference engine.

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

Usage: `qwen4-reference FIRST_SHARD.gguf [STEPS [--all-logits | --embeddings | --layer0]]`.
The default is one greedy step; `STEPS` accepts 1–32. The tool uses one sequence,
six CPU threads, a 256-token context, mmap, and lazy PLE. It makes no warm-up
request and does not use MTP or speculative decoding. `GGML_DISABLE_VULKAN=1`
also prevents the installed Vulkan-enabled ggml from registering that backend.

## Output

UTF-8 TSV on stdout, llama.cpp diagnostics on stderr. A successful result ends
with a `stop` row. Use the same GGUF files and prompt IDs for numeric
comparisons; compare logits with a tolerance across CPU/kernel builds.

| Row | Fields after row name |
| --- | --- |
| `schema` | `qwen4-reference-v1` |
| `llama_version`, `llama_revision` | One value each |
| `prompt` | Literal `The capital of France is`, no trailing newline in the input |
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
cmake --build "$project/build" --target gfx900-check-hyper-connection
GGML_DISABLE_VULKAN=1 LC_ALL=C ./qwen4-reference "$model" 1 --layer0 \
    > layer0.tsv 2> layer0.log
"$project/build/gfx900-check-hyper-connection" "$model" layer0.tsv
```

The checker feeds the captured DeltaNet and MoE outputs into the engine's
hyper-connections. On the five ISTA prompt tokens, the four initial streams
matched exactly. Maximum absolute error was `4.77e-7` for a mixed input or a
recombined stream and `1.53e-5` for an injection logit. The checker allows
for different float accumulation orders in the CPU Q8_0 matmuls.

To also execute the entire first layer in the engine, build its CPU
matrix-vector path against `libggml-cpu` and `libggml-base` from the pinned
checkout:

```sh
cmake -S "$project" -B "$project/build" -DCMAKE_BUILD_TYPE=Release -DGFX900_LLAMA_CPP="$llama"
cmake --build "$project/build" --target gfx900-check-layer0
"$project/build/gfx900-check-layer0" "$model" layer0.tsv
```

The checker starts with an empty recurrent state and processes the five
tokens in order. Only the trace generator uses `libllama` or loads the PLE
shard; the first-layer check maps the first GGUF and reads layer-0 weights.

On the Debian CPU build, the 40 routed expert IDs matched in order. The
maximum absolute errors were `1.07e-6` for the DeltaNet output, `1.19e-7` for
the MoE output, and `4.77e-7` for the complete layer's 40,960 output values.

Sources: [Qwen model card][qwen], [Qwen tokenizer notes][tokenizer],
[ggml Qwen4 support][qwen4], and the pinned [llama.cpp C API][api].
Qwen's reference chat tokenizer distinguishes control IDs from literal text;
this GGUF smoke test does not compare the chat encodings.

[qwen]: https://huggingface.co/Qwen/Qwen4-35B-A3B
[tokenizer]: https://huggingface.co/Qwen/Qwen4-35B-A3B/blob/main/README-tokenizer.md
[qwen4]: https://github.com/ggml-org/llama.cpp/pull/33626
[api]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/include/llama.h
[debug]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/examples/debug/debug.cpp
[graph]: https://github.com/ggml-org/llama.cpp/blob/ad4b0a309/src/models/qwen4exp.cpp
