# Qwen4-35B-A3B

This page is for running [Qwen/Qwen4-35B-A3B](https://huggingface.co/Qwen/Qwen4-35B-A3B) on one NVIDIA card from the
terminal, from Unsloth's GGUF files. It is the architecture of Qwen3.8-Flash-Next (`qwen4exp`) at a smaller shape:
hidden 2048, 40 layers, 16 query heads over 2 K/V heads, 256 experts of which 8 are used, expert width 512, a
1,048,576-token trained context. The engine is built for that shape (`-DSTRATA_GEOMETRY=q4_lite`); setup and the app
do not offer the model, so the steps below are by hand. Everything here was done and measured on an RTX 3090 24 GB
with 61 GB of RAM, Linux, CUDA, on top of v0.2.23.

## Build

```sh
cmake -S engine -B terminal/build-q4 -G Ninja -DCMAKE_BUILD_TYPE=Release -DSTRATA_ENABLE_CUDA=ON \
  -DSTRATA_BUILD_TESTS=OFF -DSTRATA_Q6K_EXPERTS=ON -DCMAKE_CUDA_ARCHITECTURES=86 -DSTRATA_GEOMETRY=q4_lite
cmake --build terminal/build-q4 --target strata
```

The picture reader (`strata-vision`) is the one of the usual build: it takes its sizes from the projector file.

## The files

From [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF): one quant folder (two files: the
model, and the n-gram table `per_layer_token_embd.weight`) and `mmproj-F16.gguf`. Measured here: UD-Q4_K_XL (24.7 +
11.5 GB), UD-IQ4_XS (20.5 + 11.5 GB), UD-Q5_K_XL (27.8 + 15.4 GB). Every expert type in them has a CUDA kernel.

The published first file differs from Flash-Next's files in layout only, and `tools/qwen4_unfuse_gguf.py` writes it in
the layout the engine reads:

- three pairs of projections are stored as one tensor each (`attn_qkv_gate`, `ssm_beta_alpha`, `hc_*_down_inject`); the
  tool cuts them at the row where the second begins, without changing a byte of the weights;
- the MTP block is in the file as layer 40, and the per-layer lists count it; the tool leaves it out and sets
  `block_count` to 40.

```sh
python tools/qwen4_unfuse_gguf.py --gguf <dir>/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf --out <trunk>
python tools/iq_pack.py --gguf <trunk>/Qwen4-35B-A3B-UD-Q4_K_XL-trunk-00001-of-00002.gguf --out <pack> --compat-bf16
```

llama.cpp (master of 2026-12-04) gives bit-identical logits for the published file and for the rewritten one.

The expert profile shipped with Strata ranks Flash-Next's experts; this shape needs its own. A neutral one (every
expert once, nothing learned) is written by `strata_control.setup_config.neutral_profile_if_other_shape`, and
`--expert-profile-save` writes what a run learned.

## The drafters

- **MTP.** The checkpoint's 31 `mtp.*` tensors have Flash-Next's names, so the usual tools make the draft layer:
  `tools/mtp_fetch.py fetch --repo https://huggingface.co/Qwen/Qwen4-35B-A3B/resolve/<revision>/` (1.7 GB by range
  requests), `tools/mtp_pack.py --experts q2_0`, `tools/mtp_rt.py`, and `data/draft_vocab.bin` copied beside the result
  (the vocabulary is Flash-Next's).
- **DFlash2.** [RadixArk/Qwen4-35B-A3B-Dflash2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2) packs with
  `tools/dflash2_pack.py model.safetensors config.json OUT --source RadixArk/Qwen4-35B-A3B-Dflash2`. The drafter has 16
  query heads over 2 K/V heads and attends causally inside its block (`cfg causal 1` in the pack); the kernels take the
  head counts from the compiled shape. A run config that names the pack itself (`--draft dflash2 --draft-model PACK`)
  keeps it; `"drafting": "dflash2"` alone still means Flash-Next's drafter. Its taps and its graph were compared with
  llama.cpp's `dflash.cpp` / `dflash2.cpp`.

On the card above the two are equal within the run-to-run spread (DFlash2 a little ahead on code, the MTP on prose).

## The run config that was measured

```
--pack <pack> --native <trunk>-00001-of-00002.gguf --ple-gguf <trunk>-00002-of-00002.gguf
--expert-profile <pack>/expert-profile-40x256.bin --expert-cache auto --prefill auto
--mtp <mtp>/rt --spec 3 --spec-min-p 0.5
--max-context 262144 --kv int8 --kv-grow --mmap-experts --vision --vram-reserve-mib 700
--adapt-every 1 --adapt-swaps 80 --adapt-decay 0.97
```

with `"vision": {"mmproj": ".../mmproj-F16.gguf", "model": "<trunk>-00001-of-00002.gguf", "gpu": true}` and the
pack's `tokenizer/` folder. What decided the two settings that differ from Flash-Next's:

- `--kv-grow`: the K/V of a 262,144-token context is 2.8 GiB of VRAM that the expert cache can use while a
  conversation is short. Experts found in VRAM went from 96.5% to 98.5% and decode from 120-142 to 144-159 tok/s.
- `--spec 3`: a draft the model rejects costs more than a short window loses. 162-168 tok/s against 144-159 with
  `--spec 4`; `--spec 2` and a higher `--spec-min-p` gave nothing more.

Speed with it (UD-Q4_K_XL, two runs): a 4K-token prompt in 1.3 s, 32K at 3,330 tok/s, 128K at 3,280 tok/s; decode 158
to 165 tok/s (five prompts, greedy and sampled, thinking off and on). UD-IQ4_XS holds 97% of the experts in VRAM even
without `--kv-grow` and decoded at 163-173 tok/s; UD-Q5_K_XL with `--kv-grow` at 136-147 tok/s.

## The server

- **Tokenizer.** `tokenizer.ggml.pre` is `qwen4`: Flash-Next's split, and a piece that is itself a token is taken whole
  (llama.cpp's `ignore_merges`).
- **Segments.** The model's reference encoder (`encoding_qwen4.py` in the model repository) tokenizes the template's own
  text, each message's text and each tool schema apart, so a tool result that ends in a newline does not merge with
  the newline the template writes after it. The server marks those boundaries in the rendered prompt
  (`cut_message_segments`, `cut_template_segments`) and the tokenizer ends a text there. Checked against the reference
  encoder with tiktoken on 412 conversations (system turns, tools, tool calls and results, thinking, leading and
  trailing whitespace): the same ids for all of them.
- **Thinking levels.** The template knows `xhigh`, `high` (its default), `low` and off. A request's `low`, `high` and
  `xhigh` are those; `medium` is `high`; `none` is off.
- **Sampling.** The model card's values are Flash-Next's: thinking on 1.0 / top-p 0.95 / top-k 20, thinking off 0.7 /
  0.8 / 20 with a presence penalty of 1.5.

## What was checked, and against what

`tools/qwen4_ref` is a small program on llama.cpp's library that prints and dumps the logits for given token ids.
Against llama.cpp master on CPU, same file, the engine's next-token distributions agree to a mean KL of 0.01 to 0.02
with the same top token at 55 of 56 to 63 of 64 positions, after 50-token, 6,075-token and 30,066-token prompts (the
last two past the sparse attention's 2,048-token budget). Two llama.cpp versions differ from each other by the same
amount on this model, and a needle placed in the long prompts is answered.

## Known limits

- The model is sensitive to small errors: between quants, and between Q8_0 with and without the 4-bit n-gram table,
  the top token changes at about 14% of positions of a technical text, almost all where the model is unsure. Accuracy
  against the text itself is the same for Q8_0, UD-Q5_K_XL and UD-Q4_K_XL (perplexity 20.2, 19.7, 19.2).
- With thinking off some prompts derail at any precision, Q8_0 on llama.cpp included ("...は富士山ではなく、..." for
  Japan's highest mountain). With thinking on the same prompts are answered.
- Only the CUDA build was built and run. The HIP attention kernel of DFlash2 has the same change unbuilt; the SYCL one
  is untouched.
- Setup, the app, the model feed and `strata launch` know nothing of this model.
