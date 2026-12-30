# georefine-llamacpp

> **Tsotchke Corporation's native `llama.cpp` fork** for **GeoRefine / Selenite** lattice-quantized GGUF models across **NVIDIA CUDA**, **Apple Metal**, and **CPU** — based on upstream `ggml-org/llama.cpp` (`v1.2.0` / `b13368`).

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![GeoRefine](https://img.shields.io/badge/GeoRefine-Tsotchke%20Corporation-0ea5e9)](https://github.com/Tsotchke-Corporation/GeoRefine)
[![Hugging Face](https://img.shields.io/badge/Hugging%20Face-Selenite%20Models-fbbf24)](https://huggingface.co/Tsotchke-Corporation)

## What This Fork Adds

> **Fork-Only Notice:** Upstream `llama.cpp` cannot load GeoRefine Focal-E8 (`144`–`146`) or Facet BW16 (`147`) GGUF files, even though Focal GGUF file-type headers print `Q4_K_M` for compatibility. Build from this fork to run Selenite-Focal or Selenite-Facet GGUF checkpoints.

| GGML Type | ID | Compression Tier | Layout | Backends | Parity Status |
| :--- | :---: | :--- | :--- | :--- | :--- |
| `GEOREFINE_E8_13B` | `144` | **Selenite-Focal** (`7.634 GiB` base GGUF) | 13-bit E8 lattice, group 256 (`54 B`) + Kronecker Hadamard | CPU, Apple Metal, CUDA | **12/12 Metal vs CPU PASS** (`rel_l2 < 1e-3`); **12/12 CUDA synthetic PASS** (`rel_l2 < 1e-2`, `max 3.71e-3`, log pending upload) |
| `GEOREFINE_E8_14B` | `145` | **Selenite-Focal** (`7.634 GiB` base GGUF) | 14-bit E8 lattice, group 256 (`58 B`) + Kronecker Hadamard | CPU, Apple Metal, CUDA | Covered by E8 parity suite above |
| `GEOREFINE_E8_12B_2S` | `146` | **Selenite-Focal** (`7.634 GiB` base GGUF) | 2-stage 12-bit iso E8 lattice, group 256 (`100 B`) + Kronecker Hadamard | CPU, Apple Metal, CUDA | Covered by E8 parity suite above |
| `GEOREFINE_BW16` | `147` | **Selenite-Facet** (dense & MoE) | Barnes-Wall $\Lambda_{16}$, `QK=64`, `54 B` (`6.75 bpw`) | CPU, Apple Metal, CUDA DP4A | **16/16 Metal vs CPU PASS** (`rel_l2 <= 4.02e-4`, log pending upload); **CUDA compile pending** |

*(Enum IDs follow [`ggml/include/ggml.h`](ggml/include/ggml.h) lines 264–267: `144 = GEOREFINE_E8_13B`, `145 = GEOREFINE_E8_14B`, `146 = GEOREFINE_E8_12B_2S`, `147 = GEOREFINE_BW16`.)*

## Quick Build (From Source)

**Prerequisites:** Git, a C/C++17 toolchain, CMake, Ninja, and either Xcode / Apple Metal development tools (macOS) or the NVIDIA CUDA Toolkit (Linux/Windows).

### Apple Silicon (Metal)
```bash
git clone https://github.com/Tsotchke-Corporation/georefine-llamacpp.git
cd georefine-llamacpp
cmake -B build-metal -G Ninja -DGGML_METAL=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-metal --target llama-cli llama-server llama-bench test_georefine_e8_parity test_georefine_bw16_parity -j
```

### NVIDIA GPU (CUDA)
```bash
git clone https://github.com/Tsotchke-Corporation/georefine-llamacpp.git
cd georefine-llamacpp
cmake -B build-cuda -G Ninja -DGGML_CUDA=ON -DCMAKE_BUILD_TYPE=Release
cmake --build build-cuda --target llama-cli llama-server llama-bench -j
```

## Run Selenite-Qwen3.8-27B-Focal (GGUF + BF16-Source Vision)

Download the exact 3 files you need from [`Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF`](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF):

- `Selenite-Qwen3.8-27B-Focal.gguf` (`7.634 GiB` / `8,196,592,064 B`, includes MTP tensors — note MTP speculative drafting is not enabled by default in the `llama-server` command below)
- `mmproj-Selenite-Qwen3.8-27B-Focal-BF16.gguf` (`882.95 MiB` / `925,837,184 B`, BF16-source vision encoder & projector with 111 BF16 + 223 F32 upcast tensors; end-to-end multimodal outputs still pass through the lossy language backbone)
- **One** adapter at a time (**never stack both adapters**):
  - Standard Stage-3M LoRA: `selenite-focal-lora.gguf` (`10.31 MiB` / `10.82 MB`, 15 adapter pairs) — total VLM download **`8.506 GiB`**
  - Combined MPOA Abliterated + Stage-3M LoRA: `selenite-focal-abliterated-lora.gguf` (`62.58 MiB` / `65.62 MB`, 115 adapter pairs across 58 block indices) — total VLM download **`8.557 GiB`**

```bash
# Requires Hugging Face CLI (`hf`)
D=./Selenite-Qwen3.8-27B-Focal-GGUF
M=Selenite-Qwen3.8-27B-Focal
# Choose ONE adapter (never stack):
ADAPTER=selenite-focal-lora.gguf
# ADAPTER=selenite-focal-abliterated-lora.gguf

hf download Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal-GGUF \
  "$M.gguf" "mmproj-$M-BF16.gguf" "$ADAPTER" \
  --local-dir "$D"

# Apple Metal (for NVIDIA CUDA, substitute ./build-cuda/bin/llama-server)
# -c 8192 is a conservative smoke-test starting context
./build-metal/bin/llama-server \
  -m "$D/$M.gguf" \
  --mmproj "$D/mmproj-$M-BF16.gguf" \
  --lora "$D/$ADAPTER" \
  --alias "$M" \
  -ngl 99 -fa on -c 8192 --jinja \
  --host 127.0.0.1 --port 8080
```

### Measured Throughput & Parity (`Selenite-Qwen3.8-27B-Focal.gguf`, `llama-bench` Base-Only)

| Hardware | Backend / Revision | `pp512` (tok/s) | `tg128` (tok/s) | Parity & Evidence Status |
| :--- | :--- | :---: | :---: | :--- |
| **Apple M2 Ultra** | Metal baseline (`7b923e60`) | **148.39 ± 4.58** | **7.52 ± 0.28** | Logged in `receipts/llamacpp_metal_m2ultra_bench.log` (`Selenite-Qwen3.8-27B-Focal`); `12/12` Metal vs CPU PASS (`rel_l2 < 1e-3`) |
| **Apple M2 Ultra** | Metal FWHT + tuned `mul_mv` (`62451f993`) | **160.77 ± 1.95** | **10.62 ± 0.35** | Reported on commit `62451f993` (**updated bench log pending upload**) |
| **NVIDIA RTX PRO 6000 Blackwell** | CUDA (`-ngl 99 -fa 1`) | **2,591.96 ± 26.56** | **73.35 ± 1.42** | Base-only run (**bench log pending upload**); `12/12` synthetic E8 parity PASS under `rel_l2 < 1e-2` (`max 3.71e-3`; Metal checked-in test uses `< 1e-3`) |

*Notes:* Metal `llama-bench` ran against a separate arm64 export differing from the Hub LFS base by 1–2 ULPs in `ssm_a` (`max_abs = 1.53e-5`). Tuned Metal (`62451f993`) and CUDA bench logs remain pending upload.

### Parity Tests & Exporters
```bash
# Run Metal vs CPU numerical parity suites (checked-in threshold: rel_l2 < 1e-3)
./build-metal/bin/test_georefine_e8_parity
./build-metal/bin/test_georefine_bw16_parity

# Self-test Selenite-Facet BW16 dense + MoE exporter (requires numpy, gguf)
# Auto-discovers build-metal/bin/libggml-base.dylib, build-metal/ggml/src/libggml-base.dylib,
# or build/bin/libggml-base.so. For other layouts (e.g. build-cuda/bin), pass --libggml explicitly:
python3 tools/export_selenite_facet_gguf.py --self-test
# python3 tools/export_selenite_facet_gguf.py --self-test --libggml ./build-cuda/bin/libggml-base.so
```

For production multi-user serving with MTP-1 speculative decoding on stock `vLLM 0.35.0`, see [`georefine-runtime` on PyPI](https://pypi.org/project/georefine-runtime/) and [`Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal`](https://huggingface.co/Tsotchke-Corporation/Selenite-Qwen3.8-27B-Focal).

---

# Upstream `llama.cpp` Documentation (Not GeoRefine-Specific)

> **Note:** Everything below is inherited from upstream `ggml-org/llama.cpp` (`v1.2.0` / `b13368`). Upstream installers (`llama.app`, `ggml-org/llama.cpp` pre-built releases, upstream Docker images) and upstream quickstart examples do **not** include GeoRefine custom GGML types (`144`–`147`).

![llama.cpp](https://raw.githubusercontent.com/ggml-org/llama-brand/refs/heads/master/logo/svg/cover/llama-cpp/cover-llama-cpp-dark.svg)

<div align="center">

<b>LLM inference in C/C++</b>

[![License: MIT](https://img.shields.io/badge/license-MIT-blue.svg)](https://opensource.org/licenses/MIT)
[![Release](https://img.shields.io/github/v/release/ggml-org/llama.cpp?color=brightgreen)](https://github.com/ggml-org/llama.cpp/releases?q=tag:v1)
[![Nightly](https://img.shields.io/github/v/release/ggml-org/llama.cpp?label=nightly&filter=b*&color=orange)](https://github.com/ggml-org/llama.cpp/releases?q=b)
[![Docker](https://img.shields.io/github/actions/workflow/status/ggml-org/llama.cpp/docker.yml?label=Docker)](https://github.com/ggml-org/llama.cpp/actions/workflows/docker.yml)

[v1.0.0](https://huggingface.co/blog/ggml-org/llama-cpp-v1) / [ggml](https://github.com/ggml-org/ggml) / [ops](https://github.com/ggml-org/llama.cpp/blob/master/docs/ops.md) / [maintainer PRs](https://github.com/ggml-org/llama.cpp/pulls?q=is%3Apr%20is%3Aopen%20draft%3AFalse%20(author%3Asanmai%20OR%20author%3Argerganov%20OR%20author%3AKitaitiMakoto%20OR%20author%3Adanbev%20OR%20author%3Aaldehir%20OR%20author%3Amax-krasnyansky%20OR%20author%3ACISC%20OR%20author%3Aggerganov%20OR%20author%3Aam17an%20OR%20author%3Ajhen0409%20OR%20author%3Abartowski1182%20OR%20author%3Anikwen%20OR%20author%3Ahipudding%20OR%20author%3Aravi9%20OR%20author%3AServeurpersoCom%20OR%20author%3Athelittlefireman%20OR%20author%3Apwilkin%20OR%20author%3Areeselevine%20OR%20author%3Angxson%20OR%20author%3Ajeffbolznv%20OR%20author%3Amarty1885%20OR%20author%3A0cc4m%20OR%20author%3ATitaniumtown%20OR%20author%3Aangt%20OR%20author%3AIMbackK%20OR%20author%3Aarthw%20OR%20author%3AJohannesGaessler%20OR%20author%3AORippler%20OR%20author%3Aruixiang63%20OR%20author%3Axctan%20OR%20author%3AmasterFoad%20OR%20author%3Aallozaur%20OR%20author%3AAndreas-Krebbel%20OR%20author%3Ayomaytk%20OR%20author%3Aaendk%20OR%20author%3Awine99%20OR%20author%3Agaugarg-nv%20OR%20author%3Ataronaeo%20OR%20author%3Aforforever73%20OR%20author%3Achaxu01%20OR%20author%3Alhez%20OR%20author%3AAlekseiNikiforovIBM%20OR%20author%3Anetrunnereve%20OR%20author%3Afairydreaming%20OR%20author%3Aynankani%20OR%20author%3Aanujj)%20sort%3Aupdated-desc) / [dev stats](https://github.com/ggml-org/llama.cpp-dev) / [lib llama API](https://github.com/ggml-org/llama.cpp/issues/9289) / [llama-server REST API](https://github.com/ggml-org/llama.cpp/issues/9291)

</div>

## Description

The main goal of `llama.cpp` is to enable LLM (and MLLM) inference with minimal setup and state-of-the-art performance on a wide range of hardware - locally and in the cloud.

The `llama.cpp` project is built on top of the [ggml](https://github.com/ggml-org/ggml) library.

## Quick start

A few options to get `llama.cpp` installed on your machine:

```bash
# curl
curl -LsSf https://llama.app/install.sh | sh

# powershell
irm https://llama.app/install.ps1 | iex
```

- Visit https://llama.app and follow the instructions
- Run with Docker - see our [Docker documentation](docs/docker.md)
- Download pre-built binaries from the [releases page](https://github.com/ggml-org/llama.cpp/releases)
- Build from source by cloning this repository - check out [our build guide](docs/build.md)

Once installed:

```sh
# Download and run a model directly from Hugging Face
llama cli -hf ggml-org/Qwen3.5-0.8B-GGUF

# Launch OpenAI-compatible API server
llama serve -hf ggml-org/Qwen3.5-0.8B-GGUF
```

<table align="center">
    <tr>
        <td align="center" width=50%>
            <img width="1310" height="888" alt="VLM session with `llama cli`" src="https://github.com/user-attachments/assets/88726b48-1713-48aa-a525-95a02e78afc4" />
            <i>VLM session with <b>llama cli</b></i>
        </td>
        <td align="center">
            <img width="1392" height="958" alt="Llama Chat, the built-in chat app, against `llama serve` running Qwen 3.6" src="https://github.com/user-attachments/assets/b402f972-2e32-4def-8771-8d849f08cf2e" />
            <i>Llama Chat, the built-in chat app, against <b>llama serve</b></i>
        </td>
    </tr>
</table>

## Documentation

#### Tools

- [cli](tools/cli/README.md)
- [completion](tools/completion/README.md)
- [server](tools/server/README.md)
- [Text-to-speech (TTS) models](docs/multimodal/tts.md)
- [GBNF grammars](grammars/README.md)

#### Development

- [How to build](docs/build.md)
- [Running on Docker](docs/docker.md)
- [Build on Android](docs/android.md)
- [Multi-GPU usage](docs/multi-gpu.md)
- [Performance troubleshooting](docs/development/token_generation_performance_tips.md)
- [GGML tips & tricks](https://github.com/ggml-org/llama.cpp/wiki/GGML-Tips-&-Tricks)
- [XCFramework](docs/xcframework.md)
- [Completions](docs/completions.md)
- [Models](docs/models.md)
- [Release process](docs/release.md)

## Contributing

- Contributors can open PRs
- Collaborators will be invited based on contributions
- Maintainers can push to branches in the `llama.cpp` repo and merge PRs into the `master` branch
- Any help with managing issues, PRs and projects is very appreciated!
- Read the [CONTRIBUTING.md](CONTRIBUTING.md) for more information

## Acknowledgements

- [yhirose/cpp-httplib](https://github.com/yhirose/cpp-httplib) - Single-header HTTP server, used by `llama-server` - MIT license
- [google/wuffs](https://github.com/google/wuffs) - Single-file image format decoder, used by multimodal subsystem - Apache 2.0 or MIT license
- [nlohmann/json](https://github.com/nlohmann/json) - Single-header JSON library, used by various tools/examples - MIT License
- [mackron/miniaudio](https://github.com/mackron/miniaudio) - Single-header audio format decoder, used by multimodal subsystem - Public domain
- [sheredom/subprocess.h](https://github.com/sheredom/subprocess.h) - Single-header process launching solution for C and C++ - Public domain
