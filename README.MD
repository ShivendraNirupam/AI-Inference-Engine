# LLM Inference Engine (CPU and GPU)

A C++20 engine that runs the Qwen3-0.6B language model, with two back ends written from scratch: an **AVX2 CPU engine** and a **CUDA GPU engine**. They share the same GGUF model loader and BPE tokenizer. The engine has no machine-learning dependencies: the loader, tokenizer, transformer, quantization and all kernels are in this repository.

On a laptop with a Ryzen 7 6800H and an RTX 3050 Ti:

- **CPU:** about 59 tokens/s with int8 weights, 25x faster than the first scalar version
- **GPU:** about 136 tokens/s with FP16 weights, and about 1,080 tokens/s when reading a prompt

FP32 logits from both engines match Hugging Face to within 0.00005.

## Features

**Shared**
- GGUF model loader using a memory-mapped file
- BPE tokenizer, checked against Hugging Face
- Interactive chat with streaming output

**CPU engine**
- AVX2/FMA kernels for FP32, int8 and int4
- Mixed int4/int8 mode that keeps the most sensitive matrices in int8
- Custom thread pool and batched prompt processing

**GPU engine**
- CUDA kernels written from scratch: warp-per-row matvec, RMSNorm, RoPE, attention, argmax
- FP16 weights with FP32 arithmetic, converted on the GPU while loading
- CUDA Graphs: each token's kernels are recorded once and replayed with one launch
- Fused kernels: 8 launches per layer instead of 18
- Batched prompt processing with a tiled shared-memory GEMM

## Results

Measured on an AMD Ryzen 7 6800H (8 cores, 16 GB dual-channel DDR5-4800) and an NVIDIA RTX 3050 Ti Laptop GPU (4 GB), running Windows.

### GPU engine

| Weights | Generation | Reading a 500-token prompt | Perplexity |
|---|---|---|---|
| FP32 | 72 tok/s | - | 28.097 |
| FP16 | **136 tok/s** | **1,082 tok/s** | 28.097 |

FP16 generation is the average of three 100-token runs after a GPU warm-up. Perplexity was measured on 2,044 positions from WikiText-2; FP16 and FP32 agree to three decimal places, and match the CPU engine.

#### Compared with llama.cpp on the same GPU (FP16)

| Test | This engine (CUDA) | llama.cpp b13468 (Vulkan) |
|---|---|---|
| Generation (`tg100`) | 136 tok/s | 133 ± 0.5 tok/s |
| Reading a 500-token prompt (`pp500`) | 1,082 tok/s | 11,908 ± 746 tok/s |

Generation speed is about the same. llama.cpp reads prompts about 11x faster, because its matrix multiplication uses the GPU's tensor cores (cooperative matrix), while this engine's GEMM uses ordinary FP32 arithmetic. The llama.cpp build used here is the Vulkan one, which is usually slower than its CUDA build on NVIDIA GPUs.

#### How GPU generation got faster

| Step | FP16 generation |
|---|---|
| Full forward pass (FP32) | 65.6 tok/s |
| FP16 weights | 114.9 tok/s |
| CUDA Graphs | 132.3 tok/s |
| Kernel fusion | about +0.5% |
| Final measurement | 135.8 tok/s |

The first row uses FP32 weights; the rest use FP16.

What made the difference:

- **Generation is limited by memory speed.** The GPU reads VRAM at about 185 GB/s, and the matvec kernel reaches about 94% of that. Halving the weights to FP16 cut weight-reading time from 12.4 ms to 6.2 ms per token.
- **The GPU was waiting for the CPU.** A profile with Nsight Systems showed the GPU working 7.5 ms out of 8.7 ms per token. Each token needed 506 kernel launches at about 8 µs of CPU time each. CUDA Graphs removed almost all of that idle time.
- **Fusion helped less than expected.** After CUDA Graphs, small kernels already ran back to back, so merging them saved only 0.5%.
- **Batching changes the bottleneck.** Reading a prompt in chunks of 128 tokens means each weight read from VRAM is used 128 times, so the speed is set by arithmetic rather than memory: 110 tok/s became 1,082 tok/s.

Two problems found along the way: the fused matvec kernel first copied its argument list to local memory (found with `-Xptxas=-v`, which reported a 64-byte stack frame), and the laptop GPU's clock varied between about 1,100 and 2,000 MHz during short runs, so all timings use a warm-up and repeated runs.

### CPU engine

| Weights | Generation speed | Perplexity | Change from FP32 |
|---|---|---|---|
| FP32 | 13.2 tok/s | 28.10 | - |
| int8 | **59.1 tok/s** | 27.98 | -0.4% (± 0.4) |
| Mixed int4/int8 | **74.2 tok/s** | 29.02 | +3.3% (± 2.5) |
| int4 | **84.1 tok/s** | 31.63 | +12.6% (± 3.7) |

Quantized speeds are the average of three 100-token runs with 4 threads. The FP32 speed is from one short run. In every quantized mode, the output matrix stays in int8.

#### Compared with llama.cpp on the CPU (int8)

| Test | This engine | llama.cpp b13468 |
|---|---|---|
| Generation, 4 threads | 59.1 tok/s | 57.2 ± 3.0 tok/s |
| Reading a 500-token prompt, 8 threads | 275 tok/s (246-328) | 347.1 ± 3.8 tok/s |

The two engines were tested on the same day, but not back to back.

#### How CPU generation got faster

| Step | Speed |
|---|---|
| Scalar FP32 with KV cache | 2.35 tok/s |
| AVX2 and multithreading | 13.5 tok/s |
| int8 weights | 33.4 tok/s |
| Faster int8 kernel | 39.7 tok/s |
| Custom thread pool | 51.7 tok/s |
| Vectorized input quantization, reused buffers | 53.2 tok/s |
| 16-bit block scales | 59.1 tok/s |

The last row is an average. The other rows are the best run at that step.

- **Starting threads was expensive.** With 4 threads, each OpenMP parallel section cost 27 µs, and there are 197 per token. The custom pool takes 0.25 µs.
- **Memory layout matters.** Storing the KV cache by attention head cut the non-matrix time from 9.0 ms to 4.7 ms per token at a 500-token context.

## Getting started

### Requirements

- Windows and Python 3
- About 8 GB of free disk space
- **CPU engine:** a CPU with AVX2, FMA and F16C; GCC from [MSYS2](https://www.msys2.org/) (UCRT64), CMake 3.20 or newer, and Ninja
- **GPU engine:** an NVIDIA GPU; the CUDA Toolkit (13.x) and the Visual Studio 2022 Build Tools with the C++ workload. The build targets compute capability 8.6 (RTX 30 series); for another GPU, change `CMAKE_CUDA_ARCHITECTURES` in `CMakeLists.txt`.

### 1. Download the project

```powershell
git clone https://github.com/ShivendraNirupam/AI-Inference-Engine.git
cd AI-Inference-Engine
```

### 2. Set up Python

```powershell
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install torch transformers numpy datasets huggingface_hub
```

### 3. Download and convert the model

```powershell
hf download Qwen/Qwen3-0.6B --local-dir models/hf/Qwen3-0.6B

git clone --depth 1 https://github.com/ggml-org/llama.cpp ../llama.cpp
pip install -r ../llama.cpp/requirements/requirements-convert_hf_to_gguf.txt

mkdir models\gguf
python ../llama.cpp/convert_hf_to_gguf.py models/hf/Qwen3-0.6B --outfile models/gguf/Qwen3-0.6B-F32.gguf --outtype f32
```

llama.cpp is used here only to convert the model. Neither engine depends on it. Both engines load this F32 file; the GPU engine converts it to FP16 itself.

### 4. Build

**CPU engine:**
```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build build
```

**GPU engine:**
```powershell
cmake -B build-gpu -G "Visual Studio 17 2022" -A x64 -DBUILD_GPU=ON
cmake --build build-gpu --config Release
```

### 5. Chat

```powershell
.\build-gpu\Release\gpu_chat.exe .\models\gguf\Qwen3-0.6B-F32.gguf
.\build\chat.exe .\models\gguf\Qwen3-0.6B-F32.gguf
```

The GPU chat uses FP16 by default (`--f32` to change it, `--greedy` to always pick the most likely token). The CPU chat uses int8 by default (`--mix`, `--q4` or `--f32`). Type `/clear` to start a new conversation and `/exit` to quit.

## Testing

The numbers `785 6722 315 9625 374` are the token IDs for "The capital of France is".

### GPU engine

```powershell
.\build-gpu\Release\test_gpu_kernels.exe
.\build-gpu\Release\gpu_load_test.exe .\models\gguf\Qwen3-0.6B-F32.gguf
.\build-gpu\Release\gpu_engine.exe .\models\gguf\Qwen3-0.6B-F32.gguf 8 785 6722 315 9625 374
python scripts\check_logits.py .\models\hf\Qwen3-0.6B 785 6722 315 9625 374
.\build-gpu\Release\gpu_perplexity.exe .\models\gguf\Qwen3-0.6B-F32.gguf tokens.bin
```

`test_gpu_kernels` checks every kernel against CPU code, and each fused or batched kernel against the separate, already-tested kernels. `gpu_engine` accepts `--f16`, and these switches for comparison: `--no-graph`, `--unfused`, `--by-token` (one prompt token at a time) and `--host` (pick the next token on the CPU).

### CPU engine

```powershell
.\build\test_kernels.exe
.\build\cpu_engine.exe .\models\gguf\Qwen3-0.6B-F32.gguf 8 --verify 785 6722 315 9625 374
python scripts\check_logits.py .\models\hf\Qwen3-0.6B 785 6722 315 9625 374
python scripts\check_tokenizer.py .\build\tokenize.exe .\models\gguf\Qwen3-0.6B-F32.gguf .\models\hf\Qwen3-0.6B
```

### Perplexity data

```powershell
python scripts\make_tokens.py .\models\hf\Qwen3-0.6B
.\build\perplexity.exe .\models\gguf\Qwen3-0.6B-F32.gguf tokens.bin
```

## Project structure

```text
include/
  cpu_engine/         Shared loader and tokenizer headers, and the CPU engine
  gpu_engine/         GPU engine headers
src/
  mapped_file.cpp     Memory-mapped file (shared)
  gguf.cpp            GGUF loader (shared)
  tokenizer.cpp       BPE tokenizer (shared)
  model.cpp           CPU forward pass and KV cache
  kernel.cpp          AVX2 kernels and quantization
  main.cpp            CPU command-line runner and benchmark
  gpu/
    weights.cpp       Uploads weights to the GPU, with FP16 conversion
    kernel.cu         All CUDA kernels
    model.cpp         GPU forward pass, KV cache, CUDA Graph, batched prompt
    main.cpp          GPU command-line runner and benchmark
tools/                Chat programs, tests and benchmarks for both engines
scripts/              Python checks against Hugging Face
```

## Limitations

- Supports only the Qwen3 architecture, and has been tested only with Qwen3-0.6B
- Runs only on Windows; the CPU engine needs AVX2 and the GPU engine an NVIDIA GPU
- Handles one conversation at a time, up to 2,048 tokens
- Both engines quantize or convert the weights each time they start
- The GPU engine keeps the embedding table on the CPU and doesn't use tensor cores yet, so it reads prompts much more slowly than llama.cpp
- GPU quantization (int8, int4) isn't implemented yet; the CPU engine has it

## License

The code is released under the [MIT License](LICENSE).

The Qwen3-0.6B model is not included in this repository. It is released by the Qwen team under the Apache 2.0 license; see its [Hugging Face page](https://huggingface.co/Qwen/Qwen3-0.6B).