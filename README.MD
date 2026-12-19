# CPU LLM Inference Engine

A C++20 engine that runs the Qwen3-0.6B language model on a CPU. The engine has no machine-learning dependencies: the model loader, tokenizer, transformer, quantization and AVX2 kernels are all in this repository.

It generates about **59 tokens/s with int8 weights** on a Ryzen 7 6800H laptop, 25x faster than the first scalar version. Its FP32 logits match Hugging Face to within 0.00003.

## Features

- GGUF model loader using a memory-mapped file
- BPE tokenizer, checked against Hugging Face
- Qwen3 forward pass with a KV cache
- AVX2/FMA kernels for FP32, int8 and int4
- Mixed int4/int8 mode that keeps the most sensitive matrices in int8
- Custom thread pool and batched prompt processing
- Interactive chat with streaming output

## Results

Measured on an AMD Ryzen 7 6800H (8 cores) with 16 GB of dual-channel DDR5-4800, running Windows.

### Speed and quality

| Weights | Generation speed | Perplexity | Change from FP32 |
|---|---|---|---|
| FP32 | 13.2 tok/s | 28.10 | - |
| int8 | **59.1 tok/s** | 27.98 | -0.4% (± 0.4) |
| Mixed int4/int8 | **74.2 tok/s** | 29.02 | +3.3% (± 2.5) |
| int4 | **84.1 tok/s** | 31.63 | +12.6% (± 3.7) |

Quantized speeds are the average of three 100-token runs with 4 threads. The FP32 speed is from one short run. Perplexity was measured on 2,044 positions from WikiText-2, and lower is better. In every quantized mode, the output matrix stays in int8.

### Compared with llama.cpp (int8, CPU only)

| Test | This engine | llama.cpp b13468 |
|---|---|---|
| Generation, 4 threads | 59.1 tok/s | 57.2 ± 3.0 tok/s |
| Reading a 500-token prompt, 8 threads | 275 tok/s (246-328) | 347.1 ± 3.8 tok/s |

Generation speed is about the same. llama.cpp is faster at reading prompts. The two engines were tested on the same day, but not back to back.

### How generation got faster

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

Three findings made the biggest difference:

- **Generation is limited by memory.** Every token reads almost all the weights, so smaller weights mean faster output.
- **Starting threads was expensive.** With 4 threads, each OpenMP parallel section cost 27 µs, and there are 197 per token. The custom pool takes 0.25 µs.
- **Memory layout matters.** Storing the KV cache by attention head cut the non-matrix time from 9.0 ms to 4.7 ms per token at a 500-token context.

## Getting started

### Requirements

- Windows and a CPU with AVX2, FMA and F16C
- GCC from [MSYS2](https://www.msys2.org/) (UCRT64), CMake 3.20 or newer, and Ninja
- Python 3, for preparing the model and running the checks
- About 8 GB of free disk space

### 1. Download the project

```powershell
git clone https://github.com/YOUR_USERNAME/YOUR_REPO.git
cd YOUR_REPO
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

llama.cpp is used here only to convert the model. The engine does not depend on it.

### 4. Build

```powershell
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CXX_COMPILER=g++
cmake --build build
```

### 5. Chat

```powershell
.\build\chat.exe .\models\gguf\Qwen3-0.6B-F32.gguf
```

It uses int8 by default. Add `--mix`, `--q4` or `--f32` to change that. Type `/clear` to start a new conversation and `/exit` to quit.

## Testing

**Kernels**, compared with simple scalar code:

```powershell
.\build\test_kernels.exe
```

**KV cache and logits**, compared with uncached output and with Hugging Face:

```powershell
.\build\cpu_engine.exe .\models\gguf\Qwen3-0.6B-F32.gguf 8 --verify 785 6722 315 9625 374
python scripts\check_logits.py .\models\hf\Qwen3-0.6B 785 6722 315 9625 374
```

The numbers are the token IDs for "The capital of France is".

**Tokenizer**, compared with Hugging Face:

```powershell
python scripts\check_tokenizer.py .\build\tokenize.exe .\models\gguf\Qwen3-0.6B-F32.gguf .\models\hf\Qwen3-0.6B
```

**Quality** of each quantized version (takes several minutes):

```powershell
python scripts\make_tokens.py .\models\hf\Qwen3-0.6B
.\build\perplexity.exe .\models\gguf\Qwen3-0.6B-F32.gguf tokens.bin
```

**Speed**, generating 100 tokens with 4 threads:

```powershell
.\build\cpu_engine.exe .\models\gguf\Qwen3-0.6B-F32.gguf 100 --q8 -t 4 785 6722 315 9625 374
```

Replace `--q8` with `--mix` or `--q4` to test the other modes.

## Project structure

```text
include/cpu_engine/   Headers
src/
  mapped_file.cpp     Memory-mapped file
  gguf.cpp            GGUF loader
  tokenizer.cpp       BPE tokenizer
  model.cpp           Qwen3 forward pass and KV cache
  kernels.cpp         AVX2 kernels and quantization
  main.cpp            Command-line runner and benchmark
tools/                Chat, tests and benchmarks
scripts/              Python checks against Hugging Face
```

## Limitations

- Supports only the Qwen3 architecture, and has been tested only with Qwen3-0.6B
- Runs only on Windows with an AVX2 CPU
- Handles one conversation at a time, up to 2,048 tokens
- Quantizes the weights each time it starts