# ModelLab commands

Run these commands in PowerShell from the repository root.

## Phase 1.1 — Setup and smoke test

### Create and activate the environment

Run once to create the Python 3.12 environment. In each new terminal, activate
it before using the commands below.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python --version
```

### Install dependencies

Install the CUDA 12.8 PyTorch build first, then the remaining packages from
[requirements.txt](requirements.txt).

```powershell
python -m pip install --upgrade pip
python -m pip install torch==2.11.0 torchvision==0.26.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

### Run the checks

| Command | Purpose and expected result |
|---|---|
| `python -m checks.check_gpu` | Verify CUDA runs a tensor operation; expect CUDA availability, GPU details, and `[2, 4, 6]`. |
| `python -m checks.check_quantization` | Verify bitsandbytes NF4 on CUDA; expect `NF4 CUDA forward pass: OK` and shape `(1, 32)`. |
| `python -m checks.check_local_model --model smoke` | Check Qwen2.5-0.5B smoke-model metadata and chat formatting. Expect 24 layers, hidden size 896, and a working chat template. No model weights are downloaded. |
| `python -m checks.check_local_model --model all` | Check metadata and chat formatting for the four benchmark aliases (`qwen`, `smollm`, `gemma`, `granite`). Qwen is checked once. Each failure is reported. |

`--model all` requires network access. Gemma 3 270M IT is gated: accept its
Hugging Face terms/request access, then sign in with `hf auth login`. Without
granted access, the check reports Gemma as failed while still checking the
other models.

### Inspect a model

The smoke model is `Qwen/Qwen2.5-0.5B-Instruct`, which is also one of the four
benchmark candidates. The default run downloads its
weights and loads supported layers in 4-bit; CUDA is required.

```powershell
python -m checks.inspect_local_model --model smoke
```

Expect architecture and token details, a generated reply, timing, VRAM use,
and a positive 4-bit layer count. Compare with BF16/FP16 loading:

```powershell
python -m checks.inspect_local_model --model smoke --precision 16bit
```

Run the same prompt against each benchmark model:

```powershell
python -m checks.inspect_local_model --model qwen --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_local_model --model smollm --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_local_model --model gemma --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_local_model --model granite --prompt "What is the capital of France? Answer with only the city."
```

`--model` also accepts `qwen`, `gemma`, and `granite`. These inspection runs
are not benchmark results. A checkpoint that does not fit the GPU will fail
to load.

### Run the hosted API smoke checks

In the active virtual environment, run `python -m pip install -r requirements.txt`
to pick up the API SDK and `.env` reader. Create a key in each provider's dashboard
and paste it after the matching `=` in `.env` at the repo root. The file is
gitignored. Use `OPENAI_API_KEY` for Luna and `DEEPSEEK_API_KEY` for DeepSeek.
[OpenAI API keys](https://platform.openai.com/api-keys) · [DeepSeek API keys](https://platform.deepseek.com/api_keys)

If `.env` is missing, run `Copy-Item .env.example .env` to create it from the
blank template. Each command uses only the key for its selected model.

```powershell
python -m checks.check_api_model --model luna
python -m checks.check_api_model --model deepseek
```

Each command sends one paid request with a short synthetic prompt. Expect a
non-empty reply, the returned model ID, elapsed time, token usage, and an `OK`
line. The observed reply and usage are saved to `results/api_smoke/` as JSON.

If a key is missing, fill it in before rerunning. For HTTP 401 or 403, check
the provider key and account access. For HTTP 402, check the account balance.
For HTTP 429, check API quota, billing, and rate limits. For a timeout or
connection failure, check the network and provider status before retrying.

## Phase 1.2 — Inference profiling

With `.venv` active, run Qwen first to check the full path from prompt to
saved result.

```powershell
python -m benchmarks.profile_inference --model qwen
```

Expect **12 measured replies** from four fixed prompts and three repeats per
prompt. The command prints median generation time, tokens per second, and
peak GPU memory. It saves the settings, prompts, and every measured reply
to `results/inference/` as JSON.

```powershell
python -m benchmarks.profile_inference --model all
```

Expect **48 measured replies** across Qwen, SmolLM2, Gemma, and Granite when
all four complete. The command loads one 4-bit checkpoint at a time and runs
one warm-up reply before measuring. It reports any model failures and saves
the results from the checkpoints that completed.

The timing starts after prompt preparation and ends when generation completes.
Model load time is recorded separately and may include a first-run download.
This profile measures full-reply time. It uses the examples in
[`benchmarks/performance_prompts.json`](benchmarks/performance_prompts.json)
without scoring answer quality. Both profiling commands run locally. The
existing API smoke commands exercise the shared Luna and DeepSeek request code.
