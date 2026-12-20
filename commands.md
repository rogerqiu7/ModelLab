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
| `python -m checks.check_model --model smoke` | Check Qwen2.5-0.5B smoke-model metadata and chat formatting; expect 24 layers, hidden size 896, and a working chat template. No model weights are downloaded. |
| `python -m checks.check_model --model all` | Check metadata and chat formatting for the four benchmark aliases (`qwen`, `smollm`, `gemma`, `granite`). Qwen is checked once; `smoke` is its separate quick-test alias. Failures are reported; this does not test GPU fit. |

`--model all` requires network access. Gemma 3 270M IT is gated: accept its
Hugging Face terms/request access, then sign in with `hf auth login`. Without
granted access, the check reports Gemma as failed while still checking the
other models.

### Inspect a model

The smoke model is `Qwen/Qwen2.5-0.5B-Instruct`, which is also one of the four
benchmark candidates. The default run downloads its
weights and loads supported layers in 4-bit; CUDA is required.

```powershell
python -m checks.inspect_model --model smoke
```

Expect architecture and token details, a generated reply, timing, VRAM use,
and a positive 4-bit layer count. Compare with BF16/FP16 loading:

```powershell
python -m checks.inspect_model --model smoke --precision 16bit
```

Run the same prompt against each benchmark model:

```powershell
python -m checks.inspect_model --model qwen --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_model --model smollm --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_model --model gemma --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_model --model granite --prompt "What is the capital of France? Answer with only the city."
```

`--model` also accepts `qwen`, `gemma`, and `granite`. These inspection runs
are not benchmark results. A checkpoint that does not fit the GPU will fail
to load.

## Later phases

Add future command sets under numbered headings (for example, `Phase 1.2`).
Keep each phase focused on the commands, their purpose, and the expected
success signal.
