# ModelLab commands

Run these commands in PowerShell from the repository root on either Windows machine. Set up and activate a local `.venv` on each machine.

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
| `python -m checks.check_local_model --model all` | Check metadata and chat formatting for the six benchmark aliases (`qwen`, `qwen2`, `qwen3`, `smollm`, `gemma`, `granite`). Each checkpoint is checked once. Each failure is reported. |

`--model all` requires network access. Gemma 3 270M IT is gated: accept its
Hugging Face terms/request access, then sign in with `hf auth login`. Without
granted access, the check reports Gemma as failed while still checking the
other models.

### Verified laptop environment

The RTX 5050 Laptop GPU passed the CUDA, BF16, and bitsandbytes NF4 checks on
Python 3.12.13, PyTorch 2.11.0+cu128, CUDA 12.8, and bitsandbytes 0.51.0.
This is the reference environment for laptop training feasibility. Run the GPU
and quantization checks on the desktop before a training pilot there.

### Inspect a model

The smoke model is `Qwen/Qwen2.5-0.5B-Instruct`, which is also a benchmark
candidate. The default run downloads its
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
python -m checks.inspect_local_model --model qwen2 --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_local_model --model qwen3 --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_local_model --model smollm --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_local_model --model gemma --prompt "What is the capital of France? Answer with only the city."
python -m checks.inspect_local_model --model granite --prompt "What is the capital of France? Answer with only the city."
```

These inspection runs show individual replies. A checkpoint that exceeds
available GPU memory will fail to load.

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

Expect **72 measured replies** across the six local models when all complete.
The command loads one 4-bit checkpoint at a time and runs
one warm-up reply before measuring. It reports any model failures and saves
the results from the checkpoints that completed.

The timing starts after prompt preparation and ends when generation completes.
Model load time is recorded separately and may include a first-run download.
This profile measures full-reply time. It uses the examples in
[`benchmarks/performance_prompts.json`](benchmarks/performance_prompts.json)
without scoring answer quality. Both profiling commands run locally. The
existing API smoke commands exercise the shared Luna and DeepSeek request code.

### Saved profiles by device

Each full run measured 12 replies per model using the same four prompts, 4-bit
NF4 weights, BF16 compute, and greedy decoding. The laptop runs used Python
3.12.13 and the desktop run used Python 3.14.7. The saved PyTorch, CUDA,
Transformers, and bitsandbytes versions match across the three runs.

| Model | RTX 5050 laptop range of run medians | RTX 4060 desktop median reply time | Peak allocated VRAM on both |
|---|---:|---:|---:|
| Qwen | 0.680–1.002 s | 1.108 s | 0.45 GiB |
| SmolLM2 | 0.823–1.108 s | 0.890 s | 0.43 GiB |
| Gemma | 0.766–0.995 s | 0.901 s | 0.37 GiB |
| Granite | 0.628–0.860 s | 0.797 s | 0.38 GiB |

The desktop landed within the laptop's observed range on three models, and
Qwen took longer on the desktop. Qwen and Granite also generated different
token counts across devices, and the logs have no resolved model revisions.
These runs describe the observed setups. A controlled hardware comparison
would use pinned revisions, matched environments, and repeated runs on each
machine. [Laptop run 1](results/inference/20261222T155703-all-56732582.json) · [Laptop run 2](results/inference/20261222T160459-all-e3553f7a.json) · [Desktop run](results/inference/20261222T235200-all-562ed89a.json)

Both hosted smoke checks passed from each machine. The earlier laptop calls
took 2.25 s for Luna and 1.50 s for DeepSeek. The desktop calls took 2.48 s
and 1.65 s, respectively. These are single end-to-end request times that
include network and provider latency. [Laptop Luna](results/api_smoke/20261222T151045-luna-639c1395.json) · [Laptop DeepSeek](results/api_smoke/20261222T151314-deepseek-d5dcc24c.json) · [Desktop Luna](results/api_smoke/20261222T235449-luna-ac0e9f8d.json) · [Desktop DeepSeek](results/api_smoke/20261222T235455-deepseek-a69aa19d.json)

## Phase 1.4 — Evaluation data

With `.venv` active, check the Phase 1.4 data from the repo root.

```powershell
python -m checks.check_evaluation_data
```

Expect four `cases OK` lines for 50 Sahara development cases, 25 general
development cases, 100 Sahara final cases, and 50 general final cases. The
last line is `Evaluation data version 1.0: OK`. The check uses local files
to verify counts, file fingerprints, scenario splits, and answer formats.

## Phase 1.5 — Evaluation runner

Run one example per Sahara task through Qwen to check the complete path from
prompt building to saved scores. Use the existing virtual environment.

```powershell
python -m evaluation.run --model qwen --dataset sahara_dev --examples-per-task 1
```

Expect four rows in `cases.jsonl` under a new `results/evaluation/` run folder.
Each row records the model prompt, reference answer, reply, and checks. The
run's `summary.json` gives per-task results. Accuracy is a fraction from 0 to 1.
The local runner captures generation time and elapsed time including prompt
preparation and decoding. The first warm-up is outside both measurements.

Classification compares labels and reports macro precision, recall, F1, and a
confusion matrix. Extraction reports JSON validity, schema validity, and
accuracy for each field. The policy decision is scored directly. The policy
explanation and support reply have a pending review status by default. For
human review, read the saved reply and its checklist in `expected`.

Use the same command with `--dataset general_dev` to check one example per
general category. Leave out `--examples-per-task` for the full selected
dataset. Reserve `sahara_final` and `general_final` for the locked evaluation.

To explicitly enable paid API requests, use `--allow-api`. Hosted candidate
requests use the existing Luna or DeepSeek key. The optional `--judge` flag
uses GPT-6.1 Terra with the OpenAI key and reuses identical cached reviews.

```powershell
python -m evaluation.run --model luna --dataset sahara_dev --examples-per-task 1 --allow-api
python -m evaluation.run --model qwen --dataset sahara_dev --examples-per-task 1 --judge --allow-api
```

## Phase 1.6 — Larger local baselines

With the virtual environment active, evaluate `qwen2` (Qwen2.5 1.5B) and
`qwen3` (Qwen3 4B Instruct 2507) on the same development cases as the first
six models. The first run for each downloads the original checkpoint weights
and loads them in 4-bit mode.

```powershell
python -m evaluation.run --model qwen2 --dataset general_dev
python -m evaluation.run --model qwen3 --dataset general_dev
python -m evaluation.run --model qwen2 --dataset sahara_dev --judge --allow-api
python -m evaluation.run --model qwen3 --dataset sahara_dev --judge --allow-api
```

Expect one results folder per command with 25 general or 50 Sahara replies.
The Sahara runs generate replies locally and use Terra for up to 24 paid
reviews per model. Compare the automatic scores, Terra ratings, and recorded
inference times with the earlier development runs.

## Phase 2.1 — Laptop adapter training pilot

From the repository root, activate the verified laptop environment and install
the pilot's PEFT dependency.

```powershell
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m checks.check_training_pilot
```

The default pilot trains Qwen3 in 4-bit NF4 with BF16 compute for 20 optimizer
updates. It cycles through four independently authored Sahara cases, processing
one case at a time and accumulating eight examples per update. The command
rejects sequences above the 384-token limit so the answer stays intact.
For a quick check of the same save/reload path, run one update:

```powershell
python -m checks.check_training_pilot --steps 1
```

Expect a loss and duration for each update, then `Adapter reload verified`
and a sample reply. Under `results/training/<run-id>/`, `summary.json` records
the resolved model revision, settings, sequence lengths, update timings, and
peak GPU memory. The gitignored `adapter/` folder holds
`adapter_model.safetensors` and `adapter_config.json`. The pilot uses local
inference and training. Hugging Face downloads may be needed on a fresh machine.

Try higher-precision LoRA separately, after the 4-bit run exits:

```powershell
python -m checks.check_training_pilot --precision 16bit --steps 1
```

This checks whether a BF16 base can load and complete an update on the same
GPU. If a run fails, its summary records the stage and error. The reload
reply checks that the artifact runs. The 75 development cases are for
later checkpoint quality comparisons.

### Saved laptop results

| Setup | Updates | Time per update | Peak allocated | Peak reserved | Adapter reload |
|---|---:|---:|---:|---:|---|
| 4-bit QLoRA | 20 | 6.03 s median | 4.85 GiB | 5.17 GiB | Matched saved weights |
| BF16 LoRA | 1 | 143.23 s | 8.23 GiB | 8.64 GiB | Matched saved weights |

The laptop has 7.96 GiB of dedicated GPU memory. The BF16 probe reached
allocations above that capacity and took more than two minutes for one
update. The 4-bit examples ranged from 158 to 313 tokens. Measure the real
dataset's sequence lengths before estimating full-run memory and time.
[QLoRA pilot](results/training/20261225T215230-qwen3-4bit-d37482e9/summary.json) · [BF16 probe](results/training/20261225T215508-qwen3-16bit-c219c83e/summary.json)

## Phase 2.2 — Sahara training data

Build the project-authored questions and rule-based answer key locally:

```powershell
python -m training.build_cases
python -m checks.check_evaluation_data
```

Expect 300 training cases and 64 validation cases, balanced across the four
tasks. The generator keeps each case family in one split, checks for exact
overlap with the reserved cases, and keeps the reference answers with the
cases for draft review. It writes 160 training and 40 validation preference pairs under
`data/training/stage2/`. The evaluation data check verifies the frozen files.

After approving DeepSeek charges, collect four sample answers, then collect
the rest. Both commands reuse completed requests from the same run, and the
second command sends only the remaining requests.

```powershell
python -m training.teacher collect --allow-api --limit 4 --workers 4
python -m training.teacher collect --allow-api
```

Expect raw replies and token usage in `results/distillation/sahara-v2/drafts.jsonl`.
Each call sends the case, its task instructions, and applicable policy. It
keeps the independent answer key local. Collection stops for account or rate
limit errors, or when a whole batch fails. It saves individual request
errors and successful replies for a later resume.

```powershell
python -m training.teacher review
python -m training.teacher export
```

The review command prints policy and support drafts that differ from the
independent answer and any drafts that fail the automatic checks. Review
each against the case, policy, and reference before export. Save the review
decisions in `data/training/stage2/teacher_reviews.jsonl`, one object per
queued case with `id`, `draft`, `action` (`accept` or `correct`), and
`completion` for corrections. Export verifies all 364 drafts and required
reviews, then saves the two distilled files and a manifest with counts,
teacher model, fingerprints, and cost estimate.

### Saved Stage 2.2 results

The longest full training example was 346 Qwen3 tokens, and all examples
fit the pilot's 384-token limit. The median training answer length was
26 tokens including the end marker.

Of 364 final drafts, 276 were accepted as written, eight had Markdown fences
removed, 15 were edited, and 65 were replaced by the independent reference.
The estimated spend at published peak rates was about $0.13 for reported
usage, including the earlier four-case sample. One failed connection reported
no usage. [Teacher manifest](data/training/stage2/teacher_manifest.json) · [Review decisions](data/training/stage2/teacher_reviews.jsonl)
