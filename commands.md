# ModelLab commands

Run these commands in PowerShell from the repository root on the RTX 5050 laptop. Set up a local `.venv` and activate it once per session. [Recorded results](results.md)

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

`--model all` requires network access. For Gemma, request access on Hugging
Face and sign in with `hf auth login`.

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

The commands run locally using the [fixed profiling prompts](benchmarks/performance_prompts.json).
The report records model load time and reply generation time separately.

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
Each row records the prompt, reference answer, reply, and checks.
`summary.json` gives per-task scores. Policy explanations and support replies
can be reviewed using their saved `expected` checklist or the optional judge.
The evaluator adds the task instructions, supplied case facts, and applicable
policy excerpts to Sahara prompts for all checkpoints.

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
The Sahara commands generate replies locally and request up to 24 paid
Terra reviews per model.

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
inference and training. Hugging Face downloads may be needed if the weights
are missing from the laptop's cache.

Try higher-precision LoRA separately, after the 4-bit run exits:

```powershell
python -m checks.check_training_pilot --precision 16bit --steps 1
```

This checks whether a BF16 base can load and complete one update on the GPU.
If a run fails, its summary records the stage and error.

## Phase 2.2 — Sahara training data

Build the project-authored questions and rule-based answer key locally:

```powershell
python -m training.build_cases
python -m checks.check_evaluation_data
```

The builder writes training and validation cases with reference answers,
plus DPO preference pairs, to `data/training/stage2/`. The evaluation data
check verifies the frozen files.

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

## Phase 2.3 — QLoRA pilot with reviewed Sahara cases

From the repository root, use the verified laptop environment.

```powershell
.\.venv\Scripts\Activate.ps1
python -m checks.check_training_pilot --dataset sahara
```

Expect 160 distinct training examples, 40 from each Sahara task, in a
fixed order selected with seed 42. The script reads them once and updates
the adapter after every eight examples, for 20 updates. It verifies the
reviewed data files against their manifests and keeps full prompts and
answers within the 384-token limit. The 64 validation examples are scored
before and after training, using answer-token loss in both passes.

Look for `Adapter reload verified` and the `Pilot summary` path. Each
run creates a separate `results/training/<run-id>/` folder containing
`summary.json` and the gitignored `adapter/` files. The summary records
the selected case IDs, validation loss, timings, peak GPU memory, and
whether the reloaded weights matched. The pilot runs locally.

## Phase 2.4 — Full E2 QLoRA training

From the repository root, activate the verified laptop environment if it
isn't already active. Use the reviewed Stage 2.2 data files and the installed
PEFT dependency.

```powershell
.\.venv\Scripts\Activate.ps1
python -m training.sft
```

E2 starts from the original Qwen3 with a fresh 4-bit QLoRA adapter. Expect
300 training examples, two passes, and 75 updates of eight examples each.
The terminal prints validation loss on all 64 held-back cases before and
after training, plus a loss and time for every update.

Look for `Update 75/75`, `Adapter reload verified`, and `E2 complete`. The
`E2 summary` line gives the path to `summary.json` under
`results/training/<run-id>/`. Check that it reports `status: ok`,
`experiment: E2`, and `reload.adapter_weights_match: true`. The file also
records the model revision, training order, timing, memory, and validation
loss. The adapter files are under the same run folder in `adapter/`.

The command runs locally and downloads Qwen3 from Hugging Face if the
weights are missing from the laptop's cache. Benchmarking the trained replies
is a separate step.

## Phase 2.5 — Compare E0 and E2 on development questions

On the RTX 5050 laptop, activate the existing environment if needed. Use a
completed E2 training folder and the OpenAI key in `.env` for Terra. The
command below uses the recorded E2 run.

```powershell
.\.venv\Scripts\Activate.ps1
python -m evaluation.compare_e2 --training-run results/training/20261227T173947-qwen3-4bit-e2-5987e03f --allow-api
```

The command loads E0 and E2 in 4-bit from the same exact Qwen3 revision.
Each answers the same 25 general and 50 Sahara development questions. Both
get the same case facts, policies, and task instructions. Generation runs
locally. `--allow-api` opts in to up to 48 paid GPT-6.1 Terra reviews of
policy explanations and support replies. Identical cached reviews are reused.

The terminal prints the checkpoint and dataset as each run starts. Look
for `E0 vs. E2 complete` and the scorecard path. In
`results/evaluation/<run-id>-e0-e2-<suffix>/`, open `comparison.md` for the
side-by-side scores and `comparison.json` for the model revision, judge, and
run references. The four subfolders each contain `cases.jsonl` and
`summary.json` with the prompts, replies, scores, and timings.

## Phase 3.1 — Check the preference pairs and pilot DPO

From the repository root on the RTX 5050 laptop, activate the verified
environment if needed. The command uses the Stage 2 pair files and the
completed E2 training run, including its saved adapter.

```powershell
.\.venv\Scripts\Activate.ps1
python -m training.dpo --pilot --training-run results/training/20261227T173947-qwen3-4bit-e2-5987e03f
```

The pilot checks all 160 training and 40 validation pairs, caches E2's
scores for the 16 selected training pairs and all 40 validation pairs,
and makes four updates at beta `0.1`. It validates before and after
training. The first update's loss should be near `0.693` because training
starts from the same E2 adapter used to score the reference. Everything runs
locally. The pinned Qwen3 weights may download if they are missing.

Look for `Update 4/4`, `Adapter reload verified`, and `DPO pilot complete`.
Open the printed `summary.json` under
`results/training/<run-id>-qwen3-dpo-pilot-<suffix>/`. Check for
`status: ok`, `reference.source_unchanged: true`,
`adapter_weights_changed: true`, and `reload.adapter_weights_match: true`.
The summary also records validation scores, update times, and peak GPU
memory. The same folder contains `reference_scores.json` and the saved
pilot `adapter/`. Stage 3.2 will start from the original E2 run.

## Phase 3.2 — Train E4 with DPO

From the repository root, activate the verified environment if needed. Use
the Stage 2 preference files and the original E2 run with its saved adapter.

```powershell
.\.venv\Scripts\Activate.ps1
python -m training.dpo --full --training-run results/training/20261227T173947-qwen3-4bit-e2-5987e03f
```

The command starts from E2 and caches its fixed scores for all 160 training
and 40 validation pairs. It makes one shuffled pass through the training
pairs for 40 updates of four pairs at beta `0.1`. It scores the same 40
validation pairs before and after training. The first update's loss should
be near `0.693` because the trainable adapter and reference start from E2.
Everything runs locally. The pinned Qwen3 weights may download if missing.

Look for `Update 40/40`, `Adapter reload verified`, and `E4 complete`.
Open the printed `summary.json` under
`results/training/<timestamp>-qwen3-dpo-e4-<suffix>/`. Check for
`experiment: E4`, `status: ok`, `reference.source_unchanged: true`,
`adapter_weights_changed: true`, and `reload.adapter_weights_match: true`.
The summary records the training order, validation loss and preference
scores, timings, and peak GPU memory. The same folder holds
`reference_scores.json` and the trained E4 `adapter/`. Stage 3.4 evaluates
the replies E4 generates on the shared development benchmark.

## Phase 3.3 — Train the query/value adapter and DPO beta variants

From the repository root, activate the verified environment once if needed.
Use the same reviewed data and original E2 run as the earlier phases. Run
these commands in order.

```powershell
.\.venv\Scripts\Activate.ps1
python -m training.sft --query-value --training-run results/training/20261227T173947-qwen3-4bit-e2-5987e03f
python -m training.dpo --full --beta 0.05 --training-run results/training/20261227T173947-qwen3-4bit-e2-5987e03f
python -m training.dpo --full --beta 0.5 --training-run results/training/20261227T173947-qwen3-4bit-e2-5987e03f
```

**Query/value-only SFT.** The command uses E2's exact Qwen3 base revision
and starts with a fresh adapter targeting `q_proj` and `v_proj`. It uses
the same 300 training examples, two passes, 75 updates, and 64 validation
examples as E2. Look for `Update 75/75`, `Adapter reload verified`, and
`E2-QV complete`. In the `qwen3-4bit-e2-qv` run summary, check
`experiment: E2-QV`, `status: ok`, and `reload.adapter_weights_match: true`.
The summary records the target layers, trainable parameter count, validation
loss, training time, and peak GPU memory for comparison with E2.

**DPO beta 0.05 and 0.5.** Each command loads the original E2 adapter and
uses the same frozen reference, training order, 160 training pairs, 40
updates, and 40 validation pairs as the beta 0.1 run. The first loss should
start near `0.693`. Look for `Update 40/40`, `Adapter reload verified`,
and `E4 beta 0.05 complete` or `E4 beta 0.5 complete`. In each
`qwen3-dpo-e4-beta-*` run summary, check the recorded `beta`, `status: ok`,
and that `reference.source_unchanged`, `adapter_weights_changed`, and
`reload.adapter_weights_match` are all true. Compare preference accuracy
and the score gap between replies across betas. Each beta scales the loss
differently.

Each command writes a new folder under `results/training/` with
`summary.json` and `adapter/`. The DPO folders also contain
`reference_scores.json`. Stage 3.4 scores the answers these three
checkpoints generate on the shared development benchmark.

## Phase 3.4 — Compare the four new checkpoints

From the repository root, activate the verified environment if needed.
Use the four completed training runs below, the saved E0, E2, and Luna
development runs, and the OpenAI key in `.env` for Terra.

```powershell
.\.venv\Scripts\Activate.ps1
python -m evaluation.compare_stage3 --allow-api `
  --e2-qv-run results/training/20261228T133128-qwen3-4bit-e2-qv-23a225aa `
  --e4-run results/training/20261227T222838-qwen3-dpo-e4-9aa209c2 `
  --beta-0.05-run results/training/20261228T134017-qwen3-dpo-e4-beta-0.05-7ca44201 `
  --beta-0.5-run results/training/20261228T134700-qwen3-dpo-e4-beta-0.5-42aa6726
```

Each checkpoint answers the same 25 general and 50 Sahara development
questions locally. The command verifies the prompts, answer keys, and
scoring settings against the saved runs. `--allow-api` permits up to 96
Terra reviews for the policy explanations and support replies. The command
reuses identical cached reviews.

Look for eight evaluations, two suites per checkpoint, followed by
`Stage 3 development comparison complete`. Open the printed `comparison.md`
under `results/evaluation/<timestamp>-stage3-dev-<suffix>/` for the seven
scorecard rows. `comparison.json` records the adapter checksums, judge,
scores, and run paths. Each new suite folder contains `summary.json` and
`cases.jsonl` with the individual replies and scores for Stage 3.5.
Use the completed comparison to fill the four pending rows in `results.md`.

## Phase 3.7 — Compare E4 and Luna on the frozen final questions

From the repository root, activate the verified environment if needed.
Use the locked E4 adapter from the completed beta 0.1 run and set
`OPENAI_API_KEY` in `.env` for Luna and Terra.

```powershell
.\.venv\Scripts\Activate.ps1
python -m evaluation.compare_final --allow-api
```

The command verifies the locked evaluator, adapter, and frozen files before
running. It sends the same 50 general questions and 100 Sahara cases to
local E4 and to GPT-6 Luna. `--allow-api` permits 150 Luna requests and up
to 100 Terra reviews. Identical Terra reviews reuse the judge cache.

Look for four evaluations, two per model, followed by
`Stage 3.7 final comparison complete`. Open the printed `comparison.md`
under `results/evaluation/<timestamp>-stage3-final-<suffix>/` for the
two-row scorecard. The companion `comparison.json` records the scores,
model IDs, locked fingerprints, and run paths. Each suite folder contains
`summary.json` and `cases.jsonl` with individual replies and scores.
Use those replies to record representative errors by task and put the
completed scorecard at the end of Stage 3.7 in `results.md`.

## Phase 4.1 — Verify AWS access in the CLI and Console

Use PowerShell on the RTX 5050 laptop with AWS CLI v2 and an authenticated
AWS profile for the pilot account. No Python environment is needed. These
checks are read-only and create no AWS resources or local files. The examples
use `us-east-1`, the region in the README cost estimate. If the pilot uses a
different region, replace `us-east-1` in both regional commands and select
that same region in the Console. If you use a named profile, add
`--profile YOUR_PROFILE` to each command after `aws --version`, replacing
`YOUR_PROFILE` with its name.

### Check the CLI identity

```powershell
aws --version
aws configure list
aws sts get-caller-identity --output json --no-cli-pager
```

Expect `aws-cli/2.x`, the active profile and configured region (if any),
and an identity response with `Account`, `Arn`, and `UserId`. In the AWS
Console, compare the account ID in the account menu with `Account` and
select the pilot region in the region picker. Resolve any account mismatch
before continuing. The explicit `--region` below selects the pilot region
even if the CLI default is different or unset.

If the CLI says the session expired and prompts you to run `aws login`,
complete that browser sign-in and rerun `aws configure list` and
`aws sts get-caller-identity --output json --no-cli-pager`.

### Check the instance offering and quota

```powershell
aws ec2 describe-instance-type-offerings --region us-east-1 --location-type availability-zone --filters "Name=instance-type,Values=g6.xlarge" --query 'InstanceTypeOfferings[].Location' --output json --no-cli-pager
aws service-quotas get-service-quota --region us-east-1 --service-code ec2 --quota-code L-DB2E81BA --query 'Quota.{Name:QuotaName,AppliedValue:Value}' --output json --no-cli-pager
```

- The first command lists Availability Zones where `g6.xlarge` is offered.
  Expect at least one zone. Live capacity is checked at launch.
- The second command displays the applied **Running On-Demand G and VT
  instances** quota. In the Console, open **Service Quotas → Amazon Elastic
  Compute Cloud (Amazon EC2)** and open that quota in the same region. Check
  the applied value and current utilization. One `g6.xlarge` needs at least
  **4 unused vCPUs**. If utilization is unavailable, record it as unknown.
  A quota below 4 vCPUs blocks the planned launch.

### Check billing access and report the result

In the Console, open **Billing and Cost Management → Bills** and check
whether the current month's billing view loads. Report the pilot region,
whether the CLI and Console accounts matched, the offered zones, the applied
quota and current usage if shown, and whether the billing view loaded. Include
any AWS error codes. Keep credentials and full account or role identifiers
out of shared results. Record the verified findings in [results.md](results.md).

## Phase 4.2 — Prepare the E4 deployment

### Verify the checkpoint on the laptop

From the repository root with the verified virtual environment active, run
the Stage 3.7 lock check. It verifies the evaluation files and both adapter
hashes. It uses existing local files and writes no run artifacts.

```powershell
python -c "from evaluation.compare_final import QWEN_REVISION, verify_protocol; adapter, _ = verify_protocol(); print('Stage 3.7 lock verified'); print('Qwen3 revision:', QWEN_REVISION); print('E4 adapter:', adapter)"
```

Expect `Stage 3.7 lock verified`, revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, and the adapter path under
`results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/adapter/`.
This establishes which files and model revision to use on EC2.

### Check and start the deployment on EC2 in Phase 4.4

After Phase 4.3, put [serve_e4.sh](deployment/serve_e4.sh) in `~/modellab`
on the Linux host and copy `adapter_config.json` and
`adapter_model.safetensors` from the verified laptop adapter into
`~/modellab/e4-adapter`. The host needs Docker with NVIDIA GPU access and
a driver compatible with the container's CUDA runtime. Use current Docker
Engine (28 or newer) for loopback port publishing. Keep port 8000 closed in
the EC2 security group and access it through Session Manager.
[Docker port publishing](https://docs.docker.com/engine/network/port-publishing/)

```bash
cd ~/modellab
bash serve_e4.sh --check ./e4-adapter
bash serve_e4.sh ./e4-adapter
```

`--check` should report `OK` for both files, the Qwen3 revision, and the
vLLM image tag. This confirms the adapter copy arrived intact. The next
command rechecks the files and starts the container in the foreground.
Docker pulls the image if needed, and vLLM caches the pinned Hugging Face
base in the `modellab-huggingface` volume on the host. The container is
removed when it exits. The cache stays on disk for a retry.

On a successful start, expect the vLLM logs to show bitsandbytes loading,
BF16, registration of the `e4` adapter, and the listening server. From the
laptop through the tunnel, `/v1/models` should include `e4`. Phase 4.4
requests must target `e4` with `temperature: 0` and `max_tokens: 128`.
A successful reply and two overlapping streams are the runtime checks.
The 4,096-token context limit is the starting point for the pilot. Record
the pulled image digest, loaded settings, and smoke results in [results.md](results.md).
