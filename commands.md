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
Compare the generated rows with the [recorded development scorecard](results.md#before-and-after-development-comparison).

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

### Add the original Qwen3 baseline to the frozen comparison

From the repository root with the verified environment active, run the
original Qwen3 without a trained adapter on the same final suites. These
commands use the locked base revision and reply cap. They need the local
GPU and cached Qwen3 weights. Each run saves `cases.jsonl` and `summary.json`
under `results/evaluation/` and prints its run folder.

```powershell
python -c "from evaluation.compare_final import QWEN_REVISION, MAX_NEW_TOKENS; from evaluation.run import run_evaluation; run_evaluation('qwen3', 'general_final', checkpoint='E0', revision=QWEN_REVISION, max_new_tokens=MAX_NEW_TOKENS)"
python -c "from evaluation.compare_final import QWEN_REVISION, MAX_NEW_TOKENS; from evaluation.run import run_evaluation; run_evaluation('qwen3', 'sahara_final', checkpoint='E0', revision=QWEN_REVISION, max_new_tokens=MAX_NEW_TOKENS)"
```

With approval for paid Terra reviews and `OPENAI_API_KEY` configured, replace
`GENERAL_RUN` and `RETAIL_RUN` with the two saved run folders. The command
checks the prompts against the locked final comparison, reuses exact cached
reviews, and permits up to 50 paid reviews on cache misses. Expect 50 scored
reviews and a new `e0-frozen-comparison` run folder with `comparison.json`
and `retail_reviewed_cases.jsonl`.

```powershell
python -m evaluation.review_final_e0 GENERAL_RUN RETAIL_RUN --allow-api
```

## Phase 4.1 — Verify AWS access

From laptop PowerShell, switch to `ModelLabEC2Operator` in the AWS Console
and select **US West (Oregon)**. Refresh the `modellab` profile when its
session expires. Expect an assumed-role ARN for `ModelLabEC2Operator`,
four offered zones, and at least 4 On-Demand G/VT vCPUs for one
`g6.xlarge`. These commands create no AWS resources.

```powershell
aws login --profile modellab --region us-west-2
aws sts get-caller-identity --profile modellab --region us-west-2 --output json --no-cli-pager
aws ec2 describe-instance-type-offerings --profile modellab --region us-west-2 --location-type availability-zone --filters Name=instance-type,Values=g6.xlarge --query 'sort(InstanceTypeOfferings[].Location)' --output json --no-cli-pager
aws service-quotas get-service-quota --profile modellab --region us-west-2 --service-code ec2 --quota-code L-DB2E81BA --query Quota.Value --output text --no-cli-pager
```

[Preflight results](results.md#stage-41--aws-preflight)

## Phase 4.2 — Prepare the E4 deployment

### Verify the checkpoint on the laptop

From the repo root with the venv active, check the Stage 3.7 files and
adapter hashes before copying the adapter. This creates no files.

```powershell
python -c "from evaluation.compare_final import QWEN_REVISION, verify_protocol; adapter, _ = verify_protocol(); print('Stage 3.7 lock verified'); print('Qwen3 revision:', QWEN_REVISION); print('E4 adapter:', adapter)"
```

Expect `Stage 3.7 lock verified`, revision
`cdbee75f17c01a7cc42f958dc650907174af0554`, and the adapter path under
`results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/adapter/`.

## Phase 4.3 — Prepare and launch the EC2 deployment

### Check the server's firewall

Oregon's `modellab-ec2` security group is `sg-0639022424962838a` in
default VPC `vpc-043de650f45030017`. Expect no inbound rules, IPv4
outbound access, and the `Project=ModelLab` tag. The operator uses the
[project IAM policy](deployment/ec2-operator-policy.json). This check
creates no resources or files.

```powershell
aws ec2 describe-security-groups --profile modellab --region us-west-2 --group-ids sg-0639022424962838a --query 'SecurityGroups[0].{Id:GroupId,Vpc:VpcId,Inbound:IpPermissions,Outbound:IpPermissionsEgress,Tags:Tags}' --output json --no-cli-pager
```

### Launch the instance

This command records how the Oregon instance was launched. The retained instance
is `i-0bca969f612aea13e` in `us-west-2c`. For a fresh launch, confirm at
least 4 unused On-Demand G/VT vCPUs, run from the repo root, and use a new
client token. Reuse the token when retrying that same request. The launch
creates one paid `g6.xlarge` and an encrypted 75 GiB gp3 boot volume.
Expect an instance ID, `pending`, and the zone EC2 chose.

```powershell
aws ec2 run-instances --profile modellab --region us-west-2 --image-id ami-02840b44c5fe7bfae --instance-type g6.xlarge --count 1 --security-group-ids sg-0639022424962838a --associate-public-ip-address --iam-instance-profile Name=ModelLabEC2SessionRole --metadata-options HttpTokens=required --block-device-mappings 'DeviceName=/dev/sda1,Ebs={VolumeSize=75,VolumeType=gp3,Encrypted=true,DeleteOnTermination=true}' --user-data file://deployment/enable_ssm.sh --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=modellab-e4-oregon},{Key=Project,Value=ModelLab}]' 'ResourceType=volume,Tags=[{Key=Project,Value=ModelLab}]' --client-token modellab-e4-oregon-01 --query 'Instances[0].{InstanceId:InstanceId,State:State.Name,Zone:Placement.AvailabilityZone}' --output json --no-cli-pager
```

### Verify readiness

The commands use the current Oregon instance ID. The commands check power state,
EC2 health, and Systems Manager registration. Expect `running`, `ok` for
the reported EC2 checks, and `Online` for Systems Manager. Repeat any checks
still pending. Console: **EC2 → Instances → modellab-e4-oregon → Status checks**.
These checks create no files.

```powershell
aws ec2 describe-instances --profile modellab --region us-west-2 --instance-ids i-0bca969f612aea13e --query 'Reservations[0].Instances[0].State.Name' --output text --no-cli-pager
aws ec2 describe-instance-status --profile modellab --region us-west-2 --instance-ids i-0bca969f612aea13e --query 'InstanceStatuses[0].{System:SystemStatus.Status,Instance:InstanceStatus.Status,Disk:AttachedEbsStatus.Status}' --output json --no-cli-pager
aws ssm describe-instance-information --profile modellab --region us-west-2 --filters 'Key=InstanceIds,Values=i-0bca969f612aea13e' --query 'InstanceInformationList[].{Ping:PingStatus,Platform:PlatformName}' --output table --no-cli-pager
```

### Smoke-test Linux and Python

Open **EC2 → Instances → modellab-e4-oregon → Connect → Session Manager**.
Verify the L4 and create `~/modellab/hello_world.py` on EBS. Expect
`NVIDIA L4` and `Hello from ModelLab on EC2!`.

```bash
nvidia-smi
mkdir -p ~/modellab
printf '%s\n' 'print("Hello from ModelLab on EC2!")' > ~/modellab/hello_world.py
python3 ~/modellab/hello_world.py
```

### Stop and restart the EC2 instance

From laptop PowerShell, stop to pause compute charges while keeping EBS.
Expect `stopping`, then `stopped` in the state check above. Start to resume
the same instance. Expect `pending`, then `running`, and reconnect once
Systems Manager is `Online`. Neither command creates local files.
Console: **EC2 → Instances → Instance state → Stop instance / Start instance**.

```powershell
aws ec2 stop-instances --profile modellab --region us-west-2 --instance-ids i-0bca969f612aea13e --query 'StoppingInstances[0].CurrentState.Name' --output text --no-cli-pager
aws ec2 start-instances --profile modellab --region us-west-2 --instance-ids i-0bca969f612aea13e --query 'StartingInstances[0].CurrentState.Name' --output text --no-cli-pager
```

## Phase 4.4 — Start vLLM and smoke-test the endpoint

### Check Docker on EC2

In the EC2 Session Manager shell, expect a running Docker Engine 28 or newer.
The pull caches the image on EBS. Record the repository digest and expect
the GPU probe inside the container to show `NVIDIA L4`.

```bash
sudo docker version --format '{{.Server.Version}}'
sudo docker pull docker.io/vllm/vllm-openai:v0.24.0
sudo docker image inspect docker.io/vllm/vllm-openai:v0.24.0 --format '{{index .RepoDigests 0}}'
sudo docker run --rm --gpus device=0 --entrypoint nvidia-smi docker.io/vllm/vllm-openai:v0.24.0
```

### Recover from a full Docker disk

On EC2, check free blocks and file entries, and identify the root device.
Use the resize below if `/var/lib/containerd` is on the full EBS root disk.

```bash
df -hT /var/lib/containerd /
df -i /var/lib/containerd
lsblk -o NAME,SIZE,FSTYPE,MOUNTPOINTS
```

In PowerShell, find the root `Volume` ID for `RootDevice`. Replace
`VOLUME_ID` in the next two commands. Increase the disk to 150 GiB, then
wait for `optimizing` or `completed` before growing the Linux filesystem.
This increases storage billing and creates no local files.

```powershell
aws ec2 describe-instances --profile modellab --region us-west-2 --instance-ids i-0bca969f612aea13e --query 'Reservations[0].Instances[0].{RootDevice:RootDeviceName,Disks:BlockDeviceMappings[].{Device:DeviceName,Volume:Ebs.VolumeId}}' --output json --no-cli-pager
aws ec2 modify-volume --profile modellab --region us-west-2 --volume-id VOLUME_ID --size 150 --query 'VolumeModification.{State:ModificationState,TargetGiB:TargetSize}' --output json --no-cli-pager
aws ec2 describe-volumes-modifications --profile modellab --region us-west-2 --volume-ids VOLUME_ID --query 'VolumesModifications[0].{State:ModificationState,TargetGiB:TargetSize}' --output json --no-cli-pager
```

If `lsblk` shows a 150 GiB `/dev/nvme0n1` with `/` on its smaller ext4
partition `/dev/nvme0n1p1`, grow the partition and filesystem. Expect
`CHANGED` and a larger filesystem with free space. Retry the image pull
before inspecting the digest or running the container GPU check.

```bash
sudo env TMPDIR=/dev/shm growpart /dev/nvme0n1 1
sudo resize2fs /dev/nvme0n1p1
df -hT /var/lib/containerd
```

[AWS EBS filesystem resize](https://docs.aws.amazon.com/ebs/latest/userguide/recognize-expanded-volume-linux.html)

### Open the private tunnel from the laptop

Install the [Windows Session Manager plugin](https://docs.aws.amazon.com/systems-manager/latest/userguide/install-plugin-windows.html)
if needed. From laptop PowerShell, check its version and open the tunnel.
The command targets the Oregon instance. Expect `Port 8000
opened` or `Waiting for connections`. Leave this terminal open.

```powershell
session-manager-plugin --version
aws ssm start-session --profile modellab --region us-west-2 --target i-0bca969f612aea13e --document-name AWS-StartPortForwardingSession --parameters 'portNumber=8000,localPortNumber=8000'
```

### Copy the script and verified adapter through the tunnel

In a second laptop PowerShell at the repo root, package the Stage 4.2 files
into `%TEMP%\modellab-e4.tar.gz`. The archive has the serving script and
two adapter files.

```powershell
tar.exe -czf "$env:TEMP/modellab-e4.tar.gz" deployment/serve_e4.sh -C results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/adapter adapter_config.json adapter_model.safetensors
```

In the EC2 shell, start a one-upload receiver on loopback. Expect
`Waiting for adapter archive`. The receiver saves `~/modellab/e4.tar.gz`
and exits after the transfer.

```bash
mkdir -p ~/modellab/e4-adapter
cd ~/modellab
python3 - <<'PY'
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

class Upload(BaseHTTPRequestHandler):
    def do_POST(self):
        size = int(self.headers.get('Content-Length', '0'))
        if not 0 < size <= 128 * 1024**2:
            self.send_error(413)
            return
        archive = self.rfile.read(size)
        if len(archive) != size:
            self.send_error(400)
            return
        Path('e4.tar.gz').write_bytes(archive)
        self.send_response(201)
        self.end_headers()
        self.wfile.write(b'Archive received\n')

with HTTPServer(('127.0.0.1', 8000), Upload) as server:
    print('Waiting for adapter archive', flush=True)
    server.handle_request()
PY
```

From the second PowerShell, send the archive through the tunnel. Expect
`Archive received`.

```powershell
curl.exe --fail --show-error --data-binary "@$env:TEMP/modellab-e4.tar.gz" http://127.0.0.1:8000/
```

### Start vLLM on EC2

Extract the three files and verify both adapter hashes. Start vLLM after
both show `OK`. Docker creates `modellab-huggingface` for the base-model
cache. Expect the logs to show bitsandbytes, BF16, `e4`, and readiness.

```bash
cd ~/modellab
tar -xzf e4.tar.gz --strip-components=1 deployment/serve_e4.sh
tar -xzf e4.tar.gz -C e4-adapter adapter_config.json adapter_model.safetensors
bash serve_e4.sh --check ./e4-adapter
sudo bash serve_e4.sh ./e4-adapter
```

If an earlier copy of the script ran out of GPU memory during CUDA graph
capture, update that copy on EC2 and retry with a smaller cache budget.
Expect `gpu_memory_utilization: 0.75` in the startup arguments.

```bash
cd ~/modellab
sed -i '/--gpu-memory-utilization/! s/--max-model-len 4096/--max-model-len 4096 --gpu-memory-utilization 0.75/' serve_e4.sh
grep -n -- '--gpu-memory-utilization' serve_e4.sh
sudo bash serve_e4.sh ./e4-adapter
```

### Smoke-test from the laptop

From the second PowerShell at the repo root with the venv active, check that
`e4` is listed, one request returns text, and two streams produce overlapping
text chunks. This creates no run files. Record the output in [results.md](results.md).

```powershell
python -m checks.check_ec2_endpoint
```

## Phase 4.5 — Compare hosted E4 with the laptop development run

With vLLM serving `e4`, the Oregon tunnel open, and the venv active, run
from the repo root. This sends the first case from each of the four Sahara
tasks using the saved prompts and scores them against the same answer keys.
`--allow-api` permits up to two Terra reviews on a cache miss. Set
`OPENAI_API_KEY` in `.env` if required.

```powershell
python -m evaluation.compare_hosted --examples-per-task 1 --allow-api
```

Expect `Evaluating 4 Sahara development cases on e4` and `Saved 4/4 case
records`. The new folder under `results/evaluation/` contains `cases.jsonl`,
`summary.json`, and `comparison.md`. Check `errors` in `summary.json`
before interpreting scores. Omit `--examples-per-task 1` to run all 50 after
the four-case check passes.

## Phase 4.6 — Compare hosted E4 on the frozen Sahara set

With the Stage 4.5 vLLM settings, the Oregon tunnel open, and the venv
active, run from the repo root. This verifies the Stage 3.7 lock, sends
all 100 Sahara cases to EC2, and compares the scores with saved laptop E4
and Luna results. `--allow-api` permits up to 50 Terra reviews on cache
misses using `OPENAI_API_KEY` from `.env`.

```powershell
python -m evaluation.compare_hosted --dataset sahara_final --allow-api
```

Expect `Evaluating 100 Sahara held-out cases on e4` and `Saved 100/100
case records`. The new `results/evaluation/…-ec2-e4-sahara_final-…/` folder
contains the hosted `cases.jsonl`, `summary.json`, and three-model
`comparison.md`. Check that `summary.json` shows `errors: []`.

## Phase 4.7 — Benchmark hosted E4 and Luna under load

Run in laptop PowerShell from the repo root with the venv active, vLLM
serving `e4`, the Oregon tunnel open, and `OPENAI_API_KEY` in `.env` for
Luna. The benchmark streams identical ticket-label and extraction prompts
to both endpoints, checks replies automatically, and saves token usage.
It makes no Terra requests.

Start with four prompts per level at concurrency 1 and 2. Expect four
measured replies per endpoint per level. `--allow-api` permits up to
10 Luna calls including two warm-ups. Use this run to verify the setup.

```powershell
python -m benchmarks.compare_serving --cases-per-task 2 --concurrency 1 2 --allow-api
```

Run the full 50-prompt workload at concurrency 1, 2, 4, 8, and 16. Expect
50 measured requests per endpoint per level and up to 252 Luna calls
including warm-ups. The evaluation targets are p95 first text within 1 s, p95
last text within 3 s, and at most 1% failed replies.
Repeated passes reuse prompts and can benefit from cached input.

```powershell
python -m benchmarks.compare_serving --allow-api
```

To probe higher EC2 loads, use the sweep below. It sends 500 measured
requests per level. Use the results to bracket the load where EC2 misses
the targets.

```powershell
python -m benchmarks.compare_serving --provider ec2 --concurrency 50 75 100 --passes 10
```

Confirm the highest passing load with a longer run. Replace
`PASSING_CONCURRENCY` and `PASSES` with the chosen level and enough 50-case
passes for the measured rate to keep the server busy for about two minutes.
Check actual duration and targets in the summary.

```powershell
python -m benchmarks.compare_serving --provider ec2 --concurrency PASSING_CONCURRENCY --passes PASSES
```

Each run creates `requests.jsonl`, `summary.json`, and `comparison.md`
under `results/benchmarks/`. Expect first- and last-text p50/p95, completed
replies per second, failures, correct replies, and token totals. Warm-ups
are recorded separately. Record the sustained result in [results.md](results.md).

Probe 200, 300, and 500 concurrent EC2 requests with a 30-second submission
window per level, then let outstanding replies finish. This saves only
`summary.json` and `comparison.md`. The runner saves the active level before
starting it and skips higher loads if an endpoint check fails. A latency
target miss alone is recorded without stopping the sweep.

```powershell
python -m benchmarks.compare_serving --provider ec2 --concurrency 200 300 500 --duration-seconds 30 --summary-only
```

Compare EC2 and Luna at 125, 150, and 175 concurrent requests. Each level
runs EC2 first, then Luna, with 30 seconds of submissions per provider.
Expect six summary rows and no per-request file. Luna calls are paid.
Check for HTTP `429` in `summary.json` if Luna reports failures.

```powershell
python -m benchmarks.compare_serving --provider both --concurrency 125 150 175 --duration-seconds 30 --summary-only --allow-api
```

## Phase 5.2 — Regenerate research figures

From the repository root, activate the Python 3.12 environment and install the plotting dependency once. Figure generation reads saved runs on disk. It needs no GPU or hosted API credentials.

```powershell
python -m pip install matplotlib==3.11.2
python visuals/visualizations.py
```

Expect a `Saved` line for each figure. The script writes vector exports to `visuals/svg/` and 300 dpi previews to `visuals/png/`. Run the same command to regenerate both formats. [Benchmark figure](results.md#stage-52--reproducible-figures) · [Paper and supporting figures](results.md#stage-53--paper-figures)

## Publish the E4 adapter on Hugging Face

From the repository root on the laptop, use the [activated project environment](#create-and-activate-the-environment), the local E4 checkpoint, and a Hugging Face account with write access to the destination namespace. Replace `your-hf-namespace` with your Hub username or organization. The upload itself needs no GPU. [Hub CLI reference](https://huggingface.co/docs/huggingface_hub/en/package_reference/cli)

### Stage and check the files

Copy the E4 weights, adapter config, and model card into a staging folder under `%TEMP%`. Check the two hashes against the [selected checkpoint record](results.md#stage-36--selected-checkpoint-and-final-evaluation-settings). The listing should contain exactly the three release files.

```powershell
New-Item -ItemType Directory -Path "$env:TEMP/modellab-e4-release" -Force
Copy-Item -Path 'results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/adapter/adapter_config.json','results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/adapter/adapter_model.safetensors','deployment/huggingface/e4/README.md' -Destination "$env:TEMP/modellab-e4-release"
Get-ChildItem -Force -LiteralPath "$env:TEMP/modellab-e4-release"
Get-FileHash -Algorithm SHA256 -Path "$env:TEMP/modellab-e4-release/adapter_config.json","$env:TEMP/modellab-e4-release/adapter_model.safetensors" | Format-List Hash,Path
```

### Create, upload, and verify the model repo

In the staged model card, replace `your-hf-namespace` with the publisher's namespace and set the chosen adapter license in the YAML metadata. Include any files required by that license. Run `hf auth login` with a [write-capable token](https://huggingface.co/settings/tokens) the first time. `hf auth whoami` should show the intended publisher. Use `hf repos create` once per new model repo. The upload creates a Hub commit and prints the destination URL.

```powershell
hf auth login
hf auth whoami
hf repos create your-hf-namespace/modellab-qwen3-4b-e4-sft-dpo --public
hf upload your-hf-namespace/modellab-qwen3-4b-e4-sft-dpo "$env:TEMP/modellab-e4-release" . --commit-message "Release the ModelLab E4 adapter"
```

Open the model page in a signed-out browser to check that the card and files are publicly accessible. The commands below download the original E4 release to `%TEMP%` without sending the saved login token. For a future release, substitute the repo ID and full commit SHA from the upload. Compare the downloaded hashes with the staged files. On the laptop, run the [model card loading example](deployment/huggingface/e4/README.md#load-the-adapter) with that repo and commit. Expect a generated reply. Record the verified Hub URL and commit in [results.md](results.md#e4-release-status), and link the public model from [README.md](README.md#model-weights).

```powershell
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
hf download rogerqiu77/modellab-qwen3-4b-e4-sft-dpo --revision ddb2dca041f7badbdb3ae8eecab9ca6d194b569b --local-dir "$env:TEMP/modellab-e4-verify"
Remove-Item Env:HF_HUB_DISABLE_IMPLICIT_TOKEN
Get-FileHash -Algorithm SHA256 -Path "$env:TEMP/modellab-e4-verify/adapter_config.json","$env:TEMP/modellab-e4-verify/adapter_model.safetensors" | Format-List Hash,Path
```

### Repeat for a future release

Select the evaluated checkpoint, verify its weights and config, and stage its adapter files with an updated model card in a fresh folder. Record the training run, pinned base revision, and inference settings. For another version of the same model, upload to the existing repo and record the new commit SHA alongside the old one so earlier releases remain reproducible. Use a separate repo for a separately named model. Repeat the download and inference checks for every release.

## Publish the Sahara dataset on Hugging Face

Run from the repository root on the laptop with the project environment active and write access to the destination Hugging Face namespace. The staging command creates a fresh folder under `%TEMP%` with 18 files, including the [dataset card](deployment/huggingface/sahara/README.md), original Sahara inputs and manifests, retailer policies and schemas, and two evaluation files formatted for the Hub viewer. Review the staged file list and provenance before uploading. Use a fresh folder name for a later release.

```powershell
python -m deployment.huggingface.stage_sahara --output "$env:TEMP/modellab-sahara-release-v1"
Get-ChildItem -LiteralPath "$env:TEMP/modellab-sahara-release-v1" -Recurse -File
hf auth whoami
```

Run `hf repos create` only for a new dataset repo. The upload prints the URL and commit. For updates, reuse the existing repo and update the commit message.

```powershell
hf repos create rogerqiu77/modellab-sahara --repo-type dataset --public
hf upload rogerqiu77/modellab-sahara "$env:TEMP/modellab-sahara-release-v1" . --repo-type dataset --commit-message "Release ModelLab Sahara dataset v1.0"
```

Open the [dataset page](https://huggingface.co/datasets/rogerqiu77/modellab-sahara) signed out and check the `sft`, `dpo`, and `evaluation` configurations. The expected split counts are 300/64, 160/40, and 50/100. These commands download and verify the original release in `%TEMP%` without the saved token. For a future release, substitute its commit and record it alongside E4 in [results.md](results.md#sahara-dataset-release).

```powershell
$env:HF_HUB_DISABLE_IMPLICIT_TOKEN = '1'
hf download rogerqiu77/modellab-sahara --repo-type dataset --revision 30e54d06d8a83cc66bbd10e8cea125b17ca145a2 --local-dir "$env:TEMP/modellab-sahara-verify-v1"
hf cache verify rogerqiu77/modellab-sahara --repo-type dataset --revision 30e54d06d8a83cc66bbd10e8cea125b17ca145a2 --local-dir "$env:TEMP/modellab-sahara-verify-v1"
Remove-Item Env:HF_HUB_DISABLE_IMPLICIT_TOKEN
```
