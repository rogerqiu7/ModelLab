# ModelLab

**Small-language-model benchmarking, knowledge distillation, parameter-efficient post-training, and inference economics**

ModelLab is a local-first research and engineering project investigating whether very small open-weight language models can be specialized for realistic business tasks and become competitive alternatives to proprietary LLM APIs in quality, latency, and cost.

The project uses Python, PyTorch, Hugging Face Transformers, PEFT, and TRL. The project uses hosted APIs for external benchmarking and teacher-generated training data, followed by a focused AWS ECS deployment experiment for the selected student model.

**Independent research paper:** *Small Models, Big Savings? Evaluating Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Open-Weight LLMs*

**Project status:** Qwen3-4B-Instruct-2507 is the selected student. All five trained checkpoints completed the shared development benchmark. Next, review the individual replies before selecting the checkpoint for the frozen final evaluation. [Stage 3 development results](results.md#stage-34--shared-development-benchmark) · [Selection scorecard](results.md#before-and-after-development-comparison)

## 1. Research objectives

**Primary research question:** Can a compact open-weight model trained locally through knowledge distillation and post-training achieve competitive e-commerce customer support performance compared with GPT-6 Luna while reducing inference cost and latency?

The business motivations are:

- **Unit economics at scale:** Explore whether fixed-cost self-hosted infrastructure can offer lower cost per request than proprietary per-token APIs at sufficient traffic and utilization. Compute, scaling, maintenance, and training costs still apply.
- **Lower latency:** Investigate whether small models and shorter specialized prompts improve response time and throughput for real-time business workflows.
- **Data privacy and infrastructure control:** Investigate how self-hosting inference within a company's private cloud network can reduce third-party data exposure, subject to network, access, logging, and retention controls.

| Research question | Investigation |
|---|---|
| How do compact instruction-tuned models compare? | Benchmark three Qwen checkpoints, SmolLM2, Gemma, and Granite against GPT-6 Luna and DeepSeek V4 Pro. |
| Does fine-tuning on reviewed teacher answers improve specialized performance? | Compare the original student with the teacher-response SFT checkpoints. |
| What does preference optimization add? | Continue the standard QLoRA checkpoint with DPO and compare with its starting checkpoint. |
| Which adaptation choices matter? | Compare QLoRA adapter layers and DPO beta while holding the 4-bit setup fixed. |
| Does specialization cause regressions? | Evaluate checkpoints on general capabilities and new or modified retailer policies. |
| When is self-hosting more economical? | Compare AWS ECS compute and supporting costs with Luna API usage across request volumes and concurrency levels. |

These are research hypotheses, not assumed benefits or universal claims. Report negative results, trade-offs, limitations, and the conditions under which each approach works.

## 2. Implementation roadmap

### Stage 1 — Model exploration and evaluation

1. **Stage 1.1 — Environment and smoke tests**
   - Retain existing local GPU, CUDA, bitsandbytes, model-access, quantization, and inference walkthroughs.
   - Use the OpenAI Python SDK and read `OPENAI_API_KEY` and `DEEPSEEK_API_KEY` from a gitignored `.env` file. Track an empty `.env.example` template.
   - Create the OpenAI Luna client and the DeepSeek client (base URL `https://api.deepseek.com`).
   - Run one short, synthetic prompt against `gpt-6-luna` and `deepseek-v4-pro` to confirm authentication, model access, response parsing, timing, and usage reporting.
   - Keep paid smoke tests opt-in; document commands, expected output, and troubleshooting in commands.md. Record observed responses rather than inventing results.
2. **Stage 1.2 — Inference profiling.** Reuse the local model loader, chat formatting, and generation profiler to time repeated replies and record GPU memory. Share the Luna and DeepSeek request code with the smoke checks, including timeouts, errors, and token usage.
3. **Stage 1.3 — Define the fictional retailer tasks.** Document Sahara's policies, ticket labels, extraction format, and worked examples. [Task definitions](data/retailer/tasks.md)
4. **Stage 1.4 — Create evaluation datasets.** Prepare 50 Sahara and 25 general development cases, and freeze 100 Sahara and 50 general final cases. Check reference answers against their source facts or policy and record counts and fingerprints in the [evaluation manifest](data/evaluation/manifest.json).
5. **Stage 1.5 — Evaluate candidate replies.** Build shared prompts and score local and hosted replies against the same answer keys. Save per-case results and support optional GPT-6.1 Terra review for open-ended answers. [Evaluation commands](commands.md#phase-15--evaluation-runner)
6. Benchmark the six local candidates, Luna, and DeepSeek on the same development cases. Build each Sahara business request from the task template, applicable policy excerpts, and case facts. Record quality, inference performance, and API usage and estimated cost. The local development results led to the selection of Qwen3-4B-Instruct-2507. Luna results are for evaluation only.
7. Export per-example results, comparison tables, and charts. Reserve final held-out benchmarks for locked configurations.

**Completion gate:** Local checks and both paid API smoke tests pass or documented blockers are resolved. All eight models have inspectable development results, and the final test sets are frozen.

### Stage 2 — Knowledge distillation and fine-tuning

1. Use Qwen3-4B-Instruct-2507 with 4-bit QLoRA for all training experiments. Use the Stage 1 scorecard for 4-bit E0 and record the exact model revision for the matched checkpoint comparison. [Adapter training pilot results](results.md#stage-21--adapter-training-pilot)
2. Prepare the Sahara training and validation cases. Use the case facts, policies, and reference answers to review DeepSeek's drafts, and export DPO pairs from their respective case splits. [Training data results](results.md#stage-22--sahara-training-data)
3. Run the short QLoRA pilot on the reviewed Sahara cases to check answer masking, validation, memory, runtime, and adapter reload. [Sahara pilot results](results.md#stage-23--qlora-pilot-with-reviewed-sahara-cases)
4. Train E2 on all 300 reviewed Sahara examples using 4-bit QLoRA with adapters on all supported linear layers. [Full E2 training command](commands.md#phase-24--full-e2-qlora-training)
5. Save and reload adapters, record validation loss, and compare E2 against E0 on the same 75 development questions using the shared evaluator. [E0 vs. E2 comparison command](commands.md#phase-25--compare-e0-and-e2-on-development-questions)
6. Review the paired replies for task improvements, general regressions, and remaining mistakes. [Case-level findings](results.md#stage-26--what-changed-in-the-replies)

**Completion gate:** E2 has comparable development results against E0, validation results, and resource measurements. Its adapter reloads successfully.

### Stage 3 — Preference optimization and controlled experiments

1. Validate DPO preferences and frozen reference behavior in a four-update pilot. [DPO pilot command](commands.md#phase-31--check-the-preference-pairs-and-pilot-dpo)
2. Continue the standard E2 adapter with DPO at beta 0.1 to produce E4. Use the frozen E2 checkpoint as the DPO reference. [E4 training command](commands.md#phase-32--train-e4-with-dpo)
3. Run a query/value-only SFT variant from E0 and two additional DPO runs from the standard E2 adapter at beta 0.05 and 0.5. [Variant training commands](commands.md#phase-33--train-the-queryvalue-adapter-and-dpo-beta-variants)
4. Compare all five trained checkpoints with E0 on the same development cases, prompts, and scoring rules. Use validation results to check training progress. [Development comparison command](commands.md#phase-34--compare-the-four-new-checkpoints) · [Stage 3 selection scorecard](results.md#before-and-after-development-comparison)
5. Analyze errors, general-capability regressions, uncertainty, and selected model internals.
6. Select the deployable student using predefined quality, efficiency, and feasibility criteria. Run the student locally and call Luna through its API on the same development cases. Give both models the same case facts, current policy excerpts, and output requirements. Use independently scored student results to configure the student. Finalize the quality comparison protocol before opening the held-out sets.

**Completion gate:** The checkpoint matrix, controlled comparisons, ablation results, and chosen production candidate are documented and reproducible.

### Stage 4 — Cloud inference and economic evaluation

1. **Before AWS deployment, run the held-out quality comparison.** Lock the checkpoints, prompts, generation settings, local precision, and scoring protocol based on development data. Run the predeclared benchmarks for all six local candidates, the core post-training checkpoints, and both API references. Run the selected student locally and compare it with GPT-6 Luna over its API using the same held-out cases, policy excerpts, order facts, and output requirements. Report scores and representative errors by task.
2. Package the selected student as an inference-only artifact. Merge or load adapters as supported by the serving runtime and check export and any deployment quantization on development cases. Build a small FastAPI service that loads the model at startup and reports timing and usage. Use a CPU-compatible runtime where feasible.
3. Build the Docker image, push it to ECR, and deploy one always-on ECS service. Start with CPU-based ECS Fargate if development profiling meets latency and throughput needs. Use ECS on EC2 with GPU acceleration only if justified. Record the task size, region, precision, and serving configuration.
4. Configure private networking and restricted access, minimal necessary logging, CloudWatch metrics, health checks, and cost monitoring. Do not send real sensitive data to the prototype.
5. **After AWS deployment, compare the serving setups.** Use development cases to finalize the deployed student's concise instructions and Luna's concise, cache-friendly task templates. Give both the same applicable current policy excerpts, order facts, and output requirements. Lock both prompt and serving configurations before the final endpoint runs.
6. Re-evaluate the exported ECS student and Luna on the same held-out business cases. Compare the deployed student's scores with its local scores to check for changes after export, deployment quantization, or changes to the instructions.
7. Load-test the ECS endpoint and the Luna API from the same test client, using the same case mix, concurrency levels, and output requirements. Measure end-to-end reply time (p50 and p95), time to first token where supported, throughput, failures, and sustainable capacity.
8. Record Luna's reported uncached input, cached input, cache-write usage where applicable, and billable output. Record AWS resource use and pricing assumptions. Estimate monthly costs at several traffic levels and compare cost per request and cost per correct response. Track teacher generation and training costs separately from ongoing serving costs.
9. Analyze break-even traffic, quality/latency constraints, utilization, scaling, and data flow. Report when Luna wins, when self-hosting wins, and when neither meets the predefined quality criteria.
10. Save results, billing estimates, deployment instructions, and manifests. Shut down paid research infrastructure after the approved measurement window; do not leave it running for a full month just to estimate monthly costs.

**Completion gate:** A working ECS endpoint has been compared with Luna under reproducible quality and load tests. Cost assumptions, capacity, privacy boundaries, and limitations are documented. Paid research infrastructure is cleaned up.

### Stage 5 — Research publication and visualization

1. Review related work on knowledge distillation, small-model adaptation, quantization, preference optimization, and LLM inference economics; position the contribution against existing research.
2. Generate final quality, training, ablation, latency, cost, and break-even figures from saved results.
3. Build the GPU-free localhost dashboard and optional separate playground.
4. Write the independent paper: *Small Models, Big Savings? Evaluating Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Open-Weight LLMs*.
5. Document methodology, model/provider versions, dataset provenance, experimental conditions, uncertainty, reproducibility, and limitations. Publish permitted datasets, adapters/configurations, and results; respect all licenses and provider terms.
6. Update the README, usage instructions, screenshots, paper link, and measured resume bullets.
7. Prepare and submit the preprint to arXiv, including any required account/endorsement steps. Do not claim peer review merely because a preprint is posted.

**Completion gate:** The paper, code, permitted artifacts, dataset manifests, results, and dashboard are independently inspectable. Every numerical claim corresponds to a recorded run or clearly labeled cost estimate. Report arXiv submission or posting status accurately.

## 3. Environment and scope

| Item | Plan |
|---|---|
| Language | Python |
| Frameworks | PyTorch, Hugging Face Transformers, Datasets, PEFT, TRL |
| Quantization | bitsandbytes, including NF4 where compatible |
| External APIs | OpenAI and DeepSeek via the OpenAI Python SDK |
| Evaluation | Python, scikit-learn, deterministic scorers, independent LLM-as-a-Judge |
| Results | JSON/JSONL/CSV, charts, loss and profiling logs |
| Dashboard | HTML, CSS, JavaScript, Chart.js, lightweight Python localhost server |
| Development environment | Windows, CUDA |
| Cloud inference | Docker, ECR, ECS, FastAPI, CloudWatch |
| Experiment tracking | Local files first; Weights & Biases optional |

### Local development computer

All local development, data preparation, training, inference, and evaluation run on the **Alienware 16 Aurora laptop (AC16250)**. It also serves as the client for hosted API and ECS tests.

| Component | Specification |
|---|---|
| Operating system | Windows 11 Home 26H2, 64-bit |
| CPU | Intel Core 7 240H, 10 cores (6 performance and 4 efficiency), 16 threads |
| Discrete GPU | NVIDIA GeForce RTX 5050 Laptop GPU, 8 GB GDDR7 |
| Integrated graphics | Intel Graphics |
| System memory | 16 GB DDR5 |
| Storage | 512 GB SK hynix PVC10 NVMe SSD |

Record the software environment with each run. [Verified local environment](results.md#verified-local-environment)

Use one GPU-resident model at a time, short input/output sequences, and small physical batches. Run compatibility and memory pilots first. Pin compatible dependency versions and model revisions after validation. Do not silently substitute models or training settings.

Train the student locally. Use hosted APIs for Luna and DeepSeek; do not download, train, or self-host the teacher. Deploy only the selected student to an always-on ECS service for the final research experiment.

Full-model training, large-scale RLHF/GRPO, pretraining from scratch, Lambda, Kubernetes, RAG, vector databases, and agent orchestration are outside scope.

## 4. Model selection

### 3.1 Benchmarking models

| Model | Developer | Approximate parameters | Model ID |
|---|---|---:|---|
| Qwen2.5-0.5B-Instruct | Alibaba Qwen | 0.49B | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| Qwen2.5-1.5B-Instruct (`qwen2`) | Alibaba Qwen | 1.54B | [Qwen/Qwen2.5-1.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct) |
| Qwen3-4B-Instruct-2507 (`qwen3`) | Alibaba Qwen | 4.0B | [Qwen/Qwen3-4B-Instruct-2507](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507) |
| SmolLM2-360M-Instruct | Hugging Face | 0.36B | [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |
| Gemma 3 270M IT | Google DeepMind | 0.27B | [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) |
| Granite 4.0 350M | IBM | 0.35B | [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m) |

These are instruction-tuned starting checkpoints, not pretraining-only base models. Evaluate each original checkpoint before ModelLab training. Qwen also serves as the local smoke model, but its full benchmark is run only once per benchmark condition. Measure exact parameter counts from the loaded models.

For the local comparison, use text-only inputs, native chat templates, direct-answer/non-thinking modes where applicable, comparable 4-bit loading on the same GPU, semantically identical prompts, and a shared output-length budget. Record realized token counts, effective precision, CPU offload, decoding settings, and software versions. Flag incompatible runs rather than concealing differences.

Gemma access may require agreeing to its Hugging Face license terms. Respect all model licenses and access requirements.

### 3.2 External reference models

| Model | API model ID | Role |
|---|---|---|
| GPT-6 Luna | `gpt-6-luna` | Low-cost commercial baseline and final API competitor |
| DeepSeek V4 Pro | `deepseek-v4-pro` | High-capability benchmark and distillation teacher |

Use separate API clients and credentials through the OpenAI SDK. Benchmark both models on the same evaluation tasks as the local models. Pin model versions where available and record returned model identifiers, provider, timestamp, generation settings, reasoning mode, and token usage. Do not assume either API model is an upper bound on every task.

For quality comparisons, provide equivalent operative business information and response constraints. Use native interfaces, document differences in reasoning modes and tokenization, and avoid claiming a shared token limit produces identical computation across models.

GPT-6 Luna is used for comparative evaluation only. Do not use OpenAI outputs, labels, scores, corrections, or data-selection signals to train or develop the student. DeepSeek's API terms permit model distillation, subject to applicable terms and law; verify and document the terms in effect when generating the training data.

### 3.3 Selecting the post-training model

**Selected student:** `Qwen/Qwen3-4B-Instruct-2507` (`qwen3`) led the local models in the development benchmark. [Development benchmark results](results.md#scores)

E0 is the original Qwen3 before Sahara fine-tuning. In evaluation, it receives the same prompts as the trained checkpoints, including the supplied case facts and applicable Sahara policy excerpts. Both SFT runs start from E0, and the DPO runs continue from the standard SFT checkpoint, E2. Compare every checkpoint on the same cases, scoring rules, and 4-bit inference setup. Aim to improve Sahara performance, preserve general ability, and match or exceed Luna on the held-out Sahara tasks.

### 3.4 Model inspection and inference profiling

Inspect each local model's architecture, layer count, attention and feed-forward projections, hidden dimensions, tokenization, chat formatting, special tokens, and parameter counts where exposed. Inspect logits, next-token probabilities, selected hidden-state dimensions, and the effect of generation settings.

Measure warm inference latency, time to first token where supported, generated tokens, tokens per second, and peak allocated/reserved VRAM. Report cold load time separately. Use GPU synchronization, warm-up runs, and fixed representative performance prompts.

For hosted models, capture client-observed latency, time to first token where supported, API usage, billed tokens, and estimated cost. Internal architecture and GPU metrics that are not exposed are marked N/A. Compare local compute profiles separately from end-to-end API and cloud-serving latency.

## 5. Business domain: e-commerce customer support

Use Sahara, a fictional online store that sells electronics and household goods. All store rules and customer cases are synthetic.

- [Store policies](data/retailer/policies.md) for returns, refunds, deliveries, item issues, duplicate charges, and cancellations.
- [Task instructions](data/retailer/tasks.md), [allowed ticket labels](data/retailer/ticket_labels.json), and [extraction format](data/retailer/extraction.schema.json).
- [Worked examples](data/retailer/examples.jsonl) with customer messages and expected answers or review checklists.

Scenarios include returns, refunds, missing deliveries, damaged items, incorrect items, duplicate charges, cancellations, account issues, and product inquiries.

| Task | Example input | Expected behavior | Primary metrics |
|---|---|---|---|
| Ticket classification | Package marked delivered but never received | Assign the missing-package category | Accuracy, macro precision/recall/F1 |
| Information extraction | Order 58321 was charged twice | Extract order ID, product, and issue using required JSON fields | Schema validity, exact field accuracy |
| Policy-grounded QA | An unopened item was delivered 14 days ago, and the policy allows returns within 30 days of delivery | Answer eligibility correctly using the supplied policy | Decision accuracy, policy adherence |
| Response generation | Customer complains about a late delivery | Acknowledge issue and provide appropriate next steps | Judge rubric, human spot check |

Preference optimization uses these same tasks. Chosen responses follow the supplied policies and requested format; rejected responses contain realistic errors such as invented refund guarantees, wrong classifications, invalid JSON, or unsupported claims.

Test the ability to apply new or modified policies supplied at inference time, not just recall rules seen during training. Include ambiguity, missing information, escalation, and uncertainty scenarios.

### Building a Sahara request

Keep one versioned prompt template per task. The template gives the model the task instructions and required reply format, including allowed ticket labels when applicable. For each case, the application selects the current policy excerpts by their policy IDs and adds the customer message and any available order facts. Supply this context to E0 and every trained checkpoint in the development and final evaluations. The evaluator keeps the expected answer or scoring checklist for use after generation.

For example, a return eligibility request includes the policy on unopened electronics and the order's delivery date and item condition. Give Luna and the student the same facts and applicable policy text, including updated rules when a case calls for them. In the deployment comparison, the specialized student can use shorter task instructions while Luna uses a concise template developed for its API. Both setups keep the same evidence and reply requirements.

## 6. Data engineering

Define an explicit category taxonomy, output schemas, fictional retailer policy document, task definitions, and labeling rules before generating datasets. Vary wording, missing fields, policy exceptions, customer tone, and difficulty.

| Dataset | Target size | Purpose |
|---|---:|---|
| Distilled SFT training | 300 Sahara pairs | Learn from verified DeepSeek responses |
| Distilled SFT validation | 64 examples | Monitor loss and select settings |
| DPO training | 160 chosen/rejected pairs | Optimize preferences |
| DPO validation | 40 pairs | Monitor preference optimization |
| Development benchmark | 50 [Sahara](data/evaluation/sahara_dev.jsonl) and 25 [general](data/evaluation/general_dev.jsonl) cases | Select model and settings before final evaluation |
| Business final evaluation | 100 [Sahara cases](data/evaluation/sahara_final.jsonl) | Frozen held-out specialization test |
| General capabilities final evaluation | 50 [general cases](data/evaluation/general_final.jsonl) | Frozen held-out regression test |

The Sahara final set has 25 cases per task. General evaluation covers factual questions, arithmetic, reasoning, instruction following, and structured output. The four files use project-authored cases and reference answers. Development cases support prompt, scoring, and model selection work. Frozen final cases are reserved for the locked evaluation. The [manifest](data/evaluation/manifest.json) records counts, source, status, and fingerprints.

Some Sahara final cases include `policy_overrides`. For those cases, use the supplied replacement text for that policy ID in the model's prompt. The evaluator holds back `expected` until scoring. Keep these case families separate from future training and validation cases.

### Response-based knowledge distillation

1. Define retailer policies, expected behavior, and unique training scenarios.
2. Send separate Sahara training and validation scenarios with relevant instructions to DeepSeek V4 Pro through its API. Generate 300 training question-answer pairs and use the separate validation target above.
3. Collect high-quality responses and convert them to supervised user/assistant training pairs.
4. Validate formatting, factual correctness, policy adherence, and ambiguity using independent reference rules and human review. Reject or correct invalid examples and record the changes.
5. Save teacher responses, model version, prompt version, usage, cost, and dataset provenance.
6. Fine-tune the selected student on the verified response pairs using 4-bit QLoRA.

This is response-based (black-box) knowledge distillation: the student learns from teacher outputs, not teacher weights or probability distributions. No teacher hosting or access to its logits is required.

Keep the project-authored reference answers with their cases for draft review, corrections, and preference-pair construction.

### Data integrity rules

- Use only synthetic customer data; never use actual customer PII or confidential employer or university research data.
- Split by underlying scenario/template group before creating paraphrases or preference pairs. Prevent near-duplicates from crossing splits.
- Record example IDs, task labels, generation source, scenario IDs, expected answer/rubric, split, dataset versions, hashes, counts, and exclusions.
- Establish and independently verify ground truth. Do not treat unverified teacher responses as correct labels.
- Use DeepSeek or independently authored/rule-based data for training examples and DPO preferences; keep OpenAI evaluation outputs entirely separate from student development.
- Freeze final test sets before training, including unseen scenarios and policy changes. Never tune on their results or feed test outputs back into training.
- Record any teacher-generation cost, failed calls, and filtering decisions. Use paid generation only after approval.

## 7. Automated evaluation

Build one reusable evaluation pipeline accepting a model/checkpoint, dataset, and generation configuration.

Support three inference backends: local Hugging Face models, hosted model APIs, and the deployed ECS inference endpoint. Reuse the same task scorers and result schema across all backends.

### Deterministic metrics

- Strict and normalized exact match where appropriate.
- Numeric match for standalone numeric answers.
- Classification accuracy, macro precision, recall, F1, and confusion matrices.
- JSON parsing, schema validation, and field-level accuracy.
- Policy decision correctness and explicit expected constraints.
- Optional semantic similarity as an auxiliary diagnostic, not proof of correctness.

Report task-specific metrics. Define any aggregate's normalization and weighting explicitly.

### LLM-as-a-Judge

The evaluation runner uses GPT-6.1 Terra (`gpt-6.1-terra`) for optional review of policy explanations and support replies. It sends the case and checklist without identifying the candidate model and records the returned judge model and rubric version. When using human review, use the saved reply, policy, and checklist from the case record. Judge scores are for evaluation only. [OpenAI model reference](https://developers.openai.com/api/docs/models/gpt-6.1-terra)

| Rubric dimension | What it measures |
|---|---|
| Correctness | Facts, classifications, and decisions match supplied evidence |
| Helpfulness | Addresses the issue and offers suitable next steps |
| Policy adherence | No unsupported refunds, guarantees, or invented rules |
| Tone | Empathy, clarity, and professionalism |
| Conciseness | Relevant and sufficiently complete without unnecessary content |

Evaluate applicable responses on a consistent 1–5 scale. For selected pairwise comparisons, allow ties, blind model identity, randomize order, and test position sensitivity. Manually review a representative sample of judge decisions for bias and errors.

Reuse a fixed subset of approximately 30–50 applicable open-ended cases per configuration, subject to budget. Cache judge outputs. Keep deterministic scores separate from subjective scores. API keys must never be committed. The saved-results dashboard must work without judge access.

### Evaluation outputs

Store expected outputs, raw and parsed predictions, metric values, error tags, judge results when applicable, latency, input/output/visible and billed reasoning tokens where available, cached tokens, estimated API cost, model/provider IDs, and run IDs.

Expose errors for inspection: invalid JSON, wrong categories, incorrect extraction, hallucinated policies, omissions, verbosity, truncation, timeouts, and failed API requests.

## 8. Post-training experiments

SFT teaches demonstrated answers. Response-based distillation supplies teacher-generated SFT targets. DPO teaches preferences between chosen and rejected responses. All five training runs use QLoRA, which trains adapters on a frozen 4-bit model.

| ID | Checkpoint | Purpose |
|---|---|---|
| E0 | Original Qwen3-4B-Instruct-2507 in 4-bit, with the shared prompt context | Baseline before Sahara fine-tuning |
| E2 | QLoRA SFT on all supported linear layers | Measure improvement from fine-tuning |
| E2 variant | QLoRA SFT on query and value layers only | Measure the effect of using fewer adapter layers |
| E4 | E2 followed by DPO, beta 0.1 | Measure the effect of preference training |
| E4 variant | E2 followed by DPO, beta 0.05 | Measure the effect of a lower DPO beta |
| E4 variant | E2 followed by DPO, beta 0.5 | Measure the effect of a higher DPO beta |

Both SFT runs start from untouched Qwen3 with fresh adapters. All three DPO runs start from the same standard E2 adapter and use that checkpoint as their frozen reference. With PEFT, verify the frozen reference behavior before training. Use a frozen E2 adapter or precomputed E2 reference log probabilities where supported.

Evaluate E0 and the five trained checkpoints on the same 75 development cases using the same 4-bit inference setup, prompts, generation settings, and scoring rules.

### Starting SFT configuration

| Setting | Value |
|---|---|
| Training examples | 300 |
| Epochs | 2 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 |
| Effective batch size | 8 |
| Approximate optimizer updates | 75 |
| Maximum sequence length | 384 tokens |
| Learning rate | 2e-4 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| Target modules | All supported language-model linear projections |
| Base precision | 4-bit NF4 weights with BF16 compute |

Use consistent supervised completion masking, optimizer, scheduler, seed, data order, and adapter settings. Verify frozen base weights and trainable adapters. Profile sequence lengths before training; increase the limit consistently if retailer context and reference answers would otherwise be truncated.

### Starting DPO configuration

| Setting | Value |
|---|---|
| Training preference pairs | 160 |
| Epochs | 1 |
| Per-device batch size | 1 pair |
| Gradient accumulation | 4 |
| Effective batch size | 4 pairs |
| Approximate optimizer updates | 40 |
| Maximum sequence length | 384 tokens per prompt-completion sequence |
| Learning rate | 5e-5 |
| Beta | 0.1 |

The five planned runs total about 270 optimizer updates (2 x 75 SFT + 3 x 40 DPO), including about 115 for the standard E2 and E4 runs. Pilots, reference preprocessing, and evaluations are separate. DPO processes two answers per pair, so an update can take a different amount of time than an SFT update.

Use the completed 20-update SFT pilot to estimate full training time. Run a short DPO pilot to measure its speed and memory use. Use the 384-token limit from SFT to preserve the full instructions, policy, case facts, and replies. Document changes and use the same settings within each comparison except for the setting being tested.

Save adapters and run metadata separately. Verify reloading reproduces intended behavior. Track training/validation loss, preference margins and accuracy where applicable, runtime, optimizer updates, peak VRAM, and total/trainable parameters.

## 9. Controlled experiments and ablations

| Comparison | Question |
|---|---|
| E0 vs. E2 | Does fine-tuning on reviewed teacher answers improve performance? |
| E2 vs. E4 | How does continuing E2 with DPO change performance? |
| Q/V vs. all-linear adapters | Do extra adapter target modules justify their computational cost? |
| DPO beta 0.05 vs. 0.1 vs. 0.5 | How does preference optimization strength affect quality and regressions? |
| Selected student vs. DeepSeek | How much teacher performance is retained on the business domain? |
| Selected student vs. Luna | Is the specialized student competitive on quality, latency, and cost? |

Compare the two SFT runs with adapter layers as the only changed setting. Compare the three DPO runs with beta as the only changed setting. Use the standard E2 adapter as the starting point for each DPO run.

Report E2 versus E4 as the observed effect of adding the DPO training stage. A second seed can test whether a key result repeats if time allows.

### Research methodology and limits

- Record hypotheses, controlled variables, task metrics, and acceptable quality/latency criteria before final testing.
- Use versioned datasets, reproducible seeds, pinned model/dependency revisions, and run manifests.
- Select candidates and settings on development/validation sets. Lock configurations before running final held-out evaluations.
- Report paired per-example changes and paired bootstrap confidence intervals where appropriate. Avoid presenting small differences as definitive.
- Investigate individual failures, general-capability regressions, and changed-policy performance.
- Document dataset size, synthetic-domain limitations, architecture and release differences, model precision, teacher/judge bias, seed variability, and workload assumptions.
- Separate model-level quality experiments from deployment-system comparisons. Do not claim broad model superiority from a single specialized workload.

## 10. Lightweight model internals analysis

Use selected representative examples, not a large interpretability study. Inspect the local model hierarchy and shapes, token IDs, logits, next-token probabilities, hidden-state dimensions, frozen/trainable parameters, and learned adapter tensors.

Compare the probability or sequence log probability of an identical answer across pre- and post-training checkpoints of the same model/tokenizer. Inspect DPO preference margins and loss curves. Do not interpret hidden-state changes as causal explanations without evidence.

## 11. Results, visualization and dashboard

Generate a static results bundle from completed runs so every chart can be reproduced from recorded data.

| Output | Purpose |
|---|---|
| Eight-model benchmark | Compare six local candidates with Luna and DeepSeek. GPU memory measurements apply to local runs. |
| Post-training results | E0 and all five trained checkpoints on Sahara and general capabilities |
| Training curves | SFT/DPO training and validation diagnostics |
| Before/after chart | Distillation improvement and regressions |
| Performance-efficiency charts | Quality vs. GPU memory, runtime, and latency |
| Ablation charts | Adapter-target and beta comparisons |
| Deployment comparison | Student vs. Luna quality, latency, throughput and error rate |
| Cost and break-even charts | Monthly cost vs. volume, cost per request, cost per correct response, capacity limits |
| Privacy/data-flow diagram | Compare self-hosted and proprietary API data paths and limitations |
| Error explorer | Predictions, expected answers, scores, error categories, judge reasons |
| Research paper | Hypotheses, methods, findings, prior work, limitations, and conclusions |

Do not publish example scores as real results. Mark unavailable metrics as pending, failed, or not applicable with explanations.

### Interactive localhost dashboard (final stage)

Build a simple, original interface using HTML/CSS/JavaScript, Chart.js, and a lightweight Python localhost server.

1. Overview and model leaderboard.
2. Model Explorer: metadata, architecture, and tokenization.
3. Training Experiments: checkpoint quality, regressions, and losses.
4. Evaluation Explorer: filter by model, task, metric, and error type.
5. Efficiency and Ablations: resource costs and controlled comparisons.
6. Deployment and Economics: cloud vs. API performance, workload cost curves, and break-even analysis.
7. Research Findings: conclusions and paper link.
8. Model Playground: optional live local inference with sequential comparison.

The main dashboard loads saved results without GPU, downloads, training, or API keys. Keep live inference separate and explicitly opt in to paid calls. Avoid loading all models together.

## 12. Planned repository organization

Add files and directories only when required by the roadmap. Retain and extend current Phase 1.1 modules before restructuring.

| Path | Responsibility |
|---|---|
| README.md | Project specification, results, and navigation |
| commands.md | Setup and reproducible execution |
| models.py / inference.py / checks/ | Existing local model and smoke-check utilities |
| configs/ | Model, prompt, generation, dataset, experiment, and cost configurations |
| data/ | Synthetic samples, verified teacher data, and split manifests |
| src/modellab/ | Inference backends, inspection, metrics, evaluation, distillation and training |
| tests/ | Metric, schema, data integrity, inference, and configuration tests |
| results/ | Run manifests, predictions, metrics, usage, and resource measurements |
| deployment/ | Docker, inference endpoint, ECS configuration and load tests |
| reports/ | Generated figures and research paper |
| dashboard/ | Local HTML/CSS/JS interface and server |

Store downloaded weights outside Git. Ignore bulky checkpoints, environment files, credentials, and transient caches; retain lightweight metadata and permitted representative outputs. Document how to recreate or obtain adapters without committing large model artifacts.

## 13. Planned execution modes

The final CLI should expose a few clear workflows; exact commands will be decided incrementally.

| Mode | Behavior |
|---|---|
| Quick demo | Run local inspection/inference or explicitly selected API smoke test |
| Benchmark | Run selected models/checkpoints on the designated evaluation split |
| Distill | Generate and validate teacher-response data |
| Train | Run a named SFT or DPO configuration and save an artifact |
| Serve | Load the selected student and expose its inference endpoint |
| Load test | Measure endpoint performance under a configured workload |
| Analyze | Aggregate saved results and calculate quality/cost comparisons |
| Dashboard | Serve saved results; live inference on request |
| Full experiment | Run approved core experiments sequentially |

Each run has a unique ID and manifest with model revision, dataset version, prompt/generation settings, seed, training configuration, device/software metadata, API provider and usage, timestamps, artifact paths, and status as applicable. Support resuming or skipping completed work. Avoid accidental paid API, judge, or AWS calls.

### Inference economics methodology

For Luna, put stable task instructions early in the request and case-specific facts later so eligible repeated context can benefit from prompt caching. Record actual cache usage during the load tests. Calculate request cost using provider-reported uncached input, cached input, cache writes where applicable, and billable output (including billable reasoning tokens) at the dated rates for each category. Reusable templates still supply input tokens on each request. [OpenAI prompt caching guide](https://developers.openai.com/api/docs/guides/prompt-caching)

For the self-hosted student, include always-on ECS compute, image/weight storage, networking/load balancing where used, logs, and other applicable resources. Show one-time teacher generation/training costs separately and amortize them over a stated period for a total-cost scenario. Identify maintenance/operations costs and whether they are measured or excluded.

- API monthly cost = request volume x measured average API cost per request.
- Self-hosted monthly cost = fixed deployment cost + variable request costs + additional capacity as needed.
- For a single fixed-capacity service with negligible variable costs, illustrative break-even requests = monthly fixed cost / average API request cost.
- If capacity or variable costs change, calculate piecewise or workload-specific break-even values, or report no feasible break-even.

Report cost per request, cost per correct response, expected monthly cost, throughput, and utilization. Compare cached and uncached API scenarios where relevant. Do not extrapolate a single server beyond measured sustainable capacity or claim that marginal cost is literally zero.

Self-hosting may improve control over inference data flows, but privacy requires appropriate deployment controls. Compare data paths and discuss third-party hosting, logging, network egress, and operational trade-offs; do not claim compliance certification or absolute privacy from this prototype.

## 14. Skills demonstrated

| Evidence | Skill demonstrated |
|---|---|
| Six local models plus two API baselines | Model benchmarking, inference and quantization |
| Reusable evaluation pipeline and metrics | ML evaluation, model comparison and regression detection |
| Reviewed teacher-response data and preference pairs | Knowledge distillation, dataset engineering and data quality |
| Post-training checkpoints | SFT, QLoRA, DPO, adapter management |
| Controlled ablations and uncertainty analysis | Applied research design and empirical analysis |
| Model inspection and diagnostics | Practical transformer internals |
| ECS deployment and load tests | Cloud model serving, inference engineering and systems performance |
| Cost and capacity analysis | LLM unit economics and infrastructure trade-offs |
| Dashboard, paper and reproducible commands | Research communication and reproducibility |

## 16. Development principles for collaborators and coding agents

- Follow the roadmap in order; do not build the dashboard or cloud deployment before the tested evaluation and training pipeline exists.
- Prefer simple, readable Python and focused modules over unnecessary abstraction and orchestration.
- Provide code incrementally with clear filenames, execution instructions, and explanatory comments.
- Validate each feature with a small run before scaling. Reuse shared evaluation logic across checkpoints and backends.
- Never invent measured results or conceal failed or incompatible configurations.
- Treat experimental settings as starting values. Propose and document deviations before costly experiments; maintain fairness across branches.
- Keep work local by default except approved downloads, explicit API calls, and the final focused ECS experiment. Obtain approval before paid API or infrastructure usage; set budgets and clean up resources.
- Protect API keys and credentials. Never commit secrets or confidential customer, employer, or university data.
- Respect model licenses and API terms; keep OpenAI comparative outputs separate from training and student-development signals.
- Update the roadmap as decisions change, `commands.md` as commands change, and `results.md` as measurements and findings are verified. Keep run metadata in experiment manifests.

## References

- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [SmolLM2-360M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- [Gemma 3 270M IT model card](https://huggingface.co/google/gemma-3-270m-it)
- [Granite 4.0 350M model card](https://huggingface.co/ibm-granite/granite-4.0-350m)
- [Transformers](https://huggingface.co/docs/transformers/)
- [PEFT](https://huggingface.co/docs/peft/)
- [TRL](https://huggingface.co/docs/trl/)
- [GPT-6 Luna](https://developers.openai.com/api/docs/models/gpt-6-luna)
- [OpenAI Services Agreement](https://openai.com/policies/services-agreement/)
- [OpenAI Usage Policies](https://openai.com/policies/usage-policies/)
- [DeepSeek API documentation](https://api-docs.deepseek.com/)
- [DeepSeek API models and pricing](https://api-docs.deepseek.com/quick_start/pricing/)
- [DeepSeek Open Platform Terms of Service](https://cdn.deepseek.com/policies/en-US/deepseek-open-platform-terms-of-service.html)
- [AWS ECS pricing](https://aws.amazon.com/ecs/pricing/)
- [AWS Fargate pricing](https://aws.amazon.com/fargate/pricing/)
- [arXiv submission guidance](https://info.arxiv.org/help/submit/index.html)
