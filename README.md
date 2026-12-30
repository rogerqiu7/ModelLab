# ModelLab

**Small-language-model benchmarking, knowledge distillation, parameter-efficient post-training, and inference economics**

ModelLab is a local-first research and engineering project investigating whether very small open-weight language models can be specialized for realistic business tasks and become competitive alternatives to proprietary LLM APIs in quality, latency, and cost.

The project uses Python, PyTorch, Hugging Face Transformers, PEFT, and TRL. It uses hosted APIs for external benchmarking and teacher-generated training data, then tests the selected student on a single GPU instance on AWS EC2.

**Independent research paper:** *Small Models, Big Savings? Evaluating Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Open-Weight LLMs*

**Project status:** Our fine-tuned Qwen3 model completed the frozen final evaluation against GPT-6 Luna. The Oregon EC2 pilot served one reply and two overlapping streams through Session Manager. The next step is to compare hosted replies with the saved local development results. [Final evaluation results](results.md#stage-37--frozen-final-evaluation) · [vLLM smoke test](results.md#stage-44--vllm-deployment-smoke-test)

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
| When is self-hosting more economical? | Compare the cost and capacity of one GPU EC2 instance with Luna API usage across request volumes and concurrency levels. |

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

1. Checked the preference pairs and ran a four-update pilot against a fixed E2 reference. [Pilot results](results.md#stage-31--dpo-pilot-with-the-frozen-e2-reference)
2. Trained E4 from standard E2 on all 160 preference pairs at beta 0.1. [E4 training results](results.md#stage-32--full-e4-training)
3. Trained a query/value-only SFT variant from E0 and two DPO variants from standard E2 at beta 0.05 and 0.5. [Variant results](results.md#stage-33--queryvalue-adapter-and-dpo-beta-variants)
4. Compared all five trained checkpoints with E0 and the saved Luna reference on the same 75 development questions. [Development comparison command](commands.md#phase-34--compare-the-four-new-checkpoints) · [Complete scorecard](results.md#before-and-after-development-comparison)
5. Reviewed which replies improved or regressed, including mistakes that the average scores obscured. [Case review](results.md#stage-35--what-changed-in-the-replies)
6. Selected E4 at beta 0.1 and locked the checkpoint, prompts, and scoring settings for the final evaluation. [Selection and locked settings](results.md#stage-36--selected-checkpoint-and-final-evaluation-settings)
7. **Completed the frozen final evaluation before AWS deployment.** Compared local E4 with GPT-6 Luna on the same 50 general questions and 100 Sahara cases using the locked Stage 3.6 settings. [Final evaluation command](commands.md#phase-37--compare-e4-and-luna-on-the-frozen-final-questions) · [Scores and representative errors](results.md#stage-37--frozen-final-evaluation)

**Complete:** The checkpoint comparison, selection, and frozen final evaluation are documented. The final results establish the quality baseline for Stage 4.

### Stage 4 — Cloud inference and economic evaluation

Use AWS CLI commands documented in [commands.md](commands.md) to create and remove the pilot resources. Use Python to run the benchmarks and calculate costs. Record verified checks and measurements in [results.md](results.md) and link them to the saved run files.

1. **Stage 4.1 — Verify AWS access in the CLI and Console.** From the RTX 5050 laptop, check the active CLI profile, AWS identity, account, and intended region. Confirm the same account and region in the Console. Use read-only checks to verify `g6.xlarge` is offered in the region, review the regional On-Demand GPU quota, and confirm access to billing information.
2. **Stage 4.2 — Prepare our fine-tuned Qwen3 model for serving.** Verify the adapter selected in Stage 3 (E4 at beta `0.1`) and the pinned Qwen3 base revision. Match the Stage 3.7 setup with 4-bit bitsandbytes NF4 base weights, double quantization, BF16 compute, the original chat template, greedy decoding, and a cap of 128 new tokens. The prebuilt vLLM container on EC2 is a cloud-only exception to the project's Triton and optional kernel guidance. The deployment uses vLLM `v0.24.0` as the candidate. Verify the combined NF4 and E4 load in Stage 4.4. [Preparation commands](commands.md#phase-42--prepare-the-e4-deployment) · [Compatibility findings](results.md#stage-42--e4-deployment-preparation)
3. **Stage 4.3 — Launch one GPU instance.** Use the AWS CLI to launch one Linux `g6.xlarge` On-Demand instance with EBS storage and restricted access. Record the region, instance type, storage size, and launch settings.
4. **Stage 4.4 — Start and smoke-test the endpoint.** Serve our Qwen3 model and connect from the laptop through AWS Systems Manager Session Manager. Keep the model port closed to public inbound traffic and use synthetic data. Verify and record the loaded quantization settings and adapter. Check that one request returns a reply and that two overlapping requests can both stream replies.
5. **Stage 4.5 — Check development quality.** Run the 50 Sahara development cases through the hosted Qwen3 model and compare with its saved local replies. Investigate differences and lock the serving configuration. Set acceptable quality, latency, and failure thresholds before the final tests.
6. **Stage 4.6 — Verify held-out quality.** Run the hosted Qwen3 model on all 100 frozen Sahara cases with the Stage 3.7 prompts and scoring. Compare with the saved results for our local model and Luna by task. Focus the economics comparison on ticket labeling and information extraction.
7. **Stage 4.7 — Measure speed and concurrent capacity.** Send the same case mix to our hosted Qwen3 model and Luna from the laptop. Start at 1, 2, 4, 8, and 16 concurrent requests, then keep increasing concurrency until replies slow down or requests start to queue. Run sustained traffic near that point and record typical and slow response times, requests completed per second, and failures. Use the highest load one EC2 server can sustain within our targets to estimate when we’d need more servers and what that would cost. For example, at our current planning assumption of **50 concurrent requests per server**, **80 concurrent requests** would call for **two servers**. [System design](#11-cloud-llm-inference-system-design)
8. **Stage 4.8 — Calculate break-even.** Compare EC2 costs with Luna's measured token usage at the same workload volumes. Check whether one instance can serve the break-even workload within the quality and speed targets. [Inference economics](#12-cloud-llm-inference-economics)
9. **Stage 4.9 — Save results and clean up.** Save the benchmark records, serving configuration, and cost assumptions. Terminate the pilot instance and remove remaining paid pilot resources when the measurement window ends. Record the teardown in `results.md`.

**Completion gate:** Our fine-tuned Qwen3 model serves overlapping requests from one GPU EC2 instance. The hosted quality comparison, measured capacity, and break-even analysis establish whether one server can meet the pilot's quality and performance targets at a lower cost. The pilot resources are cleaned up.

### Stage 5 — Visualizations and research publication

1. **Stage 5.1 — Review and complete the research results.** Review the experiments and saved runs from Stages 1–4 against `results.md`. Add any missing measurements, findings, failures, or limitations that matter for the paper. Link each addition to the supporting runs and label estimates and evidence gaps clearly.
2. **Stage 5.2 — Set up reproducible visuals.** Create `visuals/` for Python plotting scripts and figure exports. Use Matplotlib for charts and a diagramming tool where it makes the system design clearer. Set a consistent visual style with readable labels, units, and colors. Read the data from saved run files and document how to regenerate the figures in `commands.md`.
3. **Stage 5.3 — Build and review the paper figures.** Create charts for model quality, training, and ablations, plus the Stage 4 quality, latency, concurrency, and cost comparisons. Draw a system diagram showing how requests reach our Qwen3 model on EC2 and the Luna API. Review the figures at paper size, export them as vector files where practical, and link each figure to its source runs in `results.md`. Label cost projections and capacity estimates as such.
4. **Stage 5.4 — Review related work and outline the paper.** Begin once `README.md` documents the project and its findings, `results.md` links the measured outcomes to saved runs, and `commands.md` explains how to reproduce the experiments and figures. Use those finished documents and figures as the basis for the paper. Review related work on distillation, small-model fine-tuning, quantization, preference optimization, and inference economics.
5. **Stage 5.5 — Write and verify the paper.** Draft *Small Models, Big Savings? Evaluating Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Open-Weight LLMs*. Describe the methodology, data provenance, model versions, experiment settings, uncertainty, and limitations. Check every reported number against the saved runs or documented cost assumptions.
6. **Stage 5.6 — Submit the preprint.** Package the research artifacts permitted for release and submit the paper to arXiv, including any required account or endorsement steps. Add the publication status and public link to the README when available.

**Completion gate:** Readers can regenerate the paper figures from the saved runs and independently inspect the paper, code, and permitted artifacts. The paper and project docs link numerical claims to measured results or clearly labeled cost estimates. The README records the preprint status.

## 3. Environment and scope

| Item | Plan |
|---|---|
| Language | Python |
| Frameworks | PyTorch, Hugging Face Transformers, Datasets, PEFT, TRL |
| Quantization | bitsandbytes, including NF4 where compatible |
| External APIs | OpenAI and DeepSeek via the OpenAI Python SDK |
| Evaluation | Python, scikit-learn, deterministic scorers, independent LLM-as-a-Judge |
| Results | JSON/JSONL/CSV, charts, loss and profiling logs |
| Development environment | Windows, CUDA |
| Cloud inference | AWS CLI, GPU EC2, EBS, Systems Manager Session Manager, Docker, vLLM |
| Experiment tracking | Local files first; Weights & Biases optional |

### Local development computer

All local development, data preparation, training, inference, and evaluation run on the **Alienware 16 Aurora laptop (AC16250)**. It also serves as the client for hosted API and EC2 tests.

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

Train the student locally and access Luna and DeepSeek through their hosted APIs. Deploy the selected student to one GPU EC2 instance for the Stage 4 measurement window.

Full-model training, large-scale RLHF/GRPO, pretraining from scratch, Lambda, Kubernetes, RAG, vector databases, and agent orchestration are outside scope.

## 4. Model selection

### 4.1 Benchmarking models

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

### 4.2 External reference models

| Model | API model ID | Role |
|---|---|---|
| GPT-6 Luna | `gpt-6-luna` | Low-cost commercial baseline and final API competitor |
| DeepSeek V4 Pro | `deepseek-v4-pro` | High-capability benchmark and distillation teacher |

Use separate API clients and credentials through the OpenAI SDK. Benchmark both models on the same evaluation tasks as the local models. Pin model versions where available and record returned model identifiers, provider, timestamp, generation settings, reasoning mode, and token usage. Do not assume either API model is an upper bound on every task.

For quality comparisons, provide equivalent operative business information and response constraints. Use native interfaces, document differences in reasoning modes and tokenization, and avoid claiming a shared token limit produces identical computation across models.

GPT-6 Luna is used for comparative evaluation only. Do not use OpenAI outputs, labels, scores, corrections, or data-selection signals to train or develop the student. DeepSeek's API terms permit model distillation, subject to applicable terms and law; verify and document the terms in effect when generating the training data.

### 4.3 Selecting the post-training model

**Selected student:** `Qwen/Qwen3-4B-Instruct-2507` (`qwen3`) led the local models in the development benchmark. [Development benchmark results](results.md#scores)

E0 is the original Qwen3 before Sahara fine-tuning. In evaluation, it receives the same prompts as the trained checkpoints, including the supplied case facts and applicable Sahara policy excerpts. Both SFT runs start from E0, and the DPO runs continue from the standard SFT checkpoint, E2. Compare every checkpoint on the same cases, scoring rules, and 4-bit inference setup. Aim to improve Sahara performance, preserve general ability, and match or exceed Luna on the held-out Sahara tasks.

### 4.4 Model inspection and inference profiling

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

For example, a return eligibility request includes the policy on unopened electronics and the order's delivery date and item condition. Give Luna and the student the same facts and applicable policy text, including updated rules when a case calls for them. Reuse the Stage 3.7 prompts for the hosted quality comparison and use the same task and output requirements for both endpoints in the load test.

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

Support local Hugging Face models, hosted model APIs, and the vLLM endpoint on EC2. Reuse the same task scorers and result schema across all backends.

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

Reuse a fixed subset of approximately 30–50 applicable open-ended cases per configuration, subject to budget. Cache judge outputs so readers can inspect saved scores without API access. Keep deterministic scores separate from subjective scores. API keys must never be committed.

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

Both SFT runs started from untouched Qwen3 with fresh adapters. All three DPO runs started from the same standard E2 adapter and used its precomputed reference scores.

E0 and the five trained checkpoints completed the same 75 development cases with matching 4-bit inference settings, prompts, and scoring rules. [Development scorecard](results.md#before-and-after-development-comparison)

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

The five full training runs completed 270 optimizer updates (2 x 75 SFT + 3 x 40 DPO). The pilots, reference scoring, and evaluations were separate. [Training results](results.md#stage-3--preference-optimization-and-model-selection)

The SFT and DPO pilots measured speed and memory use before the full runs. The 384-token limit preserved the full instructions, policy, case facts, and replies. Within each experiment, the runs used the same settings for everything except the setting being tested.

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

## 10. Cloud LLM inference basics with EC2 and vLLM

A Sahara shopper asks, “Can I return my headphones?” The app sends the question, the delivery date, and the current return policy to our model. Using a trained model to generate an answer is called **inference**. In our cloud pilot, a computer we rent from AWS does that work.

### What runs where?

| Component | What it does for Sahara |
|---|---|
| **Amazon EC2** | Provides a remote computer called an *instance*. Its graphics processor (GPU) does the calculations needed to generate replies. |
| **Docker** | Runs vLLM and the software it needs together in a package called a *container* on that computer. |
| **vLLM** | Receives questions, schedules work on the GPU, and sends each reply back to the app. |
| **Sahara fine-tuned Qwen3** | Generates the reply. We trained it on example support answers, then taught it to prefer better answers over weaker ones. |

### How a shopper gets a reply

We copy the startup script and the adapter, a small file containing what Qwen3 learned during Sahara training, to EC2. The script starts the Docker container. Inside it, vLLM loads Qwen3 and its adapter onto the GPU so the fine-tuned model is ready for each question. [Startup script](deployment/serve_e4.sh)

For the pilot, our laptop plays the role of the Sahara app. It sends questions through a private connection to EC2 and receives the replies over that same connection.

```mermaid
flowchart LR
    A["Laptop running the Sahara test"] <-->|"Question and reply"| B["Private AWS tunnel"]
    subgraph EC2["EC2 instance"]
        subgraph Docker["Docker container"]
            C["vLLM"]
        end
        D["GPU running Sahara fine-tuned Qwen3"]
        C <--> D
    end
    B <--> C
```

If a second shopper asks about a missing package while the first reply is still being written, vLLM can group work from both conversations into the same GPU calculation. This is **continuous batching**. Each shopper can see their own answer appear a few words at a time, a feature called **streaming**. [vLLM overview](https://docs.vllm.ai/en/stable/)

## 11. Cloud LLM Inference System Design

How many shoppers can share one GPU before replies start to slow down? We’ll measure that on one server, then use the result to estimate how many servers Sahara would need at peak times.

### Baseline Setup: One `g6.xlarge` Server

We start with one **AWS `g6.xlarge`** with an NVIDIA L4 and **24 GB of GPU memory**, triple the laptop’s 8 GB. It runs the same 4-bit NF4 base weights and fine-tuned adapter used in our local evaluation. The extra memory leaves room for active conversations. Stage 4 will measure how many requests one server can handle within our response-time targets. [AWS G6 specifications](https://aws.amazon.com/ec2/instance-types/g6/) · [Stage 3.7 settings](results.md#stage-36--selected-checkpoint-and-final-evaluation-settings)

### What Causes Slowdowns

- **Long inputs (prefill)** take more time to process before the first word appears. Examples include long order histories and policy excerpts.
- **Long replies (decode)** keep requests open and occupy conversation memory, called the KV cache, for longer.
- **High concurrency** means requests share the GPU’s computing power and memory bandwidth. Streams can slow down and new requests can queue as the server nears its limit. [vLLM scheduling and memory](https://docs.vllm.ai/en/latest/configuration/optimization/)

### Sizing Sahara’s Traffic with Little’s Law

Concurrency counts requests that are waiting or receiving a reply. Under steady traffic, **average concurrency = requests per second × average time to complete a reply in seconds**. [Little’s Law in *Performance Modeling and Design of Computer Systems*](https://www.cambridge.org/core/books/abs/performance-modeling-and-design-of-computer-systems/littles-law-and-other-operational-laws/2EBC457636D73AE89ABB1A983A8146EB)

| Metric | Baseline planning estimate | How it’s derived |
|---|---:|---|
| Simultaneous requests | **10** | 200 questions per minute (about 3.33 per second) × 3 seconds per reply |
| Shoppers active in support chat | **400** | 200 questions per minute, with each shopper sending one question every 2 minutes |
| Total shoppers online | **8,000–40,000** | 400 active chat users make up an assumed 1–5% of online shoppers |

Chat share and message frequency are planning assumptions for fictional Sahara. Replace them with observed usage when available. [Cost comparison](#12-cloud-llm-inference-economics)

### How We Add Capacity

| | Vertical scaling (one bigger GPU) | Horizontal scaling (more servers) |
|---|---|---|
| **When to use it** | The model or longer conversations need more GPU memory, or individual replies need a faster GPU. | One server delivers replies fast enough at normal load but can’t keep up with peak traffic. |
| **How it works** | Move to an instance with more GPU memory or higher memory bandwidth. | Add `g6.xlarge` replicas behind a load balancer to spread requests across servers. |

**Rule of thumb.** Scale up when a single model instance needs more memory or better per-request performance. Our 4B model fits on one L4, so scaling out is the starting point if peak demand exceeds what one server can sustain. [AWS load balancing and scaling](https://docs.aws.amazon.com/autoscaling/ec2/userguide/autoscaling-load-balancer.html)

## 12. Cloud LLM inference economics

**Self-hosting costs money while the server is running, even when it’s idle.** The EC2 pricing example is about **$177 per month** for 220 hours or **$588 per month** around the clock, before storage and networking. With **GPT-6 Luna**, the bill depends on how much text we send and receive, including any discounted cached input. [AWS pricing snapshot](https://github.com/aws-samples/sample-rfm-simulation-on-aws/blob/main/docs/cost.md#hourly-price-per-instance-type) · [GPT-6 Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna#pricing)

### Rough cost comparison to validate in Stage 4

For a 4-bit Qwen3-4B deployment, assume a typical Sahara request uses **1,000–2,000 tokens** across the conversation context and reply. This planning example assumes one `g6.xlarge` can handle **50–60 overlapping requests** with smooth streaming and little queueing. The table sizes the fleet from that assumption. Stage 4 will measure how much traffic one instance actually handles within our speed and quality targets.

| Estimated Sahara shoppers online | Simultaneous Sahara requests | Estimated `g6.xlarge` servers | Estimated EC2 compute per hour | Streaming under these assumptions | Estimated input + output tokens per hour | Estimated GPT-6 Luna cost per hour |
|---:|---:|---:|---:|---|---:|---:|
| 8,000–40,000 | 10 | 1 | $0.80 | All 10 can stream together, with room for more requests. | 13.2 million | $1.80 |
| 80,000–400,000 | 100 | 2 behind a load balancer | $1.61 | About 50 requests share each GPU. | 132 million | $18.00 |
| 800,000–4 million | 1,000 | 17–20 behind a load balancer | $13.68–$16.10 | About 50–59 requests share each GPU with balanced traffic. | 1.32 billion | $180.00 |

**How to read this table.** If Sahara has **8,000–40,000 shoppers online at a time**, it could average about **10 LLM requests in progress**. At the assumed capacity of about **50 concurrent requests per `g6.xlarge`**, one EC2 instance would be enough and would cost about **$0.80 per hour**. Keeping 10 requests in progress for a full hour would use about **13.2 million tokens** and cost about **$1.80** with GPT-6 Luna.

The estimate assumes replies finish in **3 seconds on average** and a new request starts each time one finishes. Each request uses **1,000 uncached input tokens and 100 billable output tokens**. Luna’s example rates are $0.10 per million input tokens and $0.50 per million output tokens. A shorter burst uses fewer tokens. [GPT-6 Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna#pricing)

These estimates use **$0.8048 per instance-hour** for Linux On-Demand in `us-east-1`. A peak of 1,000 concurrent requests can be brief. Estimate the bill from how long each fleet size runs as traffic rises and falls, plus storage, networking, and any load balancer. Production sizing also needs room for uneven traffic and server outages. [AWS pricing snapshot](https://github.com/aws-samples/sample-rfm-simulation-on-aws/blob/main/docs/cost.md#hourly-price-per-instance-type)

**Longer conversations change the estimate.** A 4-bit model can leave more of the L4’s 24 GB of GPU memory available for active requests. The serving runtime also needs memory, so the available conversation cache depends on the format and settings. A 10,000-token request can use about five times as much cache as a 2,000-token request at the same cache precision. Long requests can also take longer to start streaming. The pilot starts with NF4. Any change in quantization format needs its own quality and load checks with the selected checkpoint. [NVIDIA L4 specifications](https://www.nvidia.com/en-us/data-center/l4/) · [vLLM quantization support](https://docs.vllm.ai/en/stable/features/quantization/) · [vLLM KV-cache settings](https://docs.vllm.ai/en/stable/features/quantization/quantized_kvcache/)

**Compare the same work.** If Sahara customers send 110,000 support requests in a month, at 1,000 uncached input tokens and 100 output tokens per request, Luna would cost about **$16.50** at the published rates used for this example. Keeping the EC2 instance running 24/7 would match Luna’s bill at roughly **3.9 million requests per month** on compute alone, assuming the same request lengths and prices. The monthly total drives the Luna bill. The busiest moments determine how many requests our Qwen3 model must handle at once. [AWS pricing snapshot](https://github.com/aws-samples/sample-rfm-simulation-on-aws/blob/main/docs/cost.md#hourly-price-per-instance-type) · [GPT-6 Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna#pricing)

**Break-even also depends on speed and quality.** If one server can’t handle peak traffic at that volume, added capacity changes the math. We’ll compare monthly cost and **cost per correct answer** using measured traffic limits, token usage, and answer quality. We’ll record the assumptions and measurements in [results.md](results.md).

## 13. Lightweight model internals analysis

Use selected representative examples, not a large interpretability study. Inspect the local model hierarchy and shapes, token IDs, logits, next-token probabilities, hidden-state dimensions, frozen/trainable parameters, and learned adapter tensors.

Compare the probability or sequence log probability of an identical answer across pre- and post-training checkpoints of the same model/tokenizer. Inspect DPO preference margins and loss curves. Do not interpret hidden-state changes as causal explanations without evidence.

## 14. Results and visualizations

Generate the static figures and diagrams in `visuals/` from completed runs. Link each figure to its supporting results and keep the regeneration commands in `commands.md`.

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
| Error analysis | Predictions, expected answers, scores, error categories, judge reasons |
| Research paper | Hypotheses, methods, findings, prior work, limitations, and conclusions |

Do not publish example scores as real results. Mark unavailable metrics as pending, failed, or not applicable with explanations.

## 15. Planned repository organization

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
| deployment/ | Qwen3 serving configuration and EC2 startup script |
| benchmarks/ | Local inference profiling and hosted endpoint load tests |
| visuals/ | Plotting scripts, diagrams, and exported paper figures |
| reports/ | Research paper and publication materials |

Store downloaded weights outside Git. Ignore bulky checkpoints, environment files, credentials, and transient caches; retain lightweight metadata and permitted representative outputs. Document how to recreate or obtain adapters without committing large model artifacts.

## 16. Planned execution modes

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
| Full experiment | Run approved core experiments sequentially |

Each run has a unique ID and manifest with model revision, dataset version, prompt/generation settings, seed, training configuration, device/software metadata, API provider and usage, timestamps, artifact paths, and status as applicable. Support resuming or skipping completed work. Avoid accidental paid API, judge, or AWS calls.

## 17. Skills demonstrated

| Evidence | Skill demonstrated |
|---|---|
| Six local models plus two API baselines | Model benchmarking, inference and quantization |
| Reusable evaluation pipeline and metrics | ML evaluation, model comparison and regression detection |
| Reviewed teacher-response data and preference pairs | Knowledge distillation, dataset engineering and data quality |
| Post-training checkpoints | SFT, QLoRA, DPO, adapter management |
| Controlled ablations and uncertainty analysis | Applied research design and empirical analysis |
| Model inspection and diagnostics | Practical transformer internals |
| GPU EC2 deployment and load tests | System design, GPU serving, concurrency, latency and capacity measurement |
| Cost and capacity analysis | LLM unit economics and infrastructure trade-offs |
| Static results, paper and reproducible commands | Research communication and reproducibility |

## 18. Development principles for collaborators and coding agents

- Follow the roadmap in order and validate the evaluation and training pipeline before deploying to the cloud.
- Prefer simple, readable Python and focused modules over unnecessary abstraction and orchestration.
- Provide code incrementally with clear filenames, execution instructions, and explanatory comments.
- Validate each feature with a small run before scaling. Reuse shared evaluation logic across checkpoints and backends.
- Never invent measured results or conceal failed or incompatible configurations.
- Treat experimental settings as starting values. Propose and document deviations before costly experiments; maintain fairness across branches.
- Keep work local by default except approved downloads, explicit API calls, and the focused EC2 pilot. Obtain approval before paid API or infrastructure usage, set budgets, and clean up resources.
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
- [Amazon EC2 G6 instances](https://aws.amazon.com/ec2/instance-types/g6/)
- [Amazon EC2 On-Demand pricing](https://aws.amazon.com/ec2/pricing/on-demand/)
- [AWS Systems Manager Session Manager](https://docs.aws.amazon.com/systems-manager/latest/userguide/session-manager.html)
- [arXiv submission guidance](https://info.arxiv.org/help/submit/index.html)
