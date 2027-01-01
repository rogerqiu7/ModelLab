# ModelLab roadmap

**Small-language-model benchmarking, knowledge distillation, parameter-efficient post-training, and inference economics**

ModelLab is a local-first research and engineering project investigating whether very small open-weight language models can be specialized for realistic business tasks and become competitive alternatives to proprietary LLM APIs in quality, latency, and cost.

The ModelLab study uses Python, PyTorch, Hugging Face Transformers, PEFT, and bitsandbytes. It uses hosted APIs for external benchmarking and teacher-generated training data, then tests the selected student on a single GPU instance on AWS EC2.

**Independent research paper:** *Small Models, Big Savings? Evaluating Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Cloud-Hosted Open-Weight LLMs*

[Project overview](README.md) · [Results](results.md) · [Commands](commands.md)

**Project status.** The Stage 4 cloud inference evaluation and Stage 5.1 results review are complete. Hosted Qwen3 scored 47/50 on held-out ticket labeling and extraction combined, and GPT-6 Luna scored 46/50. Luna led on customer-facing support replies. The deployment in `us-west-2` measured serving capacity and provided the data for the break-even estimate. [Results review](results.md#stage-51--research-results-review)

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
| Does specialization cause regressions? | Compare checkpoints on shared general development questions. Use the frozen final sets to compare selected E4 with Luna on general questions and supplied policy changes. |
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
3. **Stage 1.3 — Define the fictional retailer tasks.** Document the fictional retailer’s policies, ticket labels, extraction format, and worked examples. [Task definitions](data/retailer/tasks.md)
4. **Stage 1.4 — Create evaluation datasets.** Prepare 50 retail support and 25 general development cases, and freeze 100 retail support and 50 general final cases. Check reference answers against their source facts or policy and record counts and fingerprints in the [evaluation manifest](data/evaluation/manifest.json).
5. **Stage 1.5 — Evaluate candidate replies.** Build shared prompts and score local and hosted replies against the same answer keys. Save per-case results and support optional GPT-6.1 Terra review for open-ended answers. [Evaluation commands](commands.md#phase-15--evaluation-runner)
6. Benchmark the six local candidates, Luna, and DeepSeek on the same development cases. Build each retail support request from the task template, applicable policy excerpts, and case facts. Record quality, inference performance, and API usage and estimated cost. The local development results led to the selection of Qwen3-4B-Instruct-2507. Luna results are for evaluation only.
7. Export per-example results and comparison tables. Reserve final held-out benchmarks for locked configurations and generate publication charts in Stage 5.3.

**Completion gate:** Local checks and both paid API smoke tests pass or documented blockers are resolved. All eight models have inspectable development results, and the final test sets are frozen.

### Stage 2 — Knowledge distillation and fine-tuning

1. Use Qwen3-4B-Instruct-2507 with 4-bit QLoRA for the full training experiments. Use Stage 1 to select the student and rerun the original 4-bit Qwen3 as E0 at the pinned revision for the matched checkpoint comparison. [Adapter training pilot results](results.md#stage-21--adapter-training-pilot) · [Matched E0 run](results.md#stage-25--e0-versus-e2-development-comparison)
2. Prepare the retail support training and validation cases. Use the case facts, policies, and reference answers to review DeepSeek's drafts, and export DPO pairs from their respective case splits. [Training data results](results.md#stage-22--retail-support-training-data)
3. Run the short QLoRA pilot on the reviewed support cases to check answer masking, validation, memory, runtime, and adapter reload. [QLoRA pilot results](results.md#stage-23--qlora-pilot-with-reviewed-retail-support-cases)
4. Train E2 on all 300 reviewed retail support examples using 4-bit QLoRA with adapters on all supported linear layers. [Full E2 training command](commands.md#phase-24--full-e2-qlora-training)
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
7. **Completed the frozen final evaluation before AWS deployment.** Compared local E4 with GPT-6 Luna on the same 50 general questions and 100 retail support cases using the locked Stage 3.6 settings. A follow-up during the figure work evaluated local E0 on both frozen suites with the same inputs and scoring. [Final evaluation command](commands.md#phase-37--compare-e4-and-luna-on-the-frozen-final-questions) · [Scores and representative errors](results.md#stage-37--frozen-final-evaluation)

**Complete:** The checkpoint comparison, selection, and frozen final evaluation are documented. The final results establish the quality baseline for Stage 4.

### Stage 4 — Cloud inference and economic evaluation

The [command guide](commands.md#phase-43--prepare-and-launch-the-ec2-deployment) documents the single-GPU EC2 deployment and how to stop and restart it. Python ran the load tests. The cost comparison applies documented prices to the saved throughput and token usage. [Cloud inference evaluation](results.md#stage-4--cloud-inference-and-economic-evaluation)

1. **Stage 4.1 — Verify AWS access in the CLI and Console.** From the RTX 5050 laptop, check the active CLI profile, AWS identity, account, and intended region. Confirm the same account and region in the Console. Use read-only checks to verify `g6.xlarge` is offered in the region, review the regional On-Demand GPU quota, and confirm access to billing information.
2. **Stage 4.2 — Prepare our fine-tuned Qwen3 model for serving.** Verify the adapter selected in Stage 3 (E4 at beta `0.1`) and the pinned Qwen3 base revision. Match the Stage 3.7 setup with 4-bit bitsandbytes NF4 base weights, double quantization, BF16 compute, the original chat template, greedy decoding, and a cap of 128 new tokens. The prebuilt vLLM container on EC2 is a cloud-only exception to the project's Triton and optional kernel guidance. The deployment uses vLLM `v0.24.0` as the candidate. Verify the combined NF4 and E4 load in Stage 4.4. [Preparation commands](commands.md#phase-42--prepare-the-e4-deployment) · [Compatibility findings](results.md#stage-42--e4-deployment-preparation)
3. **Stage 4.3 — Launch one GPU instance.** Use the AWS CLI to launch one Linux `g6.xlarge` On-Demand instance with EBS storage and restricted access. Record the region, instance type, storage size, and launch settings.
4. **Stage 4.4 — Start and smoke-test the endpoint.** Serve our Qwen3 model and connect from the laptop through AWS Systems Manager Session Manager. Keep the model port closed to public inbound traffic and use synthetic data. Verify and record the loaded quantization settings and adapter. Check that one request returns a reply and that two overlapping requests can both stream replies.
5. **Stage 4.5 — Check development quality.** Ran the 50 retail support development cases through hosted Qwen3, compared them with the saved local replies, and carried the tested serving configuration into the final run. The benchmark recorded latency and failure targets. Quality was compared by task. [Hosted development comparison](results.md#stage-45--hosted-development-comparison)
6. **Stage 4.6 — Verify held-out quality.** Run the hosted Qwen3 model on all 100 frozen retail support cases with the Stage 3.7 prompts and scoring. Compare with the saved results for our local model and Luna by task. Focus the economics comparison on ticket labeling and information extraction.
7. **Stage 4.7 — Measure speed and concurrent capacity.** Compared both endpoints on the same mix of ticket labeling and detail extraction cases and measured first-text and completion times, throughput, and failures under load. Use **125 concurrent requests per EC2 server** for planning, with the sustained run at 100 as a more conservative throughput estimate. [Serving benchmark](results.md#stage-47--hosted-speed-and-capacity)
8. **Stage 4.8 — Calculate break-even.** Compared EC2 costs in `us-west-2` with Luna’s measured token usage at the same request volumes, including cost per correct structured answer. [Cost comparison](results.md#stage-48--inference-cost-and-break-even)
9. **Stage 4.9 — Save results and retain the EC2 deployment.** Saved the benchmark records, serving configuration, and cost assumptions. Keep the instance in `us-west-2` for follow-up testing and stop it between sessions. [EC2 deployment closeout](results.md#stage-49--ec2-deployment-closeout)

**Complete.** The cloud inference evaluation measured quality and serving capacity on one GPU. The cost analysis estimates when the tested structured workload can cost less to self-host.

### Stage 5 — Visualizations and research publication

1. **Stage 5.1 — Review and complete the research results.** Checked the Stage 1–4 claims against saved runs, recalculated cost estimates, and documented omitted outcomes, uncertainty, and evidence gaps for the paper. [Research results review](results.md#stage-51--research-results-review)
2. **Stage 5.2 — Set up reproducible visuals.** Created one Matplotlib script in `visuals/`, set the figure style, and verified the export workflow with the eight-model benchmark chart. Figures are named by their source stage. [Figure and supporting runs](results.md#stage-52--reproducible-figures) · [Regeneration command](commands.md#phase-52--regenerate-research-figures)
3. **Stage 5.3 — Build and review the paper figures.** Create charts for model quality, training, and ablations, plus the Stage 4 quality, latency, concurrency, and cost comparisons. Draw a system diagram showing how requests reach our Qwen3 model on EC2 and the Luna API. Review the figures at paper size, export them as vector files where practical, and link each figure to its source runs in `results.md`. Label cost projections and capacity estimates as such.
4. **Stage 5.4 — Release the selected adapter.** Published E4 with its model card and pinned Qwen base revision. Verified the public download and recorded the Hub repo and commit. [Publishing guide](commands.md#publish-the-e4-adapter-on-hugging-face) · [Release record](results.md#e4-release-status)
   - Published the companion Sahara dataset with SFT, DPO, and retail-support evaluation splits, alongside the retailer policies and schemas. [Dataset publishing guide](commands.md#publish-the-sahara-dataset-on-hugging-face) · [Dataset release record](results.md#sahara-dataset-release)
5. **Stage 5.5 — Review related work and outline the paper.** Begin once `README.md` documents the project and its findings, `results.md` links the measured outcomes to saved runs, and `commands.md` explains how to reproduce the experiments and figures. Use those finished documents and figures as the basis for the paper. Review related work on distillation, small-model fine-tuning, quantization, preference optimization, and inference economics.
6. **Stage 5.6 — Write and verify the paper.** Draft *Small Models, Big Savings? Evaluating Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Cloud-Hosted Open-Weight LLMs*. Describe the methodology, data provenance, model versions, experiment settings, uncertainty, and limitations. Check every reported number against the saved runs or documented cost assumptions.
7. **Stage 5.7 — Submit the preprint.** Package the research artifacts permitted for release and submit the paper to arXiv, including any required account or endorsement steps. Add the publication status and public link to the README when available.

**Completion gate:** Readers can regenerate the paper figures from the saved runs and independently inspect the paper, code, and permitted artifacts. The paper and project docs link numerical claims to measured results or clearly labeled cost estimates. The README records the preprint status.

## 3. Environment and scope

| Item | Plan |
|---|---|
| Language | Python |
| Frameworks | PyTorch, Hugging Face Transformers, PEFT |
| Quantization | bitsandbytes, including NF4 where compatible |
| External APIs | OpenAI and DeepSeek via the OpenAI Python SDK |
| Evaluation | Python task scorers and GPT-6.1 Terra reviews |
| Results | JSON/JSONL run records and Markdown scorecards, with publication charts planned for Stage 5 |
| Development environment | Windows, CUDA |
| Cloud inference | AWS CLI, GPU EC2, EBS, Systems Manager Session Manager, Docker, vLLM |
| Experiment tracking | Local run files |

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

E0 is the original Qwen3 before domain fine-tuning. In evaluation, it receives the same prompts as the trained checkpoints, including the supplied case facts and applicable store policy excerpts. Both SFT runs start from E0, and the DPO runs continue from the standard SFT checkpoint, E2. Compare every checkpoint on the same cases, scoring rules, and 4-bit inference setup. Aim to improve retail support performance, preserve general ability, and match or exceed Luna on held-out retail support tasks.

### 4.4 Model inspection and inference profiling

Inspect each local model's architecture, layer count, attention and feed-forward projections, hidden dimensions, tokenization, chat formatting, special tokens, and parameter counts where exposed. Inspect logits, next-token probabilities, selected hidden-state dimensions, and the effect of generation settings.

Measure warm inference latency, time to first token where supported, generated tokens, tokens per second, and peak allocated/reserved VRAM. Report cold load time separately. Use GPU synchronization, warm-up runs, and fixed representative performance prompts.

For hosted models, capture client-observed latency, time to first token where supported, API usage, billed tokens, and estimated cost. Internal architecture and GPU metrics that are not exposed are marked N/A. Compare local compute profiles separately from end-to-end API and cloud-serving latency.

## 5. Business domain: e-commerce customer support

Sahara is the fictional online store used in the retail support tests. It sells electronics and household goods. All store rules and customer cases are synthetic.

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

### Building a retail support request

Keep one versioned prompt template per task. The template gives the model the task instructions and required reply format, including allowed ticket labels when applicable. For each case, the application selects the current policy excerpts by their policy IDs and adds the customer message and any available order facts. Supply this context to E0 and every trained checkpoint in the development and final evaluations. The evaluator keeps the expected answer or scoring checklist for use after generation.

For example, a return eligibility request includes the policy on unopened electronics and the order's delivery date and item condition. Give Luna and the student the same facts and applicable policy text, including updated rules when a case calls for them. Reuse the Stage 3.7 prompts for the hosted quality comparison and use the same task and output requirements for both endpoints in the load test.

## 6. Data engineering

Define an explicit category taxonomy, output schemas, fictional retailer policy document, task definitions, and labeling rules before generating datasets. Vary wording, missing fields, policy exceptions, customer tone, and difficulty.

| Dataset | Target size | Purpose |
|---|---:|---|
| Distilled SFT training | 300 retail support pairs | Learn from verified DeepSeek responses |
| Distilled SFT validation | 64 examples | Monitor loss and select settings |
| DPO training | 160 chosen/rejected pairs | Optimize preferences |
| DPO validation | 40 pairs | Monitor preference optimization |
| Development benchmark | 50 [retail support](data/evaluation/sahara_dev.jsonl) and 25 [general](data/evaluation/general_dev.jsonl) cases | Select model and settings before final evaluation |
| Business final evaluation | 100 [retail support cases](data/evaluation/sahara_final.jsonl) | Frozen held-out specialization test |
| General capabilities final evaluation | 50 [general cases](data/evaluation/general_final.jsonl) | Frozen held-out regression test |

The final retail support set has 25 cases per task. General evaluation covers factual questions, arithmetic, reasoning, instruction following, and structured output. The four files use project-authored cases and reference answers. Development cases support prompt, scoring, and model selection work. Frozen final cases are reserved for the locked evaluation. The [manifest](data/evaluation/manifest.json) records counts, source, status, and fingerprints.

Some final retail support cases include `policy_overrides`. For those cases, use the supplied replacement text for that policy ID in the model's prompt. The evaluator holds back `expected` until scoring. Keep these case families separate from future training and validation cases.

### Response-based knowledge distillation

1. Define retailer policies, expected behavior, and unique training scenarios.
2. Send separate retail support training and validation scenarios with relevant instructions to DeepSeek V4 Pro through its API. Generate 300 training question-answer pairs and use the separate validation target above.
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
| E0 | Original Qwen3-4B-Instruct-2507 in 4-bit, with the shared prompt context | Baseline before domain fine-tuning |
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
| Qwen3 vs. DeepSeek on development cases | How do the student before and after training and the teacher compare on the shared development set? A direct held-out E4 versus DeepSeek comparison remains untested. [Development comparison](results.md#before-and-after-development-comparison) |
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

A shopper asks, “Can I return my headphones?” The app sends the question, the delivery date, and the current return policy to our model. Using a trained model to generate an answer is called **inference**. In our single-GPU EC2 deployment, a computer rented from AWS does that work.

### What runs where?

| Component | Role in the support system |
|---|---|
| **Amazon EC2** | Provides a remote computer called an *instance*. Its graphics processor (GPU) does the calculations needed to generate replies. |
| **Docker** | Runs vLLM and the software it needs together in a package called a *container* on that computer. |
| **vLLM** | Receives questions, schedules work on the GPU, and sends each reply back to the app. |
| **Fine-tuned Qwen3** | Generates the reply. We trained it on example support answers, then taught it to prefer better answers over weaker ones. |

### How a shopper gets a reply

We copy the startup script and the adapter, a small file containing what Qwen3 learned during retail support training, to EC2. The script starts the Docker container. Inside it, vLLM loads Qwen3 and its adapter onto the GPU so the fine-tuned model is ready for each question. [Startup script](deployment/serve_e4.sh)

In the cloud inference evaluation, our laptop played the role of the retailer’s support app. It sent questions through a Session Manager tunnel to EC2 and received replies over the same connection.

```mermaid
flowchart LR
    A["Laptop running the support tests"] <-->|"Question and reply"| B["Private AWS tunnel"]
    subgraph EC2["EC2 instance"]
        subgraph Docker["Docker container"]
            C["vLLM"]
        end
        D["GPU running fine-tuned Qwen3"]
        C <--> D
    end
    B <--> C
```

If a second shopper asks about a missing package while the first reply is still being written, vLLM can group work from both conversations into the same GPU calculation. This is **continuous batching**. Each shopper can see their own answer appear a few words at a time, a feature called **streaming**. [vLLM overview](https://docs.vllm.ai/en/stable/)

## 11. Cloud LLM Inference System Design

How many requests can share one GPU before replies slow down? We measured one server and used the result to estimate fleet size under hypothetical peak loads. [Capacity measurements](results.md#stage-47--hosted-speed-and-capacity)

### Baseline Setup: One `g6.xlarge` Server

We deployed one **AWS `g6.xlarge`** with an NVIDIA L4 and **24 GB of GPU memory**, triple the laptop’s 8 GB. It used the same Qwen3 base revision, 4-bit NF4 format, and E4 adapter as the laptop evaluation. The extra memory leaves room for active requests. [AWS G6 specifications](https://aws.amazon.com/ec2/instance-types/g6/) · [Deployment settings](results.md#stage-45--hosted-development-comparison)

### What Causes Slowdowns

- **Long inputs (prefill)** take more time to process before the first word appears. Examples include long order histories and policy excerpts.
- **Long replies (decode)** keep requests open and occupy conversation memory, called the KV cache, for longer.
- **High concurrency** means requests share the GPU’s computing power and memory bandwidth. Streams can slow down and new requests can queue as the server nears its limit. [vLLM scheduling and memory](https://docs.vllm.ai/en/latest/configuration/optimization/)

<a name="sizing-saharas-traffic-with-littles-law"></a>

### Estimating Support Traffic with Little’s Law

Concurrency counts requests that are waiting or receiving a reply. Under steady traffic, **average concurrency = requests per second × average time to complete a reply in seconds**. [Little’s Law in *Performance Modeling and Design of Computer Systems*](https://www.cambridge.org/core/books/abs/performance-modeling-and-design-of-computer-systems/littles-law-and-other-operational-laws/2EBC457636D73AE89ABB1A983A8146EB)

| Metric | Illustrative break-even scenario | How it’s derived |
|---|---:|---|
| Simultaneous requests | **11.4** | About 6.87 requests per second × the 1.66-second average implied by the short EC2 run |
| Shoppers active in support chat | **206** | 24,730 requests per hour divided by 120 per chat when each shopper sends one message every 30 seconds |
| Total shoppers online | **About 6,900** | 206 active chats make up an assumed 3% of online shoppers |

Chat share and message frequency are planning assumptions for a fictional retailer. [Break-even calculation](results.md#stage-48--inference-cost-and-break-even)

### How We Add Capacity

| | Vertical scaling (one bigger GPU) | Horizontal scaling (more servers) |
|---|---|---|
| **When to use it** | The model or longer conversations need more GPU memory, or individual replies need a faster GPU. | One server delivers replies fast enough at normal load but can’t keep up with peak traffic. |
| **How it works** | Move to an instance with more GPU memory or higher memory bandwidth. | Add `g6.xlarge` replicas behind a load balancer to spread requests across servers. |

**Rule of thumb.** Scale up when a single model instance needs more memory or better per-request performance. Our 4B model fits on one L4, so scaling out is the starting point if peak demand exceeds what one server can sustain. [AWS load balancing and scaling](https://docs.aws.amazon.com/autoscaling/ec2/userguide/autoscaling-load-balancer.html)

## 12. Cloud LLM inference economics

Stage 4.8 compares the same number of ticket-labeling and extraction
requests on EC2 in `us-west-2` and GPT-6 Luna. EC2 costs money while the server is
available, and Luna charges for the text it processes. The cost model uses
**125 requests in progress per server** as its planning limit. The longer
test at 100 verified **67.59 replies/sec** as a more conservative capacity
estimate. [Stage 4.7 measurements](results.md#stage-47--hosted-speed-and-capacity)

At the 100-request load in the cost example, one EC2 instance is estimated
at **$0.83 per hour**, including compute, disk, and IP, versus **$7.06**
for the same request volume on Luna. The comparison uses measured token
usage on the short structured tasks. Longer conversations, idle server
time, and changes in peak traffic affect break-even.
[Cost table, assumptions, and cost per correct answer](results.md#stage-48--inference-cost-and-break-even)

## 13. Lightweight model internals analysis

Use selected representative examples, not a large interpretability study. Inspect the local model hierarchy and shapes, token IDs, logits, next-token probabilities, hidden-state dimensions, frozen/trainable parameters, and learned adapter tensors.

Compare the probability or sequence log probability of an identical answer across pre- and post-training checkpoints of the same model/tokenizer. Inspect DPO preference margins and loss curves. Do not interpret hidden-state changes as causal explanations without evidence.

## 14. Results and visualizations

Generate the static figures and diagrams from completed runs with `visuals/visualizations.py`. Save both formats for each figure in `visuals/svg/` and `visuals/png/`. Link each figure to its supporting results and keep the regeneration commands in `commands.md`.

Use task names that make sense on their own. For the retail support benchmark, identify ticket labeling, detail extraction, and policy decisions as tasks scored against answer keys. Label ratings of written support replies separately.

| Output | Purpose |
|---|---|
| Eight-model benchmark | Compare six local candidates with Luna and DeepSeek. GPU memory measurements apply to local runs. |
| Post-training results | E0 and all five trained checkpoints on retail support and general questions |
| Training curves | SFT/DPO training and validation diagnostics |
| Before/after chart | Distillation improvement and regressions |
| Performance-efficiency charts | Quality vs. GPU memory, runtime, and latency |
| Ablation charts | Adapter-target and beta comparisons |
| Deployment comparison | Student vs. Luna quality, latency, throughput and error rate |
| Cost and break-even charts | Monthly cost vs. volume, cost per request, cost per correct response, capacity limits |
| Privacy/data-flow diagram | Compare self-hosted and proprietary API data paths and limitations |
| Error analysis | Predictions, expected answers, scores, error categories, judge reasons |
| Research paper | Hypotheses, methods, findings, prior work, limitations, and conclusions |

The accuracy, speed, and memory comparison, both training curves, and the chart of fixes and newly missed answers are supporting figures. [Supporting figures and source runs](results.md#supporting-figures)

Do not publish example scores as real results. Mark unavailable metrics as pending, failed, or not applicable with explanations.

## 15. Planned repository organization

Add files and directories only when required by the roadmap. Retain and extend current Phase 1.1 modules before restructuring.

| Path | Responsibility |
|---|---|
| README.md | Project overview, diagrams, and key findings |
| roadmap.md | Research design, implementation stages, and publication plan |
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
- Keep work local by default except approved downloads, explicit API calls, and the single-GPU EC2 deployment. Obtain approval before paid API or infrastructure usage and set budgets. Stop the retained EC2 instance between sessions.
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
