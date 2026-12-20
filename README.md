# ModelLab

**Small-language-model benchmarking, parameter-efficient post-training, and applied LLM research**

ModelLab is a local-first research and engineering project that investigates how open-weight language models perform across realistic business tasks, how post-training changes their behavior, and what those changes cost in computation.

The project uses Python, PyTorch, Hugging Face Transformers, PEFT, TRL, and an NVIDIA laptop GPU. Its goal is to demonstrate reproducible model-level engineering and experimental research without requiring large-scale pretraining or production infrastructure.

**Project status:** Stage 1.1 setup, model checks, and the inference walkthrough are available. The architecture, datasets, and experiment settings below are a working plan. See [commands.md](commands.md) for environment setup and the Phase 1.1 command guide.

## 1. Research objectives

ModelLab investigates three primary dimensions: task-specific quality, retention of general capabilities, and computational efficiency.

| Research question | Investigation |
|---|---|
| How do compact instruction-tuned models from different developers compare? | Benchmark Qwen, SmolLM2, Gemma, and Granite on identical tasks. |
| Does supervised fine-tuning improve performance on a specialized business domain? | Compare a baseline with SFT using LoRA and QLoRA. |
| What does preference optimization add? | Continue each SFT branch with DPO and compare it with its parent checkpoint. |
| What is the cost of improved quality? | Measure trainable parameters, training duration, peak GPU memory, inference latency, and throughput. |
| Which adaptation choices matter most? | Ablate LoRA target modules and DPO beta while holding other settings constant. |
| Does specialization cause regressions? | Evaluate every core checkpoint against an unchanged general-capabilities benchmark. |

The aim is to characterize performance-efficiency trade-offs on the selected tasks and hardware, not to establish that one model or training method is universally superior.

## 2. Environment and scope

| Item | Plan |
|---|---|
| Language | Python |
| Frameworks | PyTorch, Hugging Face Transformers, Datasets, PEFT, TRL |
| Quantization | bitsandbytes, including NF4 where compatible |
| Evaluation | Python, scikit-learn, deterministic scorers, LLM-as-a-Judge |
| Results | JSON/JSONL/CSV, charts, loss and profiling logs |
| Dashboard | HTML, CSS, JavaScript, Chart.js, lightweight Python localhost server |
| Hardware | NVIDIA RTX 5050 Laptop GPU (8 GB VRAM), 16 GB system RAM |
| Development environment | Windows, CUDA |
| Experiment tracking | Local files first; Weights & Biases optional |

Use one GPU-resident model at a time, short input/output sequences, and small physical batches. Start with a compatibility smoke test and profile memory before committing to full runs. Pin compatible dependency versions and model revisions after validation. Do not silently substitute models, quantization schemes, or training settings.

Full-model training, large-scale RLHF/GRPO, pretraining from scratch, cloud deployment, Kubernetes, RAG, vector databases, and agent orchestration are intentionally outside scope. Existing application-layer experience does not need to be duplicated here.

## 3. Model selection

### 3.1 Benchmarking models

| Model | Developer | Approximate parameters | Model ID |
|---|---|---:|---|
| Qwen2.5-0.5B-Instruct | Alibaba Qwen | 0.49B | [Qwen/Qwen2.5-0.5B-Instruct](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct) |
| SmolLM2-360M-Instruct | Hugging Face | 0.36B | [HuggingFaceTB/SmolLM2-360M-Instruct](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct) |
| Gemma 3 270M IT | Google DeepMind | 0.27B | [google/gemma-3-270m-it](https://huggingface.co/google/gemma-3-270m-it) |
| Granite 4.0 350M | IBM | 0.35B | [ibm-granite/granite-4.0-350m](https://huggingface.co/ibm-granite/granite-4.0-350m) |

These are instruction-tuned starting checkpoints, not untouched pretraining-only base models. Benchmark the original checkpoints before any ModelLab training; the Qwen checkpoint is also the smoke model, but its quick smoke run is separate from its full benchmark run. Compare the checkpoints as individual models, not as proof that an entire vendor's model family is better. Measure exact parameter counts from the loaded models.

For the main comparison, use text-only input, native chat templates, direct-answer/non-thinking modes where applicable, comparable 4-bit loading on the same GPU, identical semantic prompts, and a shared output-token cap. Record realized token counts, effective precision, any CPU offload, decoding settings, and software versions. If a model cannot run under the shared configuration, flag its result as non-comparable rather than hiding the difference.

Gemma access may require agreeing to its Hugging Face license terms. Respect all model licenses and access requirements.

### 3.2 Selecting the post-training model

Do not choose the post-training model in advance. After benchmarking all four candidates, select one based on business-task quality, general-capability regressions, inference speed and memory, and training feasibility on the laptop. Record the evidence and trade-offs; do not hide them in an unexplained composite score. Run the primary SFT and DPO experiments on that candidate only, comparing every adapted checkpoint with its own untouched benchmark baseline. Do not fine-tune all four candidates.

The benchmark winner's untouched instruction-tuned checkpoint becomes E0. Its SFT and DPO checkpoints form the post-training experiment series.

### 3.3 Model inspection and inference profiling

For every benchmark model, inspect architecture, layer count, attention and feed-forward projections where exposed, hidden dimensions, tokenization, native chat formatting, special tokens, and parameter counts. Run representative prompts and inspect logits, next-token probabilities, and selected hidden-state dimensions. Demonstrate how generation settings affect output using a small separate experiment.

Measure warm inference latency, time to first token where supported, generated tokens, tokens per second, and peak allocated/reserved VRAM. Report cold load time separately. Use GPU synchronization and warm-up runs; compare a fixed performance prompt set and short output caps. Do not conflate a longer response with slower token generation.

## 4. Business domain: e-commerce customer support

Use a fictional online retailer inspired by common large e-commerce workflows, not actual Amazon customer records, proprietary systems, policies, or branding.

Support scenarios include returns, refunds, missing deliveries, damaged items, incorrect items, duplicate charges, cancellations, account issues, and product inquiries.

| Task | Example input | Expected behavior | Primary metrics |
|---|---|---|---|
| Ticket classification | Package marked delivered but never received | Assign the missing-package category | Accuracy, macro precision/recall/F1 |
| Information extraction | Order 58321 for a laptop was charged twice | Extract order ID, product, and issue using required JSON fields | Schema validity, exact field accuracy |
| Policy-grounded QA | Provided policy allows unopened electronics returns within 30 days; customer purchased 14 days ago | Answer eligibility correctly and avoid inventing exceptions | Expected decision accuracy, policy adherence |
| Response generation | Customer complains about a late delivery | Acknowledge issue, provide appropriate next step, avoid unsupported guarantees | Judge rubric, human spot check |

Preference optimization is applied to responses from these same tasks. For example, given an identical refund complaint and policy, a chosen answer accurately explains eligibility and next steps, while the rejected answer invents a refund guarantee. Other preference pairs test correct classification, valid formatting, appropriate uncertainty, or concise helpfulness.

## 5. Data engineering

Define an explicit category taxonomy, output schemas, fictional retailer policy document, task definitions, and labeling rules before generating datasets. Cases should vary in wording, missing fields, ambiguous situations, policy exceptions, customer tone, and difficulty.

| Dataset | Target size | Purpose |
|---|---:|---|
| SFT training | 320 examples | Teach desired business-task behavior |
| SFT validation | 64 examples | Monitor loss and select settings |
| DPO training | 160 chosen/rejected pairs | Optimize preferences |
| DPO validation | 40 pairs | Monitor preference optimization |
| Business evaluation | 100 examples | Final held-out specialization evaluation |
| General capabilities evaluation | 100 examples | Measure regressions on tasks outside retail support |

Target approximately balanced task representation. For example, the business test set may contain 25 examples per task. General evaluation should use small answerable factual, numeric, reasoning, instruction-following, and structured-output tasks, with public benchmark subsets or original examples as appropriate; document sources, licenses and contamination limitations.

Rules:

- Use synthetic customer data; never use actual customer PII or confidential workplace data.
- Split by underlying scenario/template group before creating paraphrases or preference pairs. Prevent near-duplicate cases from crossing train, validation, and test boundaries.
- Record example IDs, task labels, source/generation method, scenario IDs, expected answer or rubric, and split.
- Manually audit samples for correctness, ambiguity, realistic difficulty, and quality. Do not use an LLM-generated label as unquestioned ground truth.
- Include policy context with policy-grounded prompts, including policies not memorized during training.
- Freeze and version test sets before training. Develop configurations on validation data, not final test data.
- Record dataset versions, hashes, counts, and any exclusions.

## 6. Automated evaluation

Build one reusable evaluation pipeline that accepts a model/checkpoint, dataset, and generation configuration and produces comparable per-example records and aggregated results.

### Deterministic metrics

- Strict and normalized exact match where the answer format warrants it.
- Numeric match for standalone numeric answers.
- Classification accuracy, macro precision, recall, F1, and confusion matrices.
- JSON parsing, schema validation, and field-level accuracy.
- Policy decision correctness and explicit expected constraints.
- Optional semantic similarity as an auxiliary diagnostic, not proof of factual correctness.

Report task-specific metrics rather than hiding different failure modes in one aggregate. If using a macro aggregate, define its normalization and weighting explicitly.

### LLM-as-a-Judge

Use an independently selected stronger external judge with a fixed model version, prompt, rubric, and scoring scale. The model being evaluated must not serve as its own judge.

| Rubric dimension | What it measures |
|---|---|
| Correctness | Facts, classifications, and decisions match supplied evidence |
| Helpfulness | The response addresses the user's issue and offers suitable next steps |
| Policy adherence | No unsupported refunds, guarantees, or invented rules |
| Tone | Appropriate empathy, clarity, and professionalism |
| Conciseness | Relevant and sufficiently complete without unnecessary content |

Evaluate individual responses on a consistent scale such as 1–5, and compare pairs for selected checkpoint comparisons. Allow ties and record judge reasons. Blind model/checkpoint identity, randomize answer order and check position sensitivity on a subset. Manually review a sample of judge decisions for agreement, bias, and systematic mistakes.

Reuse a fixed, representative subset of roughly 30–50 applicable open-ended cases per configuration, subject to budget and available cases. Cache judge outputs. Keep deterministic scores separate from subjective judge scores; do not present judge opinions as ground truth. The judge provider/model is intentionally not yet selected. Keys must be supplied through local environment configuration and never committed. The saved-results dashboard must work without judge access.

### Evaluation outputs

Store expected outputs, raw and parsed predictions, metric values, error tags, judge results when applicable, latency, token counts, and run IDs. Expose errors for manual inspection, including invalid JSON, wrong categories, incorrect extraction, hallucinated policy, omission, verbosity, and generation truncation.

## 7. Post-training experiments

SFT teaches the model demonstrated correct answers; DPO optimizes preference between chosen and rejected responses. LoRA and QLoRA specify how parameters are adapted: LoRA trains low-rank adapters on a frozen higher-precision model; QLoRA trains adapters on a frozen quantized base.

| ID | Checkpoint | Purpose |
|---|---|---|
| E0 | Untouched instruction-tuned checkpoint selected from the four-model benchmark | No additional ModelLab training |
| E1 | SFT + LoRA | Higher-precision base with trainable adapters |
| E2 | SFT + QLoRA | 4-bit frozen base with trainable adapters |
| E3 | E1 followed by DPO + LoRA | Preference optimization starting from E1 |
| E4 | E2 followed by DPO + QLoRA | Preference optimization starting from E2 |

The two SFT results for the selected model are saved and reused as starting points for DPO; there are four primary training jobs, not five independent full training jobs. The selected model's benchmark results provide the matching E0 baseline.

Each DPO branch must reference its own frozen SFT checkpoint (E1 or E2). With PEFT, use a correctly configured frozen adapter/reference or precompute reference log probabilities where supported. Simply disabling the SFT adapter would revert to the original model and change the experiment. Verify reference behavior on a small sample.

For fair interpretation, evaluate E0 in both higher precision and 4-bit precision, recording these as separate loading conditions. Compare a trained model against the baseline with the corresponding precision. For E1/E2 comparisons, optionally evaluate both in a common inference precision to distinguish training effects from deployment precision; record the conditions separately from native-precision efficiency results.

### Starting SFT configuration

| Setting | Value |
|---|---|
| Training examples | 320 |
| Epochs | 2 |
| Per-device batch size | 1 |
| Gradient accumulation | 8 |
| Effective batch size | 8 |
| Approximate optimizer updates | 80 |
| Maximum sequence length | 256 tokens |
| Learning rate | 2e-4 |
| LoRA rank / alpha / dropout | 8 / 16 / 0.05 |
| Target modules | All supported language-model linear projections |
| Base precision | BF16 for LoRA; 4-bit NF4 for QLoRA with compatible compute dtype |

Use a consistent supervised completion masking strategy, optimizer, scheduler, seed, data order, and adapter settings. Verify that adapter parameters are trainable and base weights are frozen. Check that sequence truncation does not remove required reference answers.

### Starting DPO configuration

| Setting | Value |
|---|---|
| Training preference pairs | 160 |
| Epochs | 1 |
| Per-device batch size | 1 pair |
| Gradient accumulation | 4 |
| Effective batch size | 4 pairs |
| Approximate optimizer updates | 40 |
| Maximum sequence length | 256 tokens per prompt-completion sequence |
| Learning rate | 5e-5 |
| Beta | 0.1 |

The core plan totals approximately 240 optimizer updates (2 x 80 SFT + 2 x 40 DPO), excluding pilots, reference preprocessing, evaluations, ablations and optional repeats. DPO operates on two completions per pair, so updates are not directly equivalent to SFT compute.

Run a 20-update SFT pilot and a short DPO memory/speed pilot first. Estimate full runtime from measured speed and memory. Adjust sequence length, batch settings, or gradient checkpointing only if necessary, documenting matched changes across comparable branches. Target settings are hypotheses, not guaranteed optimal hyperparameters or guaranteed VRAM fit.

Save adapters and metadata separately for every run. Verify reloading reproduces the intended behavior. Track training/validation loss, preference margins and accuracy where applicable, optimizer updates, runtime, peak VRAM, and trainable/total parameters.

## 8. Controlled experiments and ablations

| Comparison | Question |
|---|---|
| E0 vs. E1 and E2 | Does task adaptation help at matched inference conditions? |
| E1 vs. E2 | What quality and resource differences are observed between LoRA and QLoRA? |
| E1 vs. E3; E2 vs. E4 | How does preference optimization change behavior relative to its SFT parent? |
| E3 vs. E4 | How do the final native-precision pipelines compare? |
| Q/V vs. all-linear adapters | Do more adapter target modules justify the additional parameters and memory? |
| DPO beta 0.05 vs. 0.1 vs. 0.5 | How does preference-optimization strength affect quality and regressions? |

Run the adapter ablation on one selected fixed training branch; compare it with the existing all-linear result. Run beta ablations on one selected fixed SFT parent; reuse its existing beta 0.1 result. These add approximately three training configurations. Hold other experimental factors constant.

Optional: add a continued-SFT control with comparable training budget to distinguish DPO-specific effects from additional training; without it, describe DPO comparisons as observed pipeline changes rather than isolated causal effects. Repeat the most important result with an additional training seed as budget permits.

### Research methodology and limits

- Record hypotheses and controlled variables before training.
- Use fixed, versioned evaluation sets, reproducible seeds, pinned model and dependency revisions, and per-run manifests.
- Use validation sets for selecting settings; report final test results without tuning against them.
- Report paired per-example changes and paired bootstrap confidence intervals for selected metrics where appropriate. With small test sets, avoid treating tiny differences as definitive.
- Review individual successes and failures; investigate regressions on the general-capabilities set.
- State uncertainty due to dataset size, synthetic domain, hardware, release date differences, model architecture, quantization, judge bias, and training-seed variability.

## 9. Lightweight model internals analysis

Use selected representative examples, not a sprawling interpretability study. Inspect model hierarchy and shapes, token IDs, logits, next-token probabilities, sample hidden-state dimensions, frozen vs. trainable parameters, and learned adapter tensors.

For a selected correct classification, compare the probability or sequence log probability of an identical answer across pre- and post-training checkpoints of the same tokenizer/model. Inspect DPO preference margins and loss curves. Do not interpret hidden-state changes as causal explanations without evidence.

## 10. Results, visualization and dashboard

Generate a static results bundle from completed runs so every chart can be reproduced from recorded data.

| Output | Purpose |
|---|---|
| Four-model leaderboard | Accuracy by task, judge scores, latency, throughput, peak VRAM |
| Post-training results table | E0–E4 business metrics and general-capability metrics |
| Training curves | SFT/DPO training and validation diagnostics |
| Before/after chart | Improvement and regression across task categories |
| Performance-efficiency chart | Accuracy and GPU memory or training time |
| Ablation charts | Adapter-target and beta comparisons |
| Error explorer | Raw responses, expected answers, scored fields, failure categories, judge reasons |
| Research report | Hypotheses, methods, results, interpretation, limitations and next steps |

Do not publish example scores as real results. Display unavailable metrics as pending, failed, or not applicable with an explanation.

### Interactive localhost dashboard (final stage)

Build a simple, original interface using HTML/CSS/JavaScript, Chart.js and a lightweight Python server bound to localhost. Proposed views:

1. Overview and model leaderboard.
2. Model Explorer: metadata, architecture and tokenization examples.
3. Training Experiments: compare checkpoint quality, general regressions and losses.
4. Evaluation Explorer: filter by model, task, metric and error type.
5. Efficiency and Ablations: visualize resource costs and controlled comparisons.
6. Research Findings: summarize conclusions and link to the report.
7. Model Playground: optional live inference for one selected locally loaded model, with a sequential comparison mode.

The main dashboard must load saved experiment results without GPU, model downloads, training, or API keys. The live playground is separate and may require GPU access and locally available model weights. Avoid loading all models together just to display a comparison.

## 11. Implementation roadmap

### Stage 1 — Model exploration and evaluation

1. Set up a small Python environment and verify CUDA, bitsandbytes, and model access.
2. Implement a shared model loader, tokenizer/chat template adapter, inference function, inspection utilities, and memory profiler.
3. Define fictional retailer scenarios, policy, schemas, and business evaluation tasks.
4. Create and validate frozen business and general-capability evaluation sets, plus development samples.
5. Implement deterministic metrics, a task-based evaluator, and independent LLM-as-a-Judge integration.
6. Run a short smoke check, then benchmark all four candidate checkpoints under comparable conditions. The Qwen checkpoint is benchmarked once in the full run even though it also has the `smoke` alias.
7. Export per-example results, comparison tables, and charts.

**Completion gate:** All four selected models are tested, any incompatibility is explicitly documented, and the reproducible evaluation pipeline produces inspectable metrics and profiling data.

### Stage 2 — Fine-tuning and model adaptation

1. Finish SFT data, train/validation splits, preference data, and contamination checks.
2. Select the post-training model from the four-model benchmark, confirm training feasibility, and establish its E0 baseline in the two precision conditions.
3. Run the training pilot and verify adapter configuration, masking, runtime, and memory.
4. Train E1 and E2, save adapters and checkpoints, plot training/validation loss.
5. Reload both adapters and evaluate them through the Stage 1 pipeline.
6. Analyze specialization improvements, JSON validity, mistakes, and general-capability regressions.

**Completion gate:** E0, E1 and E2 have comparable business/general evaluation results and resource measurements; saved adapters reload successfully.

### Stage 3 — Post-training and applied research

1. Verify DPO chosen/rejected data quality and the frozen reference behavior.
2. Continue each SFT branch with DPO to produce E3 and E4.
3. Evaluate and compare all five primary configurations.
4. Run target-module and beta ablations; repeat a key experiment if feasible.
5. Analyze errors, regression metrics, uncertainty, and selected model internals.
6. Generate final charts and write the research report.
7. Build the localhost dashboard from saved results and verify both GPU-free browsing and the separate playground if implemented.
8. Update the README with verified results, limitations, reproducible usage instructions and screenshots.

**Completion gate:** The experiment matrix, evaluation records, ablation findings, report, and interactive dashboard are independently inspectable. Every numerical claim corresponds to a saved run.

## 12. Planned repository organization

The following is a proposed layout, not an instruction to scaffold every directory before it is needed. Keep modules small and use straightforward Python rather than an elaborate framework.

| Path | Responsibility |
|---|---|
| README.md | Project entry point, specification, results and navigation |
| configs/ | Model, generation, dataset and experiment configurations |
| data/ | Dataset definitions, synthetic examples and split manifests |
| src/modellab/ | Model loading, inference, inspection, metrics, evaluation, training and experiment orchestration |
| tests/ | Metric, schema, data integrity, and configuration tests |
| results/ | Run manifests, predictions, metrics and resource measurements |
| reports/ | Generated charts and concise research report |
| dashboard/ | Local HTML/CSS/JS interface and small server integration |

Store downloaded weights outside Git. Ignore bulky checkpoints, environment files, credentials and transient caches; retain lightweight metadata and representative outputs. Document how to obtain or recreate adapters without committing large artifacts.

## 13. Planned execution modes

The final CLI should expose a few clear workflows rather than many competing entry points. The exact command syntax will be decided when implementation begins.

| Mode | Behavior |
|---|---|
| Quick demo | Load one small model, inspect it and evaluate a small sample |
| Benchmark | Run selected baseline/checkpoint evaluations against frozen datasets |
| Train | Run a named SFT or DPO configuration and save an artifact |
| Analyze | Aggregate saved results and generate charts and comparisons |
| Dashboard | Serve cached results on localhost; live inference only on request |
| Full experiment | Run the selected core experiments sequentially, with explicit opt-in for training and paid judge requests |

Each full run should have a unique ID and manifest with model revision, dataset version, task/generation settings, seed, training configuration (when applicable), device/software metadata, timing, artifact paths and status. Support resuming or skipping successful work where practical. Avoid accidental paid judge calls during tests or dashboard browsing.

## 14. What recruiters can inspect

| Evidence | Skill demonstrated |
|---|---|
| Four-model benchmark and profiling | Open-weight LLM engineering, quantization, inference efficiency |
| Reusable evaluation pipeline and task metrics | ML evaluation, model comparison, regression detection |
| Versioned data and preference pairs | Dataset engineering and data quality |
| Five checkpoint conditions | SFT, LoRA, QLoRA, DPO, adapter management |
| Controlled ablations and report | Applied research design and empirical analysis |
| Model inspection and diagnostics | Practical understanding of transformer internals |
| Cached results dashboard and reproducible commands | Software engineering, experiment reproducibility, research communication |

## 15. Results and resume guidance

**Results pending.** The final README should lead with the key measured findings and two or three useful charts, link to the dashboard and full research report, and retain this specification as a reference (either here or in a linked project-design document if it grows).

Suggested resume bullets after completion; revise using measured figures and only claim work actually performed:

- Built a reproducible LLM experimentation framework benchmarking four open-weight models across business-task performance, general capabilities, inference throughput, and GPU memory usage.
- Implemented parameter-efficient post-training with SFT, LoRA, QLoRA, and DPO using PyTorch, Transformers, PEFT and TRL on a single 8 GB GPU.
- Developed task-specific automated evaluations, LLM-as-a-Judge scoring, and regression analysis for e-commerce customer support.
- Designed controlled ablation experiments to characterize accuracy, preference alignment, and computational efficiency trade-offs; published experiment results and an interactive results explorer.

## 16. Development principles for collaborators and coding agents

- Follow the roadmap in order; do not build the dashboard or training platform before a working, tested evaluation pipeline exists.
- Prefer simple, readable Python and focused modules over unnecessary abstraction, orchestration, or services.
- Provide code incrementally with clear filenames, execution instructions, and explanatory comments when implementation begins.
- Validate each feature with a small run before scaling it. Reuse shared model and evaluation logic across every checkpoint.
- Never invent measured results or conceal failed or incompatible configurations.
- Treat the experiment settings as starting values. Propose and document any deviation before running expensive experiments; preserve fairness across comparison branches.
- Keep all work local by default except approved model downloads and optional external judge calls. Ask before actions that incur cost or significantly expand scope.
- Update this README and experiment manifests as decisions are made and results verified.

## References

- [Qwen2.5-0.5B-Instruct model card](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct)
- [SmolLM2-360M-Instruct model card](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct)
- [Gemma 3 270M IT model card](https://huggingface.co/google/gemma-3-270m-it)
- [Granite 4.0 350M model card](https://huggingface.co/ibm-granite/granite-4.0-350m)
- [Transformers](https://huggingface.co/docs/transformers/)
- [PEFT](https://huggingface.co/docs/peft/)
- [TRL](https://huggingface.co/docs/trl/)

