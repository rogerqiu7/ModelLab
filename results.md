# ModelLab development benchmark results

**Qwen3 4B was the strongest local model on this benchmark.** It led the local models on general questions, Sahara ticket labels, and extraction. It matched both hosted models on ticket classification. Luna and DeepSeek still scored higher on general questions, policy decisions, and customer support replies.

## What we tested

| Item | Setup |
| --- | --- |
| Models | Six local instruction-tuned checkpoints and two hosted references, GPT-6 Luna and DeepSeek V4 Pro |
| General development | 25 questions per model, with five each for factual knowledge, arithmetic, reasoning, instruction following, and structured output |
| Sahara development | 50 cases per model, with 13 ticket classification, 13 extraction, 12 policy Q&A, and 12 support replies |
| Local inference | RTX 5050 Laptop GPU, 4-bit weights, BF16 compute, one model loaded at a time |
| Comparable settings | Same prompts, facts, policy excerpts, answer keys, scoring rules, and 128-token output cap |
| Grading | The evaluator checks 25 general answers and 38 Sahara answers per model. GPT-6.1 Terra rubric v1.0 reviews the 12 policy explanations and 12 support replies per model. |
| Run coverage | 16 completed runs, 600 saved candidate replies, 192 completed Terra reviews, and zero request errors in the selected runs |
| Final evaluation | The 100 Sahara and 50 general final cases are held out for the locked evaluation. |

The tables use the judged Sahara run and the full general run for each model. Each run has a `summary.json` scorecard and a `cases.jsonl` file with prompts, replies, answer keys, timings, and any Terra comments. [Dataset manifest](data/evaluation/manifest.json) · [Evaluation commands](commands.md#phase-15--evaluation-runner)

## Local model lineup

Rank follows the measured general development score. Weight downloads are the published checkpoint files on disk. GPU memory figures appear in the timing table.

| Rank | Alias and checkpoint | Parameters | Weight download | Released | General /25 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `qwen3` · Qwen3-4B-Instruct-2507 | 4.0B | ~8.05 GB | 2025 | **15** · [Weights](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/main) |
| 2 | `qwen2` · Qwen2.5-1.5B-Instruct | 1.54B | 3.09 GB | 2024 | **12** · [Weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/model.safetensors) |
| 3 | `granite` · Granite 4.0 350M | ~350M | 705 MB | 2025 | 5 · [Weights](https://huggingface.co/ibm-granite/granite-4.0-350m/blob/main/model.safetensors) |
| 4 | `qwen` · Qwen2.5-0.5B-Instruct | 490M | 988 MB | 2024 | 4 · [Weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/model.safetensors) |
| 5 | `smollm` · SmolLM2-360M-Instruct | ~360M | 724 MB | 2024 | 3 · [Weights](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/main/model.safetensors) |
| 6 | `gemma` · Gemma 3 270M IT | ~270M | 536 MB | 2025 | 1 · [Weights](https://huggingface.co/google/gemma-3-270m-it/tree/main) |

## Scores

Ticket labels require an exact match. Extraction requires a raw JSON object with the correct fields and values. Policy decisions require the correct opening label. Terra grades the quality of the policy explanation and the support reply from 1 to 5.

| Model | General /25 | Ticket labels /13 | Extraction /13 | Policy decisions /12 | Terra policy correctness /5 | Terra support correctness /5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Qwen3 4B** | **15** | **13** | **9** | **5** | **3.08** | **3.58** |
| Qwen2 1.5B | 12 | 3 | 0 | 5 | 2.08 | 2.17 |
| Granite 350M | 5 | 0 | 0 | 0 | 1.17 | 1.33 |
| Qwen 0.5B | 4 | 0 | 0 | 0 | 1.75 | 1.33 |
| SmolLM2 360M | 3 | 0 | 0 | 0 | 1.83 | 1.33 |
| Gemma 270M | 1 | 0 | 0 | 0 | 1.00 | 1.83 |
| Luna | 23 | 13 | 12 | 8 | 3.92 | 4.75 |
| DeepSeek | 20 | 13 | 2 | 8 | 4.00 | 4.75 |

### General scores by category

| Model | Factual /5 | Arithmetic /5 | Reasoning /5 | Instruction following /5 | Structured output /5 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B | 4 | 0 | 3 | 4 | 4 |
| Qwen2 1.5B | 3 | 2 | 5 | 2 | 0 |
| Granite 350M | 0 | 0 | 2 | 0 | 3 |
| Qwen 0.5B | 0 | 0 | 4 | 0 | 0 |
| SmolLM2 360M | 1 | 0 | 1 | 0 | 1 |
| Gemma 270M | 0 | 0 | 1 | 0 | 0 |
| Luna | 4 | 5 | 5 | 5 | 4 |
| DeepSeek | 5 | 3 | 4 | 5 | 3 |

In the earlier Sahara runs without Terra, Luna scored 13/13 on extraction and DeepSeek scored 3/13. The judged runs generated fresh replies and scored 12/13 and 2/13. Both rounds show the same 10-case advantage for Luna under the raw JSON rule. [Earlier Luna run](results/evaluation/20261224T171737-luna-sahara_dev-7dc0295d/summary.json) · [Earlier DeepSeek run](results/evaluation/20261224T172005-deepseek-sahara_dev-fface2d2/summary.json)

## What the saved replies show

| Finding | Evidence |
| --- | --- |
| Qwen3's arithmetic score reflects the reply format | It reached the right number on all five arithmetic questions, including `91` envelopes, and gave an explanation each time. The tasks call for a number by itself, so the recorded score is 0/5. [General replies](results/evaluation/20261225T154108-qwen3-general_dev-1b934b42/cases.jsonl) |
| Qwen3 made the biggest local gain on Sahara | It got all 13 ticket labels right and all 13 extraction replies passed the JSON and schema checks. It got every extraction issue label right, with 12/13 order IDs and 9/13 product names correct. One reply put a tracking number in the order ID field. [Sahara replies](results/evaluation/20261225T154159-qwen3-sahara_dev-f6c8b257/cases.jsonl) |
| Qwen3 still needs work on policy and support | One return reply started with `Eligible` and then explained that the item was outside the 30-day window. Another assumed an order had yet to ship when the case gave no shipping status. Terra gave its policy explanations 3.08/5 for correctness and its support replies 3.58/5. [Sahara replies and reviews](results/evaluation/20261225T154159-qwen3-sahara_dev-f6c8b257/cases.jsonl) |
| Qwen2 found useful details but often missed the expected format | It went 5/5 on general reasoning. On the broken mixer case it found the order ID, product, and issue label, then wrapped the object in a Markdown code fence. All 13 Sahara extraction replies failed the raw JSON check. [Sahara replies](results/evaluation/20261225T153555-qwen2-sahara_dev-3dbda591/cases.jsonl) |
| The original four struggled on both format and substance | Each got 0/38 on the automatic Sahara checks. Granite still produced valid JSON on 13/13 extraction cases and followed the schema on 7/13. Its mixer reply used the correct issue label plus extra description in the field. On a separate policy case, it incorrectly approved a return after 47 days. [Granite replies](results/evaluation/20261225T141558-granite-sahara_dev-3225d3b0/cases.jsonl) |
| Luna and DeepSeek each had strengths | Both averaged 4.75/5 for support correctness. Luna's support replies were more concise per Terra, 4.92 versus 4.33. DeepSeek scored slightly higher on policy correctness, 4.00 versus 3.92. In the judged run, DeepSeek wrapped 10 extraction replies in Markdown, and both models mistook a tracking number for an order ID on one case. [Luna replies](results/evaluation/20261224T172715-luna-sahara_dev-06627e76/cases.jsonl) · [DeepSeek replies](results/evaluation/20261224T172925-deepseek-sahara_dev-cb71e1e8/cases.jsonl) |

## Inference timing and memory

Median full-reply time comes from `inference.elapsed_seconds`. Local measurements include prompt preparation and decoding after warm-up and model loading. Hosted measurements include the API round trip. Terra review time is recorded independently. Peak memory is the maximum PyTorch allocated value observed on the Sahara run.

| Model | Sahara median | General median | Sahara peak allocated VRAM |
| --- | ---: | ---: | ---: |
| Qwen3 4B | 2.26 s | 0.38 s | 2.61 GiB |
| Qwen2 1.5B | 1.76 s | 0.15 s | 1.13 GiB |
| Granite 350M | 1.89 s | 0.71 s | 0.35 GiB |
| Qwen 0.5B | 1.98 s | 0.73 s | 0.46 GiB |
| SmolLM2 360M | 4.06 s | 1.37 s | 0.28 GiB |
| Gemma 270M | 2.30 s | 0.96 s | 0.39 GiB |
| Luna | 1.02 s | 0.91 s | — |
| DeepSeek | 1.56 s | 1.24 s | — |

Qwen2 was the fastest local model by median on both sets. SmolLM2 had unusual slow requests on general questions, including a three-token reply that took about 45 seconds. These are observed development timings, with different reply lengths and separate local and API runs. The AWS deployment comparison will measure both endpoints from the same client under a shared workload. [SmolLM2 general replies](results/evaluation/20261225T135255-smollm-general_dev-bc3455fb/cases.jsonl) · [Deployment plan](README.md#stage-4--cloud-inference-and-economic-evaluation)

## Selected student and next experiment

Qwen3-4B-Instruct-2507 is the selected student. Run a short laptop fine-tuning pilot to check memory and runtime. The untouched checkpoint is E0 for the before-and-after comparison. Use matched evaluation settings to test for Sahara gains and general regressions, and compare the tuned checkpoint with Luna on the frozen Sahara test after locking the setup.

### Before-and-after development comparison

| Model | General /25 | Sahara ticket labels /13 | Sahara extraction /13 | Sahara policy decisions /12 | Terra policy correctness /5 | Terra support correctness /5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B before training (E0) | 15 | 13 | 9 | 5 | 3.08 | 3.58 |
| GPT-6 Luna | 23 | 13 | 12 | 8 | 3.92 | 4.75 |
| Qwen3 4B after distillation and fine-tuning | ? | ? | ? | ? | ? | ? |

Qwen3 trains on separate Sahara questions and answers. After training, rerun the same 75 development cases with the same prompts, settings, and scoring to fill the last row. This includes the general question about which organ pumps blood. Use the frozen final sets for the final comparison after locking the checkpoint and evaluation setup.

## Run files

| Model | Sahara summary | General summary |
| --- | --- | --- |
| Qwen3 4B | [Sahara](results/evaluation/20261225T154159-qwen3-sahara_dev-f6c8b257/summary.json) | [General](results/evaluation/20261225T154108-qwen3-general_dev-1b934b42/summary.json) |
| Qwen2 1.5B | [Sahara](results/evaluation/20261225T153555-qwen2-sahara_dev-3dbda591/summary.json) | [General](results/evaluation/20261225T153520-qwen2-general_dev-8715c21b/summary.json) |
| Granite 350M | [Sahara](results/evaluation/20261225T141558-granite-sahara_dev-3225d3b0/summary.json) | [General](results/evaluation/20261225T140017-granite-general_dev-d2c051ef/summary.json) |
| Qwen 0.5B | [Sahara](results/evaluation/20261225T140111-qwen-sahara_dev-5234d685/summary.json) | [General](results/evaluation/20261225T135010-qwen-general_dev-39b22b03/summary.json) |
| SmolLM2 360M | [Sahara](results/evaluation/20261225T140605-smollm-sahara_dev-857f2129/summary.json) | [General](results/evaluation/20261225T135255-smollm-general_dev-bc3455fb/summary.json) |
| Gemma 270M | [Sahara](results/evaluation/20261225T141139-gemma-sahara_dev-36f81da8/summary.json) | [General](results/evaluation/20261225T135827-gemma-general_dev-723facc2/summary.json) |
| Luna | [Sahara](results/evaluation/20261224T172715-luna-sahara_dev-06627e76/summary.json) | [General](results/evaluation/20261224T171904-luna-general_dev-491e4340/summary.json) |
| DeepSeek | [Sahara](results/evaluation/20261224T172925-deepseek-sahara_dev-cb71e1e8/summary.json) | [General](results/evaluation/20261224T172233-deepseek-general_dev-b91f728a/summary.json) |
