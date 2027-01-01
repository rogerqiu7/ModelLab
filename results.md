# ModelLab results

The domain-specific cases test customer support for Sahara, a fictional online retailer.

## Setup and smoke checks

<a name="verified-laptop-environment"></a>

### Verified local environment

The local runs reported here were performed on the **Alienware 16 Aurora laptop (AC16250)**. The same computer was used to call the hosted APIs.

| Component | Specification |
| --- | --- |
| Operating system | Windows 11 Home 26H2, 64-bit |
| CPU | Intel Core 7 240H, 10 cores (6 performance and 4 efficiency), 16 threads |
| Discrete GPU | NVIDIA GeForce RTX 5050 Laptop GPU, 8 GB GDDR7 |
| Integrated graphics | Intel Graphics |
| System memory | 16 GB DDR5 |
| Storage | 512 GB SK hynix PVC10 NVMe SSD |

| Check | Recorded result |
| --- | --- |
| Software | Python 3.12.13, PyTorch `2.11.0+cu128`, CUDA 12.8, and bitsandbytes `0.51.0` |
| GPU compatibility | Compute capability `(12, 0)`, BF16 supported |
| CUDA | Tensor operation returned `[2, 4, 6]` |
| GPU memory | 6.89 GiB free of 7.96 GiB total at the time of the check |
| NF4 | CUDA forward pass returned `OK` with output shape `(1, 32)`, packed weights in `torch.uint8`, and BF16 compute |

The NF4 check passed with Triton absent. The warning concerned FLOP counting for Triton kernels. Free GPU memory varies by run. [Setup and check commands](commands.md#phase-11--setup-and-smoke-test)

### Hosted API smoke checks

Both providers passed twice. Each measurement is one end-to-end request, including network and provider latency.

| Returned model ID | First reply | Repeat reply |
| --- | ---: | ---: |
| `gpt-6-luna` | [2.25 s](results/api_smoke/20261222T151045-luna-639c1395.json) | [2.48 s](results/api_smoke/20261222T235449-luna-ac0e9f8d.json) |
| `deepseek-v4-pro` | [1.50 s](results/api_smoke/20261222T151314-deepseek-d5dcc24c.json) | [1.65 s](results/api_smoke/20261222T235455-deepseek-a69aa19d.json) |

## Saved inference profiles

Each profile measured 12 replies per model using four fixed prompts, 4-bit NF4 weights, BF16 compute, and greedy decoding. The table covers the three saved four-model profiles. Generation timing started after prompt preparation and ended when the reply completed.

| Model | Range of median reply times | Peak allocated VRAM |
| --- | ---: | ---: |
| Qwen 0.5B | 0.680–1.108 s | 0.45 GiB |
| SmolLM2 | 0.823–1.108 s | 0.43 GiB |
| Gemma | 0.766–0.995 s | 0.37 GiB |
| Granite | 0.628–0.860 s | 0.38 GiB |

The profiling logs lack resolved model revisions. The project also saved two Qwen-only checks. Qwen2 and Qwen3 timing and memory appear in the development benchmark below. [First profile](results/inference/20261222T155703-all-56732582.json) · [Second profile](results/inference/20261222T160459-all-e3553f7a.json) · [Third profile](results/inference/20261222T235200-all-562ed89a.json) · [Profiling commands](commands.md#phase-12--inference-profiling)

## Development benchmark

**Qwen3 4B was the strongest local model on this benchmark.** It led the local models on general questions (15/25) and retail support tasks with answer keys (27/38). It matched both hosted models on ticket classification. Luna and DeepSeek scored higher on general questions, policy decisions, and customer support replies.

### What we tested

| Item | Setup |
| --- | --- |
| Models | Six local instruction-tuned checkpoints and two hosted references, GPT-6 Luna and DeepSeek V4 Pro |
| General development | 25 questions per model, with five each for factual knowledge, arithmetic, reasoning, instruction following, and structured output |
| Retail support development | 50 cases per model, with 13 ticket classification, 13 extraction, 12 policy Q&A, and 12 support replies |
| Local inference | RTX 5050, 4-bit weights, BF16 compute, one model loaded at a time |
| Comparable settings | Same prompts, facts, policy excerpts, answer keys, scoring rules, and 128-token output cap |
| Grading | The evaluator compares 25 general answers and 38 retail support answers with answer keys. For retail support, this covers ticket labeling, detail extraction, and policy decisions. GPT-6.1 Terra rubric v1.0 reviews the 12 policy explanations and 12 support replies per model. |
| Run coverage | 16 completed runs, 600 saved candidate replies, 192 completed Terra reviews, and zero request errors in the selected runs |
| Final evaluation | The 100 retail support and 50 general final cases are held out for the locked evaluation. |

The tables use the retail support run with Terra ratings and the full general run for each model. Each run has a `summary.json` scorecard and a `cases.jsonl` file with prompts, replies, answer keys, timings, and any Terra comments. [Dataset manifest](data/evaluation/manifest.json) · [Evaluation commands](commands.md#phase-15--evaluation-runner)

### Evaluation methods

The retail support evaluation has four types of cases and five scored outputs. Each policy question yields both a decision and an explanation, which we score separately. [General questions](data/evaluation/general_dev.jsonl) · [Retail support task definitions](data/retailer/tasks.md) · [Worked examples](data/retailer/examples.jsonl)

| Task | Evaluation technique | How we evaluate it | Examples |
| --- | --- | --- | --- |
| **General questions** | General capability evaluation | Check the answer and its format against the answer key. | **Q** A box has 7 stacks of 13 envelopes. How many envelopes are in the box? Answer with a number.<br>**A** `91` |
| **Ticket labels** | Single-label, multi-class classification | Count exact matches to the expected label. | **Q** What label fits a package marked delivered that the customer cannot find?<br>**A** `missing_package` |
| **Detail extraction** | Structured information extraction (slot filling) | Require valid JSON with the expected fields and values. | **Q** Extract the details from “I was charged twice for the laptop on order 0058321.”<br>**A** `{"order_id":"0058321","product":"laptop","issue":"duplicate_charge"}` |
| **Policy decisions** | Policy-conditioned decision classification | Match the opening decision to the answer key. | **Q** Can I return unopened headphones delivered 30 days ago? The store accepts returns through day 30.<br>**A** `eligible` |
| **Policy explanations** | Grounded explanation generation | Terra rates how well the explanation matches the facts and policy (1–5). | **Q** Why can I return those headphones?<br>**A** The headphones are unopened, and day 30 is still within the return window. |
| **Written support replies** | Open-ended customer-support response generation | Terra rates the reply with a rubric (1–5). Charts show correctness. | **Q** My package is two days late. Can you tell me what is going on? Tracking shows it is still in transit.<br>**A** I’m sorry your package is late. Tracking shows it’s still in transit, and I can check for an update. |

### Local model lineup

Rank follows the measured general development score. Weight downloads are the published checkpoint files on disk. GPU memory figures appear in the timing table.

| Rank | Alias and checkpoint | Parameters | Weight download | Released | General /25 |
| ---: | --- | ---: | ---: | ---: | ---: |
| 1 | `qwen3` · Qwen3-4B-Instruct-2507 | 4.0B | ~8.05 GB | 2025 | **15** · [Weights](https://huggingface.co/Qwen/Qwen3-4B-Instruct-2507/tree/main) |
| 2 | `qwen2` · Qwen2.5-1.5B-Instruct | 1.54B | 3.09 GB | 2024 | **12** · [Weights](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct/blob/main/model.safetensors) |
| 3 | `granite` · Granite 4.0 350M | ~350M | 705 MB | 2025 | 5 · [Weights](https://huggingface.co/ibm-granite/granite-4.0-350m/blob/main/model.safetensors) |
| 4 | `qwen` · Qwen2.5-0.5B-Instruct | 490M | 988 MB | 2024 | 4 · [Weights](https://huggingface.co/Qwen/Qwen2.5-0.5B-Instruct/blob/main/model.safetensors) |
| 5 | `smollm` · SmolLM2-360M-Instruct | ~360M | 724 MB | 2024 | 3 · [Weights](https://huggingface.co/HuggingFaceTB/SmolLM2-360M-Instruct/blob/main/model.safetensors) |
| 6 | `gemma` · Gemma 3 270M IT | ~270M | 536 MB | 2025 | 1 · [Weights](https://huggingface.co/google/gemma-3-270m-it/tree/main) |

### Scores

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

#### General scores by category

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

In the earlier retail support runs without Terra, Luna scored 13/13 on extraction and DeepSeek scored 3/13. The judged runs generated fresh replies and scored 12/13 and 2/13. Both rounds show the same 10-case advantage for Luna under the raw JSON rule. [Earlier Luna run](results/evaluation/20261224T171737-luna-sahara_dev-7dc0295d/summary.json) · [Earlier DeepSeek run](results/evaluation/20261224T172005-deepseek-sahara_dev-fface2d2/summary.json)

### What the saved replies show

| Finding | Evidence |
| --- | --- |
| Qwen3's arithmetic score reflects the reply format | It reached the right number on all five arithmetic questions, including `91` envelopes, and gave an explanation each time. The tasks call for a number by itself, so the recorded score is 0/5. [General replies](results/evaluation/20261225T154108-qwen3-general_dev-1b934b42/cases.jsonl) |
| Qwen3 led the local candidates on retail support | It got all 13 ticket labels right and all 13 extraction replies passed the JSON and schema checks. It got every extraction issue label right, with 12/13 order IDs and 9/13 product names correct. One reply put a tracking number in the order ID field. [Retail support replies](results/evaluation/20261225T154159-qwen3-sahara_dev-f6c8b257/cases.jsonl) |
| Qwen3 still needs work on policy and support | One return reply started with `Eligible` and then explained that the item was outside the 30-day window. Another assumed an order had yet to ship when the case gave no shipping status. Terra gave its policy explanations 3.08/5 for correctness and its support replies 3.58/5. [Retail support replies and reviews](results/evaluation/20261225T154159-qwen3-sahara_dev-f6c8b257/cases.jsonl) |
| Qwen2 found useful details but often missed the expected format | It went 5/5 on general reasoning. On the broken mixer case it found the order ID, product, and issue label, then wrapped the object in a Markdown code fence. All 13 extraction replies failed the raw JSON check. [Retail support replies](results/evaluation/20261225T153555-qwen2-sahara_dev-3dbda591/cases.jsonl) |
| The original four struggled on both format and substance | Each got 0/38 on retail support tasks with answer keys. Granite still produced valid JSON on 13/13 extraction cases and followed the schema on 7/13. Its mixer reply used the correct issue label plus extra description in the field. On a separate policy case, it incorrectly approved a return after 47 days. [Granite replies](results/evaluation/20261225T141558-granite-sahara_dev-3225d3b0/cases.jsonl) |
| Luna and DeepSeek each had strengths | Both averaged 4.75/5 for support correctness. Luna's support replies were more concise per Terra, 4.92 versus 4.33. DeepSeek scored slightly higher on policy correctness, 4.00 versus 3.92. In the judged run, DeepSeek wrapped 10 extraction replies in Markdown, and both models mistook a tracking number for an order ID on one case. [Luna replies](results/evaluation/20261224T172715-luna-sahara_dev-06627e76/cases.jsonl) · [DeepSeek replies](results/evaluation/20261224T172925-deepseek-sahara_dev-cb71e1e8/cases.jsonl) |

### Inference timing and memory

Median full-reply time comes from `inference.elapsed_seconds`. Local measurements include prompt preparation and decoding after warm-up and model loading. Hosted measurements include the API round trip. Terra review time is recorded independently. Peak memory is the maximum PyTorch allocated value observed on the retail support run.

| Model | Retail support median | General median | Retail support peak allocated VRAM |
| --- | ---: | ---: | ---: |
| Qwen3 4B | 2.26 s | 0.38 s | 2.61 GiB |
| Qwen2 1.5B | 1.76 s | 0.15 s | 1.13 GiB |
| Granite 350M | 1.89 s | 0.71 s | 0.35 GiB |
| Qwen 0.5B | 1.98 s | 0.73 s | 0.46 GiB |
| SmolLM2 360M | 4.06 s | 1.37 s | 0.28 GiB |
| Gemma 270M | 2.30 s | 0.96 s | 0.39 GiB |
| Luna | 1.02 s | 0.91 s | — |
| DeepSeek | 1.56 s | 1.24 s | — |

Qwen2 was the fastest local model by median on both sets. SmolLM2 had unusual slow requests on general questions, including a three-token reply that took about 45 seconds. The observed timings include different reply lengths and separate local and API runs. Stage 4 measured both hosted endpoints from the same client under a shared workload. [SmolLM2 general replies](results/evaluation/20261225T135255-smollm-general_dev-bc3455fb/cases.jsonl) · [Hosted speed and capacity](#stage-47--hosted-speed-and-capacity)

Across the selected 75 development replies per provider, Luna reported **10,909 input tokens and 1,399 output tokens**, with no cached input. At the rates used in Stage 4.8, that is **about $0.0018** for generation. DeepSeek reported **11,139 input tokens**, including **7,808 cache hits**, and **2,338 output tokens**. These totals cover the selected runs. Judge calls and earlier attempts have separate records. [Luna general](results/evaluation/20261224T171904-luna-general_dev-491e4340/cases.jsonl) · [Luna retail support](results/evaluation/20261224T172715-luna-sahara_dev-06627e76/cases.jsonl) · [DeepSeek general](results/evaluation/20261224T172233-deepseek-general_dev-b91f728a/cases.jsonl) · [DeepSeek retail support](results/evaluation/20261224T172925-deepseek-sahara_dev-cb71e1e8/cases.jsonl)

## Stage 2 training data and pilots

### Stage 2.1 — Adapter training pilot

| Setup | Updates | Time per update | Peak allocated VRAM | Peak reserved VRAM | Adapter reload |
| --- | ---: | ---: | ---: | ---: | --- |
| [4-bit QLoRA](results/training/20261225T215230-qwen3-4bit-d37482e9/summary.json) | 20 | 6.03 s median | 4.85 GiB | 5.17 GiB | Matched saved weights |
| [BF16 LoRA](results/training/20261225T215508-qwen3-16bit-c219c83e/summary.json) | 1 | 143.23 s | 8.23 GiB | 8.64 GiB | Matched saved weights |

The BF16 probe exceeded the computer's 7.96 GiB of dedicated VRAM. QLoRA fit with cases ranging from 158 to 313 tokens, so the training plan uses 4-bit QLoRA. [Pilot commands](commands.md#phase-21--laptop-adapter-training-pilot)

The first 4-bit attempt stopped before training because it could not resolve the Qwen3 revision required for adapter reload. The successful retry recorded the revision and verified the reload. [First attempt](results/training/20261225T215146-qwen3-4bit-b605a99c/summary.json) · [Successful retry](results/training/20261225T215230-qwen3-4bit-d37482e9/summary.json)

<a name="stage-22--sahara-training-data"></a>

### Stage 2.2 — Retail support training data

| DeepSeek draft review outcome | Answers |
| --- | ---: |
| Kept as written | 276 |
| Markdown fences removed | 8 |
| Edited | 15 |
| Replaced with a reference answer | 65 |
| **Total** | **364** |

| Dataset or usage measure | Result |
| --- | --- |
| Reviewed examples | 300 training and 64 validation |
| Preference pairs | 160 training and 40 validation |
| Longest training example | 346 Qwen3 tokens. All examples fit the 384-token limit. |
| Median training answer length | 26 tokens including the end marker |
| Estimated DeepSeek cost | About $0.13 at published peak rates, including the earlier four-case sample. One failed connection returned no usage. |

[Dataset manifest](data/training/stage2/manifest.json) · [Teacher manifest](data/training/stage2/teacher_manifest.json) · [Review decisions](data/training/stage2/teacher_reviews.jsonl)

<a name="stage-23--qlora-pilot-with-reviewed-sahara-cases"></a>

### Stage 2.3 — QLoRA pilot with reviewed retail support cases

| Measure | Recorded result |
| --- | --- |
| Training | 160 distinct examples, 20 updates |
| Time per update | 7.95 s median |
| Training time | 169 s (2 min 49 s) |
| Total runtime | 245 s (4 min 5 s) |
| Peak training VRAM | 4.92 GiB allocated, 5.18 GiB reserved |
| Answer loss on 64 validation cases | 2.88 before training, 0.83 after |
| Adapter reload | Matched saved weights |

[Pilot summary](results/training/20261226T193836-qwen3-4bit-sahara-pilot-6d8251e8/summary.json) · [Pilot commands](commands.md#phase-23--qlora-pilot-with-reviewed-sahara-cases)

### Stage 2.4 — Full E2 QLoRA run

E2 training completed and the saved adapter reloaded with matching weights.

| Measure | Recorded result |
| --- | --- |
| Training | 300 distinct examples, two passes, 600 examples processed |
| Adapter updates | 75, with eight examples per update |
| Training time | 449.4 s (7 min 29 s) |
| Total runtime | 506.1 s (8 min 26 s), including validation, saving, and reload |
| Time per update | 5.88 s median |
| Peak training VRAM | 4.92 GiB allocated, 5.18 GiB reserved |
| Mean training loss | 0.8778 over the first 10 updates, 0.2205 over the last 10 |
| Answer loss on the same 64 validation cases | 2.8799 before training, 0.7406 after |
| Saved adapter | 63.06 MiB, with identical weights verified on reload |

Lower validation loss means E2 predicted the reviewed answers more closely on cases held back from training. Individual training updates used different batches, so their losses varied. Stage 2.5 scored the replies E2 generated on the development benchmark. [E2 summary](results/training/20261227T173947-qwen3-4bit-e2-5987e03f/summary.json) · [Training command](commands.md#phase-24--full-e2-qlora-training)

### Qwen3 architecture + QLoRA

This shows the selected Qwen3-4B-Instruct-2507 model and the adapter layout
verified in the Stage 2.3 pilot. The standard E2 run uses the same layout.

```text
Customer prompt
  │
  ▼
Tokenizer → token IDs
  │
  ▼
Qwen3-4B-Instruct-2507
  │
  ├── Token embedding [Qwen3 · frozen]
  │   Turns token IDs into vectors the model can work with.
  │
  ├── Transformer blocks 0–35 [Qwen3 · 36 blocks]
  │   Each block contains:
  │
  │   ├── Input normalization [Qwen3 · frozen]
  │   │
  │   ├── Self-attention [Qwen3]
  │   │   Uses context from earlier tokens.
  │   │
  │   │   ├── q_proj — query   ★
  │   │   ├── k_proj — key     ★
  │   │   ├── v_proj — value   ★
  │   │   ├── o_proj — output  ★
  │   │   └── Query and key normalization [Qwen3 · frozen]
  │   │
  │   ├── Post-attention normalization [Qwen3 · frozen]
  │   │
  │   └── Feed-forward network [Qwen3]
  │       Transforms each token's representation.
  │
  │       ├── gate_proj — controls which features pass through  ★
  │       ├── up_proj   — expands the representation            ★
  │       └── down_proj — brings it back to the block's width   ★
  │
  ├── Final normalization [Qwen3 · frozen]
  │
  └── Language model head [Qwen3 · frozen]
      Produces a score for each possible next token.

★ In the standard QLoRA setup, each marked projection contains:
  • Its original Qwen3 weights, stored in 4-bit NF4 and frozen.
  • Two small adapter matrices, A and B, that training updates.
```

The pilot used BF16 for computation in the 4-bit layers. At rank 8, it trained
**16,515,072 parameters**, or about **0.41%** of the model's parameters.
The query/value-only variant attached adapters to `q_proj` and `v_proj` in each block. [Pilot summary](results/training/20261226T193836-qwen3-4bit-sahara-pilot-6d8251e8/summary.json) · [Variant results](#stage-33--queryvalue-adapter-and-dpo-beta-variants)

## Selected student and E2 comparison

Qwen3-4B-Instruct-2507 is the selected student. The full E2 run and its development comparison with E0 are complete. [E2 training results](#stage-24--full-e2-qlora-run)

### Stage 2 training run sizes

| | Stage 2.3 pilot | Stage 2.4 full run |
| --- | --- | --- |
| Different training questions | 160 (40 per task) | 300 (75 per task) |
| Passes through the questions | 1 | 2 |
| Total questions seen, counting repeats | 160 | 600 |
| Questions per adapter update | 8 | 8 |
| Adapter updates | 20 | 75 |

### Stage 2.5 — E0 versus E2 development comparison

Stage 2.5 ran the same 75 development questions for E0 and E2. Both used the same 4-bit Qwen3 revision, prompts, generation settings, and scoring rules. Both completed all 24 Terra reviews. Use the frozen final sets after locking the checkpoint and evaluation setup. [Saved comparison](results/evaluation/20261227T181115-e0-e2-f47e79c4/comparison.md) · [Comparison command](commands.md#phase-25--compare-e0-and-e2-on-development-questions)

### Stage 2.6 — What changed in the replies

| Questions with answer keys | Correct for both | Fixed by E2 | Newly missed by E2 | Missed by both |
| --- | ---: | ---: | ---: | ---: |
| General (25) | 14 | 3 | 1 | 7 |
| Ticket labels (13) | 13 | 0 | 0 | 0 |
| Detail extraction (13) | 9 | 4 | 0 | 0 |
| Policy decisions (12) | 4 | 7 | 1 | 0 |
| **Retail support tasks with answer keys (38)** | **26** | **11** | **1** | **0** |

| Finding | Example from the saved runs |
| --- | --- |
| **Extraction mistakes were in the fields.** | Both models produced valid JSON on all 13 extraction cases. E2 recovered four missing product names and stopped using the desk fan's tracking number as an order ID. |
| **E2 gave clearer policy decisions.** | For an unopened item delivered 47 days ago, E0 opened with `Eligible` before reversing itself. E2 answered `ineligible` and explained that the 30-day window had closed. |
| **E2 still sometimes asks for facts it already has.** | E2 asked when a power strip was delivered even though the case said 11 days ago. It also asked whether a charge had posted in a support case that already showed it as pending. |
| **Short replies can leave out the next step.** | E2 correctly said an unshipped order could be canceled, but left out the offer to submit a request and how to confirm cancellation from the order record. In a separate refund case, it correctly explained that approval had to wait for inspection. |
| **The general gain came from answer format.** | E2 gave the expected short answers `Oxygen`, `No`, and `electrician`. It lost a JSON point for using curly quotation marks. Both models reached the right numbers on all five arithmetic questions and scored 0/5 because the prompts asked for the number alone. |

For retail support, the median reply fell from **33 to 21 tokens**. Median time per
reply was **2.00 s for E0** and **2.09 s for E2** on this run. These are
development measurements from one E2 run. The frozen final sets will give
us a separate check on new cases after model selection. [E0 retail support replies](results/evaluation/20261227T181115-e0-e2-f47e79c4/20261227T181202-e0-sahara_dev-03dbba50/cases.jsonl) · [E2 retail support replies](results/evaluation/20261227T181115-e0-e2-f47e79c4/20261227T181526-e2-sahara_dev-1e62784d/cases.jsonl) · [E0 general replies](results/evaluation/20261227T181115-e0-e2-f47e79c4/20261227T181126-e0-general_dev-9fa15f5b/cases.jsonl) · [E2 general replies](results/evaluation/20261227T181115-e0-e2-f47e79c4/20261227T181438-e2-general_dev-7a607fe2/cases.jsonl)

#### Example prompts shared by E0 and E2

These are three saved retail support development prompts with Qwen3's chat markers shown. The `user` marker starts the request, and the `assistant` marker tells the model where to begin its reply. E0 and E2 receive the same input for each case. The possible replies below are examples for the reader. The evaluator keeps reference answers and scoring checklists separate from the model input. [Saved E0 case records](results/evaluation/20261225T154159-qwen3-sahara_dev-f6c8b257/cases.jsonl)

**Policy decision — Can I return this power strip? (`sahara-dev-policy-01`)**

```text
<|im_start|>user
You are helping with Sahara customer support.

Apply the supplied policy to the case. Start with eligible, ineligible, or need_info. Follow the decision with one sentence explaining it or asking for the missing fact.

Sahara policy:
RET-01: Unopened electronics can be returned through the end of the 30th calendar day after delivery. Count from the delivery date. If the delivery date or whether the item was opened is unknown, ask for that detail before deciding. Send damaged or incorrect items through `ITEM-01`.

Case facts:
{"days_since_delivery": 11}

Customer message:
Can I return this unopened power strip?<|im_end|>
<|im_start|>assistant
```

**Possible reply**

> eligible — The power strip is unopened and was delivered 11 days ago, within the 30-day return window.

**Information extraction — A damaged hand mixer (`sahara-dev-extract-01`)**

```text
<|im_start|>user
You are helping with Sahara customer support.

Return only a JSON object with order_id, product, and issue. Use strings or null for missing or ambiguous fields. Preserve the exact order ID as text including leading zeros, and use the product name as written. For an incorrect item, use the product ordered. Use the label for the primary issue and use null if no label fits. A tracking or other reference is an order ID only if identified as such.

Allowed labels:
missing_package: Tracking shows delivered and the customer cannot find the package.
late_delivery: The package has not arrived and is late or still in transit past the expected date.
damaged_item: The intended item arrived broken or damaged.
incorrect_item: The customer received a different item from the one they ordered.
duplicate_charge: The customer reports more than one charge for the same purchase.
return_request: The customer wants to start a return or request a new refund.
refund_status: The customer asks about the progress of an existing refund or refund request.
cancellation: The customer asks to cancel an order.
account_issue: The customer reports trouble signing in or managing their account.
product_inquiry: The customer asks about product features, compatibility, or availability.

Customer message:
My hand mixer from order 009178 arrived with a snapped handle.<|im_end|>
<|im_start|>assistant
```

**Possible reply**

```json
{"order_id":"009178","product":"hand mixer","issue":"damaged_item"}
```

**Customer support reply — Where is the present? (`sahara-dev-support-01`)**

```text
<|im_start|>user
You are helping with Sahara customer support.

Write a short, customer-facing reply in English. Acknowledge the issue, use the supplied facts, and offer a next step allowed by the policy. Ask for missing details when needed. Give estimates or commitments only if supported.

Sahara policy:
DEL-01: When tracking shows a late package is still in transit, acknowledge the delay, explain the available tracking status, and offer to check for an update. Give a delivery estimate only if the supplied tracking information includes one, and describe it as an estimate.

Case facts:
{"tracking_status": "in transit", "estimated_delivery": null}

Customer message:
The party came and went without the present. Where is it?<|im_end|>
<|im_start|>assistant
```

**Possible reply**

> I’m sorry the present missed the party. Tracking still shows it in transit, and I can check for an update.

## Run files

| Model | Retail support summary | General summary |
| --- | --- | --- |
| Qwen3 4B | [Retail support](results/evaluation/20261225T154159-qwen3-sahara_dev-f6c8b257/summary.json) | [General](results/evaluation/20261225T154108-qwen3-general_dev-1b934b42/summary.json) |
| Qwen2 1.5B | [Retail support](results/evaluation/20261225T153555-qwen2-sahara_dev-3dbda591/summary.json) | [General](results/evaluation/20261225T153520-qwen2-general_dev-8715c21b/summary.json) |
| Granite 350M | [Retail support](results/evaluation/20261225T141558-granite-sahara_dev-3225d3b0/summary.json) | [General](results/evaluation/20261225T140017-granite-general_dev-d2c051ef/summary.json) |
| Qwen 0.5B | [Retail support](results/evaluation/20261225T140111-qwen-sahara_dev-5234d685/summary.json) | [General](results/evaluation/20261225T135010-qwen-general_dev-39b22b03/summary.json) |
| SmolLM2 360M | [Retail support](results/evaluation/20261225T140605-smollm-sahara_dev-857f2129/summary.json) | [General](results/evaluation/20261225T135255-smollm-general_dev-bc3455fb/summary.json) |
| Gemma 270M | [Retail support](results/evaluation/20261225T141139-gemma-sahara_dev-36f81da8/summary.json) | [General](results/evaluation/20261225T135827-gemma-general_dev-723facc2/summary.json) |
| Luna | [Retail support](results/evaluation/20261224T172715-luna-sahara_dev-06627e76/summary.json) | [General](results/evaluation/20261224T171904-luna-general_dev-491e4340/summary.json) |
| DeepSeek | [Retail support](results/evaluation/20261224T172925-deepseek-sahara_dev-cb71e1e8/summary.json) | [General](results/evaluation/20261224T172233-deepseek-general_dev-b91f728a/summary.json) |

## Stage 3 — Preference optimization and model selection

The five trained checkpoints answered the same 75 development questions using
the same prompts and scoring rules. E4 at beta `0.1` was selected for the
frozen final evaluation. [Experiment plan](roadmap.md#9-controlled-experiments-and-ablations) · [Selection and locked settings](#stage-36--selected-checkpoint-and-final-evaluation-settings)

### Stage 3.1 — DPO pilot with the frozen E2 reference

The pilot completed four updates at beta `0.1` using 16 pairs, four per retail support
task. All 200 available pairs passed the data checks. The longest sequence
was 343 tokens, within the 384-token limit. The pilot cached the original
E2 scores for its 16 training pairs and all 40 validation pairs. The original
E2 files matched their recorded checksums, and the updated adapter reloaded
with matching weights. [Pilot summary](results/training/20261227T221116-qwen3-dpo-pilot-30077354/summary.json) · [Frozen E2 scores](results/training/20261227T221116-qwen3-dpo-pilot-30077354/reference_scores.json) · [Pilot command](commands.md#phase-31--check-the-preference-pairs-and-pilot-dpo)

| Measure | Result |
| --- | ---: |
| Training loss, first to fourth update | 0.693 → 0.409 |
| DPO loss on the same 40 validation pairs | 0.693 → 0.437 |
| Validation pairs where the preferred reply scored higher | 35/40 → 37/40 |
| Mean score gap between preferred and rejected validation replies | 20.18 → 26.79 |
| Time spent on four updates | 23.3 s |
| Time to score the frozen E2 reference | 24.1 s |
| Total time, including setup, validation, saving, and reload | 1 min 48 sec |
| Peak training GPU memory | 5.24 GiB allocated, 5.76 GiB reserved |

The starting DPO loss was about 0.693 because both sides began with the same
E2 weights. E2 already scored the preferred reply higher on 35 of 40
validation pairs. After the pilot, that count rose to 37 and the average gap
widened. The four training updates used different pairs, so the before-and-after
comparison on the same 40 validation pairs is easier to interpret. These
measurements use two supplied replies per prompt. Stage 3.4 evaluated the
replies the trained checkpoints generated on their own.

### Stage 3.2 — Full E4 training

E4 completed one pass through all 160 training pairs in 40 updates at beta
`0.1`. The run cached E2's scores for all 200 training and validation pairs.
The 56 scores shared with the pilot matched exactly. The original E2 adapter
files matched their recorded checksums, and the new E4 adapter reloaded with
matching weights. [E4 summary](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/summary.json) · [Frozen E2 scores](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/reference_scores.json) · [Training command](commands.md#phase-32--train-e4-with-dpo)

| Measure | Result |
| --- | ---: |
| Training loss, first to last update | 0.6931 → 0.0054 |
| DPO loss on the same 40 validation pairs | 0.6931 → 0.0376 |
| Validation pairs where the preferred reply scored higher | 35/40 → 40/40 |
| Mean score gap between preferred and rejected validation replies | 20.18 → 62.06 |
| Time spent on training updates | 3 min 39 sec |
| Time to score the frozen E2 reference | 1 min 26 sec |
| Total time, including setup, validation, saving, and reload | 6 min 4 sec |
| Peak training GPU memory | 5.24 GiB allocated, 5.77 GiB reserved |

The starting loss of 0.6931 matched the expected value for identical
starting and reference adapters. E4 ranked the preferred reply higher on
all 40 validation pairs, up from 35 for E2 and 37 after the pilot. The
training updates used different pairs, so the before-and-after scores on
the same validation set are the clearer comparison. These scores measure
how E4 ranks two supplied replies. The shared development benchmark in
Stage 3.4 measures what E4 generates on its own.

### Stage 3.3 — Query/value adapter and DPO beta variants

All three variants completed training and reloaded with matching weights.
E2-QV used the same base revision, data, training order, and settings as
E2, with adapters on `q_proj` and `v_proj` only. Both runs completed 75
updates and started at a validation loss of 2.880 on the same 64 held-back
examples. [Run commands](commands.md#phase-33--train-the-queryvalue-adapter-and-dpo-beta-variants)

| SFT checkpoint | Trainable weights | Adapter weights file | Final validation loss | Training time | Peak allocated VRAM |
| --- | ---: | ---: | ---: | ---: | ---: |
| [E2, all linear layers](results/training/20261227T173947-qwen3-4bit-e2-5987e03f/summary.json) | 16.52M | 66.13 MB | 0.741 | 7 min 29 sec | 4.92 GiB |
| [E2-QV, query and value only](results/training/20261228T133128-qwen3-4bit-e2-qv-23a225aa/summary.json) | 2.95M | 11.82 MB | 0.790 | 6 min 1 sec | 4.72 GiB |

E2-QV used 82% fewer trainable weights and took about 20% less training
time. Its validation loss was slightly higher, meaning it predicted the
held-back reference answers a little less closely on average.

The three DPO runs each trained for 40 updates on the same 160 pairs in the
same order. Their saved scores for the frozen E2 reference were identical,
and the original E2 adapter checksum still matched. E2 favored the preferred
reply on 35 of 40 validation pairs with a mean score gap of 20.18.

| DPO beta | Preferred reply scored higher | Mean preferred–rejected score gap | Validation DPO loss | Training time | Total time |
| --- | ---: | ---: | ---: | ---: | ---: |
| [0.05](results/training/20261228T134017-qwen3-dpo-e4-beta-0.05-7ca44201/summary.json) | 40/40 | 96.42 | 0.0553 | 3 min 40 sec | 6 min 5 sec |
| [0.1](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/summary.json) | 40/40 | 62.06 | 0.0376 | 3 min 39 sec | 6 min 4 sec |
| [0.5](results/training/20261228T134700-qwen3-dpo-e4-beta-0.5-42aa6726/summary.json) | 38/40 | 37.09 | 0.0082 | 3 min 44 sec | 6 min 10 sec |

All three peaked at 5.24 GiB allocated during training. Beta 0.05 tied
0.1 on the preference count and separated the supplied replies by a wider
average score gap. Beta 0.5 ranked 38 of 40 pairs correctly despite having
the lowest DPO loss. Each beta scales that loss differently. Stage 3.4
compared the answers all four new checkpoints generated on the same 75
development questions.

### Stage 3.4 — Shared development benchmark

All four checkpoints completed the same 25 general and 50 retail support cases
as E2. The saved runs match the case IDs, prompts, answer keys, and scoring
settings. The four runs produced 300 answers and completed all 96 Terra
reviews, including 21 reused from the cache. [Saved scorecard](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.md) · [Run records](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json) · [Evaluation command](commands.md#phase-34--compare-the-four-new-checkpoints)

- **E2-QV** matched E2 on ticket labels and policy decisions. It missed one
  more general question and one more extraction case, and support
  correctness fell from 4.50 to 3.92.
- **E4, beta 0.1** fixed one general question and E2's only policy decision
  miss while retaining perfect ticket labels and extraction. Terra's policy
  correctness rose from 4.75 to 4.92, and support fell from 4.50 to 4.42.
- **E4, beta 0.05** fixed the same general question as standard E4 but
  newly missed one ticket label and one policy decision. It retained 13/13
  extraction, and both Terra correctness averages fell.
- **E4, beta 0.5** fixed E2's only policy decision miss and matched E2 on
  general questions, ticket labels, and extraction. It matched standard E4
  on every retail support score.

Standard E2 retained the highest support correctness among the Qwen3
checkpoints. Standard E4 tied beta 0.5 on retail support tasks with answer keys
(38/38) and beta 0.05 on general (18/25).

### Stage 3.5 — What changed in the replies

We compared every saved reply against E2 on the same question. The examples
below use the supplied facts, the actual replies, and Terra's comments.
[Saved replies and scores](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json)

| Checkpoint | What got better than E2 | What got worse than E2 |
| --- | --- | --- |
| **E2-QV** | Explicitly offered to open a review for the broken item. | Left the product name out of the foam pillow extraction. Gave a full sentence when the general question asked for just the job title. Declared a sealed radio eligible for return before it knew the delivery date. |
| **E4, beta 0.1** | Used the supplied delivery date to correctly say the power strip was eligible for return. Returned valid JSON for Lima and Quito, where E2 used curly quotes. Offered to open a review for a broken item, request cancellation, and check for a delivery update. | Said a refund had been issued and then said it could not confirm issuance. On a separate support case, it was less clear than E2 about which charge had posted and which was pending. |
| **E4, beta 0.05** | Fixed the same JSON question and added the same support offers as beta 0.1. | Returned an unlisted label for an expired password-reset link. Asked whether both charges had posted in the policy case that already said one was pending. It also wrongly said the issued refund was more than 10 business days old. |
| **E4, beta 0.5** | Fixed the power-strip decision and offered to request cancellation and check for a delivery update. | Repeated the issued-refund contradiction. It kept E2's support score on the broken-item case because it asked for details without explicitly offering to open a review. It left the Lima and Quito JSON question incorrect. |

**Why E4's support average dipped.** Beta 0.1 improved three support
replies and dipped on two. The issued-refund reply dropped from **5/5 to
2/5**, which wiped out the three one-point gains. The pending-charge reply
then dropped from **4/5 to 3/5**. All three DPO variants offered to request
cancellation, but each still omitted how the customer would know it was
confirmed.

**What the judge missed.** Terra gave E2-QV **5/5** on the delivery-estimate
reply even though its own comment noted that the reply omitted the required
offer to check for an update. The scorecard keeps the recorded grade.

Beta 0.1 remains the strongest overall candidate on the development set.
E2 scored higher on support, and its reply about the already-issued refund
was clearer. Several differences came down to a single question on this
development set.

### Before-and-after development comparison

Both QLoRA fine-tuning runs start from the original 4-bit Qwen3. All three
DPO runs start from the standard E2 adapter.

| Model | General /25 | Ticket labels /13 | Detail extraction /13 | Policy decisions /12 | Terra policy correctness /5 | Terra support correctness /5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B + prompt context (E0, 4-bit, before domain fine-tuning) | 15 | 13 | 9 | 5 | 3.08 | 3.58 |
| GPT-6 Luna | 23 | 13 | 12 | 8 | 3.92 | 4.75 |
| [E2 — QLoRA fine-tuning, all linear layers](#stage-24--full-e2-qlora-run) | 17 | 13 | 13 | 11 | 4.75 | 4.50 |
| E2 variant — QLoRA fine-tuning, query and value layers only | 16 | 13 | 12 | 11 | 4.58 | 3.92 |
| [E4 — E2 followed by DPO, beta 0.1](#stage-32--full-e4-training) | 18 | 13 | 13 | 12 | 4.92 | 4.42 |
| E4 variant — E2 followed by DPO, beta 0.05 | 18 | 12 | 13 | 10 | 4.42 | 4.33 |
| E4 variant — E2 followed by DPO, beta 0.5 | 17 | 13 | 13 | 12 | 4.92 | 4.42 |

On the same development sets, DeepSeek scored **23/38** on retail support tasks with answer keys, **20/25** on general questions, and **4.75/5** on Terra support correctness. E4 scored **38/38**, **18/25**, and **4.42/5**, respectively. The retail support score includes strict output formatting. Ten DeepSeek extraction replies used Markdown fences, which the raw JSON rule rejects. These were development cases used to select E4. [DeepSeek baseline](#scores) · [E4 development run records](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json)

### Stage 3.6 — Selected checkpoint and final evaluation settings

**Selected checkpoint: E4 at beta `0.1`.** It starts from 4-bit
Qwen3-4B-Instruct-2507, uses all-linear QLoRA SFT (E2), then continues that
adapter with DPO. E4 got **38/38** on retail support tasks with answer keys and
**18/25** on general questions, up from **37/38** and **17/25** for E2. It
tied beta `0.5` on every retail support score and gained one general point.
E2 scored slightly higher on support (**4.50 vs. 4.42**). In the final
case review, check whether E4 reports refund and charge status accurately
and tells the customer what to do next. [E4 training run](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/summary.json) · [Development scorecard](#before-and-after-development-comparison)

| Setting | Locked for the pre-deployment final evaluation |
| --- | --- |
| Qwen3 base | `Qwen/Qwen3-4B-Instruct-2507` at revision `cdbee75f17c01a7cc42f958dc650907174af0554` |
| E4 adapter | [Saved E4 adapter](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/adapter). Weights SHA-256 `10fb9f75361d904c995171a8dd133cf4f1660a6b3d4986ef8cc2b8924449b6fc`. Config SHA-256 `c51e8608076000c8ca970ce59d808b377d8957761dc4ee93706fc8b9f8c8547c`. |
| Local inference | 4-bit NF4 with double quantization and BF16 compute, `use_kernels=False`, greedy decoding, and a cap of 128 new tokens. |
| API reference | GPT-6 Luna (`gpt-6-luna`), with a cap of 128 completion tokens and `reasoning_effort=none`. Record the model ID returned by the API. |
| Prompts | Use the shared version 1.0 templates. Supply the same task instructions, output requirements, case facts, and applicable policies to both models. Apply any policy override supplied by a case. |
| Scoring | Compare responses with answer keys for general questions, ticket labels, detail extraction, and policy decisions. Use GPT-6.1 Terra (`gpt-6.1-terra`), rubric 1.0, for policy explanations and support replies. Keep the checkpoint name out of the judge prompt and record the returned judge model ID. |
| Held-out questions | All 50 general and 100 retail support final cases, including 25 per task. Use the dataset and retailer-file fingerprints in the [frozen evaluation manifest](data/evaluation/manifest.json). |

The evaluator, prompts, scoring rules, and model-loading code are pinned at
repository revision `caf44d130ae19ca3ffd83465e8796e71569dc421`. The evaluation
manifest itself is pinned at normalized-text SHA-256
`c750bcd9d6224aecbf598310d2f77270326d44b16da6f5a418bd046162285044`.

### E4 release status

| Item | Record |
| --- | --- |
| Selected artifact | [E4 training run](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/summary.json) · [Local adapter directory](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/adapter) |
| Release contents | `adapter_model.safetensors` (66,126,768 bytes), `adapter_config.json`, and the [E4 model card](deployment/huggingface/e4/README.md). The adapter config pins the upstream Qwen3 revision listed above. |
| Local release check | Both adapter file hashes matched the selected checkpoint record. The model card example ran on the RTX 5050 with the cached base and local E4 files. It correctly told the customer that the unopened laptop delivered 12 days ago was within the 30-day return window. |
| Hugging Face | [Public E4 model repo](https://huggingface.co/rogerqiu77/modellab-qwen3-4b-e4-sft-dpo) · [Release commit `ddb2dca041f7badbdb3ae8eecab9ca6d194b569b`](https://huggingface.co/rogerqiu77/modellab-qwen3-4b-e4-sft-dpo/commit/ddb2dca041f7badbdb3ae8eecab9ca6d194b569b) |
| Public release check | The repo was public and ungated. Both adapter files downloaded without credentials, matched the SHA-256 hashes above, and loaded on the RTX 5050 with the cached base. The model generated the expected reply on the model card's return-policy example. |
| License | The published card declares `apache-2.0`. The release commit does not include a standalone copy of the license text. |

### Sahara dataset release

Published the companion [ModelLab Sahara dataset](https://huggingface.co/datasets/rogerqiu77/modellab-sahara). The [verified release commit `30e54d06d8a83cc66bbd10e8cea125b17ca145a2`](https://huggingface.co/datasets/rogerqiu77/modellab-sahara/commit/30e54d06d8a83cc66bbd10e8cea125b17ca145a2) follows the initial upload and aligns the two evaluation viewer schemas. The underlying experiment files remain byte-for-byte copies. [Dataset card](deployment/huggingface/sahara/README.md) · [Publishing and verification commands](commands.md#publish-the-sahara-dataset-on-hugging-face)

| Configuration | Published splits | Source |
| --- | --- | --- |
| SFT | 300 train, 64 validation | [Reviewed DeepSeek-drafted examples](data/training/stage2/teacher_manifest.json) |
| DPO | 160 train, 40 validation | [Project-authored preference pairs](data/training/stage2/manifest.json) |
| Evaluation | 50 dev, 100 test | [Project-authored retail-support benchmark](data/evaluation/manifest.json) |

Verified anonymous access to the corrected commit. All 18 staged files matched by SHA-256, and both evaluation splits loaded in the Hub viewer with 50 development and 100 test rows.

The [license update commit `a8d10e638284ccfb13bb62629089550abf40cf22`](https://huggingface.co/datasets/rogerqiu77/modellab-sahara/commit/a8d10e638284ccfb13bb62629089550abf40cf22) updates only the dataset card. Verified without signing in that the Hub metadata declares CC BY 4.0 and the published card matches the local copy. The dataset files, model license, and code license are unchanged.

### Stage 3.7 — Frozen final evaluation

E4 and GPT-6 Luna completed the same 50 general questions and 100 retail support
cases using the locked Stage 3.6 settings. Both runs had zero request errors
and all 100 Terra reviews completed. This is the quality baseline for the
Stage 4 deployment comparison. [Saved scorecard](results/evaluation/20261228T145738-stage3-final-4efd9a02/comparison.md) · [Run records](results/evaluation/20261228T145738-stage3-final-4efd9a02/comparison.json) · [Final evaluation command](commands.md#phase-37--compare-e4-and-luna-on-the-frozen-final-questions)

- **Scores on retail support tasks with answer keys were close.** E4 got 63 of 75 right and Luna got 64. E4 extracted one more case correctly. It
  recognized an empty bike-light delivery locker as a missing package,
  while Luna left the issue blank. Luna got one more ticket label and one
  more policy decision right. E4 correctly applied a supplied 45-day return
  rule to an item delivered 36 days earlier, but missed a different return
  that was still within the standard window.
- **Luna gave more reliable support replies.** For a cancellation request,
  Luna used the fact that the order had shipped and offered to check return
  options. E4 asked for the shipping status again. On a refund case, E4
  also asked for new card details the policy did not require.
- **Luna led on general questions.** E4 gave the correct numerical value
  in all ten arithmetic replies, but every reply included extra text when
  the instructions asked for a number alone. It also made reasoning errors,
  including answering “No” to a question whose correct answer was “Yes.”

| Model | General /50 | Ticket labels /25 | Detail extraction /25 | Policy decisions /25 | Terra policy correctness /5 | Terra support correctness /5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Original Qwen3 (E0), evaluated later | 24 | 24 | 16 | 14 | 3.28 | 3.40 |
| E4, beta 0.1 | 26 | 24 | 22 | 17 | 3.80 | 4.04 |
| GPT-6 Luna | 49 | 25 | 21 | 18 | 4.08 | 4.68 |

The E0 follow-up used the same 4-bit Qwen3 revision, prompts, answer keys, and 128-token cap as local E4. All 150 cases completed on the laptop with zero request errors. GPT-6.1 Terra scored all 50 policy explanations and written replies with the same rubric. All 50 reviews were new API calls. [E0 scorecard](results/evaluation/20261231T134134-e0-frozen-comparison-2d4d4480/comparison.json) · [Reviewed replies](results/evaluation/20261231T134134-e0-frozen-comparison-2d4d4480/retail_reviewed_cases.jsonl)

## Stage 4 — Cloud inference and economic evaluation

### Stage 4.1 — AWS preflight

The single-GPU EC2 deployment moved from `us-east-1` to `us-west-2` after EC2
capacity errors.

| Check | Observed result |
| --- | --- |
| Operator | The laptop's `modellab` CLI profile authenticated as `ModelLabEC2Operator`. |
| Placement | `g6.xlarge` offered in `us-west-2a`, `us-west-2b`, `us-west-2c`, and `us-west-2d`. Default VPC `vpc-043de650f45030017` had an available subnet in each zone. |
| Regional quota | The applied On-Demand G/VT quota increased from 0 to 4 vCPUs, enough for one `g6.xlarge`. |

[Preflight commands](commands.md#phase-41--verify-aws-access)

### Stage 4.2 — E4 deployment preparation

| Check | Result |
| --- | --- |
| Stage 3.7 lock | Passed on the laptop. The verifier matched the locked files, E4 weights and configuration, and Qwen3 revision `cdbee75f17c01a7cc42f958dc650907174af0554`. |
| Startup script | Bash syntax and `--check` passed with the saved adapter. The check exited with an error when the adapter files were missing. [Startup script](deployment/serve_e4.sh) |
| vLLM candidate | `docker.io/vllm/vllm-openai:v0.24.0`. The release source shows that its in-flight 4-bit loader uses NF4 and compresses quantization statistics (double quantization). The 4-bit linear path uses BF16. Qwen3 supports LoRA, and the LoRA linear wrapper applies the base layer's quantization method before adding the adapter output. [NF4 loader](https://docs.vllm.ai/en/v0.24.0/api/vllm/model_executor/model_loader/bitsandbytes_loader/) · [BF16 linear path](https://raw.githubusercontent.com/vllm-project/vllm/v0.24.0/vllm/model_executor/layers/quantization/bitsandbytes.py) · [Qwen3 model](https://raw.githubusercontent.com/vllm-project/vllm/v0.24.0/vllm/model_executor/models/qwen3.py) · [LoRA wrapper](https://raw.githubusercontent.com/vllm-project/vllm/v0.24.0/vllm/lora/layers/base_linear.py) |
| Serving context | The recorded E4 inputs reached 283 tokens on the retail support development set and 285 on the final set. The 4,096-token context budget fits those inputs plus the 128-token reply cap. [Development runs](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json) · [Frozen runs](results/evaluation/20261228T145738-stage3-final-4efd9a02/comparison.json) |
| Runtime verification | Stage 4.4 verified the image digest, GPU visibility in Docker, and serving through Session Manager. See the startup and streaming results below. |

[Preparation and startup commands](commands.md#phase-42--prepare-the-e4-deployment)

### Stage 4.3 — EC2 launch and smoke test

| Check | Observed result |
| --- | --- |
| Firewall | `modellab-ec2` (`sg-0639022424962838a`) had no inbound rules, default IPv4 outbound access, and the `Project=ModelLab` tag. |
| Launch settings | `g6.xlarge`, AWS Deep Learning Base OSS NVIDIA Driver GPU AMI (Ubuntu 24.04, release `20261225`, `ami-02840b44c5fe7bfae`), encrypted 75 GiB gp3 boot volume, and `ModelLabEC2SessionRole` instance profile. The launch dry run returned `DryRunOperation`. |
| Launch | EC2 selected `us-west-2c` and returned `i-0bca969f612aea13e` for `modellab-e4-oregon`. |
| EC2 and Session Manager | The instance reached `running`. System, instance, and EBS checks reported `ok`. Systems Manager reported `Online` on Ubuntu, and the browser session opened as `ssm-user`. |
| GPU | `nvidia-smi` reported one NVIDIA L4 with 23,034 MiB visible, driver `620.70.10`, CUDA UMD `13.5`, and 0 MiB in use. |
| Python smoke test | `/home/ssm-user/modellab/hello_world.py` ran and printed `Hello from ModelLab on EC2!`. |

[Launch commands for `us-west-2`](commands.md#phase-43--prepare-and-launch-the-ec2-deployment) · [vLLM smoke test](commands.md#phase-44--start-vllm-and-smoke-test-the-endpoint)

### Stage 4.4 — vLLM deployment smoke test

| Check | Observed result |
| --- | --- |
| Docker Engine | The server in `us-west-2` reported `29.10.2`. |
| Initial image pulls | Both attempts to unpack `vllm/vllm-openai:v0.24.0` failed with `no space left on device` under `/var/lib/containerd`. |
| Disk recovery | The user expanded the EC2 boot disk in `us-west-2` to 150 GiB and grew its ext4 root partition and filesystem online. Before retrying the pull, `df` reported 145 GiB total, 51 GiB used, and 94 GiB available on the filesystem containing `/var/lib/containerd`, up from 22 GiB available before the resize. |
| Image digest | The retry succeeded. Docker reported `vllm/vllm-openai@sha256:251eba5cc7c12fed0b75da22a9240e582b1c9e39f6fbc064f86781b963bd814f`. |
| GPU inside Docker | At 12:30 UTC on December 30, 2026, `nvidia-smi` inside the vLLM image detected the NVIDIA L4 with 23,034 MiB visible, driver `620.70.10`, and CUDA UMD `13.5`. |
| First vLLM startup | Both copied adapter files passed their hash checks. The pinned base loaded with bitsandbytes and BF16, and vLLM reported 2.75 GiB for model loading and 16.72 GiB available for the KV cache. CUDA graph capture then hit a GPU out-of-memory error during a bitsandbytes operation. The server did not finish starting. |
| Startup retry | The server came up with `--gpu-memory-utilization 0.75`, leaving more room for graph capture and temporary buffers. |
| Endpoint smoke test | From the laptop through the Session Manager tunnel to `us-west-2`, `python -m checks.check_ec2_endpoint` found `e4`, received `ModelLab OK` from one request, and observed **6.688 s** of overlap between text chunks from two concurrent streams. Both streams ended with `length` at the 128-token cap. This was a functional check. |

### Stage 4.5 — Hosted development comparison

The four-case check completed one case per retail support task with zero errors.
All four hosted replies matched the saved laptop replies exactly. Both runs
got all three cases with answer keys right and reused the two cached Terra
reviews. Laptop-observed request time was
0.581 s at the median and 0.744 s at the slowest of the four.
[Saved comparison](results/evaluation/20261230T132947-ec2-e4-sahara_dev-a3cde5db/comparison.md) · [Run summary](results/evaluation/20261230T132947-ec2-e4-sahara_dev-a3cde5db/summary.json)

The full run in `us-west-2` completed 50 of 50 cases with zero request errors and
24 completed Terra reviews, including 18 cache hits. The case IDs, prompts,
and answer keys matched the saved laptop run. Both systems answered all 38
cases with answer keys correctly. The replies matched exactly on 44 cases,
including all ticket labels and extractions. The other six were three policy and
three support replies. One damaged-item policy explanation rose from 4/5
to 5/5 for Terra correctness. Both versions reached the same decision and
offered a review. The comments show a grading difference on similar wording.
Support correctness stayed at 4.42/5. Median request time was 0.460 s from
the laptop through the tunnel, versus 2.333 s in the saved local run.
[Saved comparison](results/evaluation/20261230T133317-ec2-e4-sahara_dev-1a709658/comparison.md) · [Run summary](results/evaluation/20261230T133317-ec2-e4-sahara_dev-1a709658/summary.json)

Carry the development-tested configuration into Stage 4.6: vLLM `v0.24.0`
at the image digest above, the pinned Qwen3 base and E4 adapter, bitsandbytes
with BF16, a 4,096-token context, a 75% GPU memory budget, temperature 0,
and a 128-token reply cap. Use the held-out retail support cases and the same
scoring protocol for the final quality comparison.

[Disk recovery commands](commands.md#recover-from-a-full-docker-disk)

<a name="stage-46--hosted-held-out-sahara-evaluation"></a>

### Stage 4.6 — Hosted held-out retail support evaluation

EC2 E4 completed all 100 frozen retail support cases with zero request errors and
50 completed Terra reviews, including 38 cache hits. The case IDs, prompts,
and answer keys matched both saved Stage 3.7 runs. All 100 hosted replies
ended normally. Median laptop-observed request time through the tunnel was
0.479 s and the slowest was 1.751 s in this sequential quality run.
[Saved comparison](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/comparison.md) · [Run summary](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/summary.json) · [Case records](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/cases.jsonl)

| Measure | Laptop E4 | EC2 E4 | GPT-6 Luna |
| --- | ---: | ---: | ---: |
| Ticket labels | 24/25 | 25/25 | 25/25 |
| Information extraction | 22/25 | 22/25 | 21/25 |
| **Ticket labels and extraction combined** | **46/50** | **47/50** | **46/50** |
| Policy decisions | 17/25 | 17/25 | 18/25 |
| Terra policy correctness | 3.80/5 | 3.76/5 | 4.08/5 |
| Terra support correctness | 4.04/5 | 4.08/5 | 4.68/5 |

EC2 E4 matched 87 laptop replies exactly. It fixed one ticket label, routing
a product question to `product_inquiry` instead of `needs_review`. Five
Terra correctness grades changed. The largest improvement was a refund
reply that stopped asking for new card details, rising from 2/5 to 4/5.
Another refund reply fell from 4/5 to 3/5 after it suggested that inspection
might still be pending after issuance. EC2 E4 and Luna both scored 64/75 across ticket labeling, detail extraction, and policy decisions. Luna led on policy explanations and
customer-facing support replies.

Five policy-decision cases supplied a replacement return policy. Laptop and EC2 E4 each got **4/5** correct, and Luna got **1/5**. This subset covers one rule change. The overall policy decision scores above cover all 25 cases. [Frozen cases](data/evaluation/sahara_final.jsonl) · [EC2 replies and scores](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/cases.jsonl) · [Luna replies and scores](results/evaluation/20261228T145738-stage3-final-4efd9a02/20261228T150659-luna-sahara_final-2c9b9de1/cases.jsonl)

Use ticket labeling and extraction for the primary cost-per-correct-answer
comparison. The one-case edge for EC2 E4 on these 50 cases supports
testing comparable workloads in Stage 4.7. Measure latency, throughput,
and failures under load before calculating break-even in Stage 4.8.
[Held-out evaluation command](commands.md#phase-46--compare-hosted-e4-on-the-frozen-sahara-set)

#### Final evaluation of general and domain-specific tasks

The final evaluation used the same 50 general questions and 100 retail support cases for all three models. Base Qwen3 ran on the laptop. Qwen3 + SFT + DPO ran on the laptop for general questions and on EC2 for domain-specific tasks.

| Measure | Qwen3 base (E0) | Qwen3 + SFT + DPO | GPT-6 Luna API |
| --- | ---: | ---: | ---: |
| General questions | 24/50 | 26/50 | 49/50 |
| Ticket labels | 24/25 | 25/25 | 25/25 |
| Detail extraction | 16/25 | 22/25 | 21/25 |
| Policy decisions | 14/25 | 17/25 | 18/25 |
| Policy explanations (Terra correctness) | 3.28/5 | 3.76/5 | 4.08/5 |
| Written support replies (Terra correctness) | 3.40/5 | 4.08/5 | 4.68/5 |
| **Ticket labeling and detail extraction combined** | **40/50** | **47/50** | **46/50** |

[Figure 4.6](visuals/svg/4.6-final-evaluation-comparison.svg) · [Base Qwen3 scorecard](results/evaluation/20261231T134134-e0-frozen-comparison-2d4d4480/comparison.json) · [Final general scores](results/evaluation/20261228T145738-stage3-final-4efd9a02/comparison.json) · [Hosted retail support scorecard](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/summary.json)

### Stage 4.7 — Hosted speed and capacity

The laptop sent the same 50 ticket-labeling and extraction prompts
to EC2 through Session Manager and to Luna through its API. The table
shows selected short runs. Luna was untested above concurrency 175.

| Concurrent requests | EC2 first / last text p95 (s) | Luna first / last text p95 (s) | EC2 replies/s | Luna replies/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.220 / 0.587 | 1.288 / 1.400 | 2.67 | 1.25 |
| 50 | 0.800 / 1.976 | 1.234 / 1.292 | 39.55 | 19.54 |
| 75 | 0.489 / 2.213 | 0.967 / 1.030 | 52.42 | 90.69 |
| 100 | 0.529 / 2.493 | 0.863 / 0.978 | 62.24 | 103.28 |
| 125 | 0.462 / 2.802 | 1.070 / 1.135 | 75.31 | 116.86 |
| 150 | 0.508 / 3.166 | 1.754 / 1.907 | 80.76 | 79.31 |
| 175 | 0.570 / 3.496 | 1.050 / 1.112 | 85.71 | 164.22 |
| 200 | 0.716 / 3.870 | — | 87.91 | — |
| 300 | 1.100 / 4.970 | — | 98.94 | — |
| 500 | 3.402 / 7.109 | — | 98.17 | — |

A **service-level objective (SLO)** is a target for what users experience.
We chose an evaluation target of finishing **95% of completed replies within
3 seconds**. The table gives that slow-end timing as **p95**. We also set
a 1-second p95 target for first text and a failure limit of 1%.

**Plan for 125 requests in progress per EC2 server.** At 125, EC2
completed all 2,387 requests at **75.31 replies/sec** with a p95 full
reply of **2.802 seconds**, within the 3-second target. At 150, EC2
exceeded that target. Use 75.31 replies/sec as the short-run planning
estimate for Stage 4.8. The longer test at 100 sustained **67.59
replies/sec** for 111 seconds with zero failures. That gives us a
conservative comparison point until we confirm the rate at 125 over a
longer run. EC2 also completed every request at 300 and 500, with throughput near 98–99 replies/sec and p95 completion well over the target. That shows how throughput can rise while individual responses slow down. [EC2 high-load runs](results/benchmarks/20261230T142303-hosted-serving-3d6ac801/summary.json)

At 125, 150, and 175 concurrent requests, Luna recorded **19/5,213**, **38/4,619**, and **19/6,838** failures, respectively, all logged as `APIConnectionError`. Each level stayed below the 1% failure limit and missed the 1-second first-text target. EC2 had zero request failures at all three levels. The 125-request comparison ran for about 32 seconds on EC2 and 44 seconds on Luna, including completion of requests already in progress at the end of the timed window. These runs characterize the tested client-to-endpoint path. [Matched 125–175 run](results/benchmarks/20261230T143700-hosted-serving-20989efd/summary.json)

**What the 1.67-second gap means.** At 125 concurrent requests, EC2 started
showing text sooner at p95 (0.462 s versus Luna’s 1.070 s), and Luna
finished sooner (1.135 s versus EC2’s 2.802 s). For example, if the retailer’s
support app is waiting for the full JSON reply to fill in an order number
and product name, that step can take about **2.8 seconds on EC2 versus
1.1 seconds on Luna** at the slow end. EC2 still met the 3-second completion objective.

Starting a reply and finishing it are two different parts of the job.
Before the first text appears, the request has to reach the server, wait
for a turn, and have its prompt processed. After that, the model writes
the rest of the answer in small pieces. At this load, EC2 got the first
piece back to the laptop sooner, while Luna delivered the complete answer
sooner. One possibility is that our server starts work quickly and then
shares its GPU across many replies in progress. Differences in network
time, scheduling, hardware, and reply length can also affect what the
laptop sees. The benchmark measures what the caller experiences and does
not isolate which factor caused the gap.

[Initial sweep](results/benchmarks/20261230T135830-hosted-serving-e7577c7b/summary.json) ·
[EC2 50–100](results/benchmarks/20261230T140701-hosted-serving-d5f542fe/summary.json) ·
[Luna 50–100](results/benchmarks/20261230T150730-hosted-serving-18c6867f/summary.json) ·
[Matched 125–175](results/benchmarks/20261230T143700-hosted-serving-20989efd/summary.json) ·
[EC2 200–500](results/benchmarks/20261230T142303-hosted-serving-3d6ac801/summary.json) ·
[Sustained EC2 at 100](results/benchmarks/20261230T140942-hosted-serving-ed906d8e/summary.json) ·
[Benchmark commands](commands.md#phase-47--benchmark-hosted-e4-and-luna-under-load)

### Stage 4.8 — Inference cost and break-even

The estimate uses the same short ticket-labeling and extraction
workload on both services. The Luna benchmark averaged **258.84 input
tokens and 13.32 output tokens per request**, with zero cached input
reported. At Standard API rates of $0.10 per million uncached input tokens
and $0.50 per million output tokens, that is about **$32.54 per million
requests**. [Measured Luna usage](results/benchmarks/20261230T150730-hosted-serving-18c6867f/summary.json) · [Luna pricing](https://developers.openai.com/api/docs/models/gpt-6-luna#pricing)

One `g6.xlarge` in `us-west-2` costs **$0.8048 per hour for compute**. The 150 GiB
gp3 boot disk adds about **$12 per month** at $0.08 per GB-month, and the
deployment's public IPv4 address adds **$0.005 per hour** while assigned. That
works out to about **$0.83 per running hour** when the disk is spread over
a 730-hour month. The estimates below exclude load balancing, data
transfer, taxes, and spare capacity. [EC2 price for `us-west-2`](https://comparecloudservices.com/providers/aws/services/amazon-ec2/pricing/g6-xlarge) · [EBS pricing](https://aws.amazon.com/ebs/pricing/) · [IPv4 pricing](https://aws.amazon.com/vpc/pricing/)

Each row is a full hour at the stated load. To price the **same number of
questions** on both services, we use the EC2 test as a reference: 125
requests in progress corresponded to **75.31 completed replies per second**
in the short sweep. We scale that rate in proportion to the number of
requests in progress. These are traffic estimates. The number in progress
on Luna can differ because it finishes replies at a different speed.
For fleet size, we assume up to **125 concurrent requests per EC2 server**;
above that, we add servers and round the count up.
[Stage 4.7 capacity test](#stage-47--hosted-speed-and-capacity)

| Simultaneous LLM requests | `g6.xlarge` servers | EC2 compute / hour (up to 125 concurrent requests per server) | Luna input + output tokens / hour | Luna cost / hour | Cost difference / hour (Luna minus EC2 compute) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | $0.80 | 0.59 million | $0.07 | −$0.73 |
| 10 | 1 | $0.80 | 5.90 million | $0.71 | −$0.10 |
| **11.4 (break-even)** | **1** | **$0.80** | **6.73 million** | **$0.80** | **$0.00** |
| 100 | 1 | $0.80 | 59.03 million | $7.06 | +$6.25 |
| 200 | 2 | $1.61 | 118.07 million | $14.12 | +$12.51 |
| 500 | 4 | $3.22 | 295.17 million | $35.29 | +$32.08 |
| 1,000 | 8 | $6.44 | 590.33 million | $70.59 | +$64.15 |

A positive difference means Luna costs more than EC2 compute for the
same work. Differences are calculated before rounding to cents. The
fleet estimates assume even routing across servers.

The **compute break-even** is about **11.4 requests in progress on average**,
or **24,730 questions per hour**. That is where Luna matches the $0.8048 hourly
compute charge for one EC2 server. Including disk and IP moves break-even
slightly higher.

**What might that look like at peak hour?** If each customer sends one
message every 30 seconds, this break-even volume is equivalent to about
**206 ongoing support chats**. Each chat generates 120 questions per hour
(3,600 seconds ÷ 30 seconds), so 24,730 ÷ 120 ≈ 206 chats. If those chats
represent **3% of online shoppers**, that implies roughly **6,900 shoppers
online**. We did not measure Amazon's traffic or customer base.
[Support traffic assumptions](roadmap.md#estimating-support-traffic-with-littles-law)

For example, the first row represents about **2,169 short questions in
one hour**, or one new question every **1.66 seconds**. Those requests use
about **561,000 input tokens** and **29,000 output tokens**, for about
**590,000 total tokens**. Most of that is prompt text sent with each
question.

If a customer sends the next question as soon as Luna finishes, our
one-at-a-time benchmark measured **1.25 replies per second**. At that
pace for an hour, Luna would handle about **4,500 questions** and use
about **1.23 million total tokens**. The cost table holds traffic volume
fixed so both services are priced for the same number of questions.
[One-at-a-time benchmark](results/benchmarks/20261230T135830-hosted-serving-e7577c7b/summary.json)

**How to read this.** At 10 requests in progress, Luna is cheaper in this
example. At 100, one EC2 server still has enough measured capacity for
the estimated **60 questions per second**. With the disk and IP included,
the server costs about **$0.83 for the hour**, while the same questions
cost about **$7.06** on Luna. At 1,000 in progress, eight servers is the
estimate using the short test at 125. Using the longer test's **67.59
replies per second per server** would size the same traffic at **nine**
servers before spare capacity. Longer prompts or replies can change both
the API cost and how much work each GPU can handle. [Sustained EC2 test](results/benchmarks/20261230T140942-hosted-serving-ed906d8e/summary.json)

**Break-even for one always-on server** is about **25,400 requests per
hour on average**, or **18.5 million per 730-hour month**, at the measured
token mix and about **$603/month** for compute, disk, and IP. For example,
110,000 of these requests in a month would cost about **$3.58** on Luna.
The monthly total drives the API bill. How busy the busiest hour gets
determines how many EC2 servers need to be available.

At the 100-request load in the table, the estimate is **$3.81 per million
requests on EC2** (including disk and IP) and **$32.54 on Luna**. Dividing
cost by the expected number of correct answers gives **$4.05 per million
correct answers on EC2** and **$35.37 on Luna**. This uses the frozen ticket-labeling and
extraction scores of **47/50** and **46/50**, respectively. The estimate
applies to those structured tasks. Luna scored higher on customer-facing
support replies. [Held-out quality comparison](#stage-46--hosted-held-out-retail-support-evaluation)

### Stage 4.9 — EC2 deployment closeout

Stage 4 is complete. The serving settings, evaluation runs, benchmark
summaries, and cost assumptions are recorded above. We are keeping
`modellab-e4-oregon` for future tests. The owner plans to stop the instance
between sessions. Its EBS disk keeps the deployment files and continues
to incur storage charges while retained.
[Stop and restart commands](commands.md#stop-and-restart-the-ec2-instance)

## Stage 5.1 — Research results review

Reviewed the Stage 1 model selection, Stage 2 training data and SFT, Stage 3 checkpoint comparisons, and Stage 4 cloud inference evaluation against the saved records. The headline scores, serving capacity, and break-even estimates reconciled with their sources. Break-even divides the **$0.8048** hourly compute price by **$0.0000325433** in Luna generation cost per request, giving about **24,730 requests/hour**. The short EC2 test implies about **2,169 requests/hour** per average request in progress, giving the **11.4** concurrency estimate. [Model benchmark run files](#run-files) · [Training comparisons](#before-and-after-development-comparison) · [Serving results](#stage-47--hosted-speed-and-capacity) · [Cost assumptions](#stage-48--inference-cost-and-break-even)

### Paired accuracy changes

Each comparison matches the same case ID, prompt, and answer key. Accuracy changes are in percentage points. The 95% intervals use 20,000 paired bootstrap resamples with replacement within each task, preserving its case count. Each comparison resets Python's random seed to 42. The interval uses the 2.5th and 97.5th percentiles of the resampled accuracy changes. These intervals describe uncertainty across the tested cases and leave training-seed variability unmeasured.

| Comparison | Cases | Newly correct | Newly incorrect | Accuracy change | 95% interval |
| --- | ---: | ---: | ---: | ---: | ---: |
| E2 vs. E0 on retail support development cases with answer keys | 38 | 11 | 1 | +26.3 | +10.5 to +39.5 |
| E4 vs. E2 on retail support development cases with answer keys | 38 | 1 | 0 | +2.6 | 0.0 to +7.9 |
| EC2 E4 vs. Luna on held-out ticket labeling and extraction | 50 | 1 | 0 | +2.0 | 0.0 to +6.0 |

The SFT comparison showed the largest improvement on the shared development cases. The DPO change and hosted structured-task difference each came down to one case. [Development run records](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json) · [Hosted case records](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/cases.jsonl) · [Luna case records](results/evaluation/20261228T145738-stage3-final-4efd9a02/20261228T150659-luna-sahara_final-2c9b9de1/cases.jsonl)

### Evidence limits for the paper

- **What caused the training gains.** E2 measures the combined effect of SFT and the reviewed teacher-response dataset. The study has no SFT control trained only on independently authored answers. The five full training runs used seed 42. The adapter and beta comparisons capture one training run per setting. [SFT results](#stage-24--full-e2-qlora-run) · [Training variants](#stage-33--queryvalue-adapter-and-dpo-beta-variants)
- **Which models ran on the frozen sets.** The frozen general and retail support sets compare local E0, local E4, and Luna. EC2 E4 also ran on the retail support set. The SFT-only checkpoints and DeepSeek have development results, so the frozen sets measure the combined training change from E0 to E4. [Development scorecard](#before-and-after-development-comparison) · [Frozen evaluation](#stage-37--frozen-final-evaluation) · [Hosted held-out evaluation](#stage-46--hosted-held-out-retail-support-evaluation)
- **How quality was scored.** The retail support cases are synthetic. Scores against answer keys also depend on following the requested response format. Open-ended correctness scores come from one judge model and rubric, with case-level spot checks. The main evaluation has no independently scored human rating set. [Scoring rules](#scores) · [Judge discrepancy](#stage-35--what-changed-in-the-replies) · [Locked settings](#stage-36--selected-checkpoint-and-final-evaluation-settings)
- **How far capacity and cost estimates travel.** The load tests repeated 50 short prompts on one L4, with 125 concurrent requests tested in a short sweep and the longer run at 100. Fleet sizing projects from one instance. The economics cover inference for the tested workload at the recorded prices and traffic assumptions. Production traffic, longer conversations, operational labor, and redundancy are outside these estimates. [Capacity measurements](#stage-47--hosted-speed-and-capacity) · [Cost model](#stage-48--inference-cost-and-break-even)

## Stage 5.2 — Reproducible figures

The first figure compares the eight development models on 25 general questions, 38 retail support tasks with answer keys, and 12 Terra-graded support replies per model. Its values come directly from the 16 saved summary files used in the development scorecard. Figure names start with the stage that produced their data. [Scorecard](#scores) · [Source runs](#run-files)

| Figure | Exports |
| --- | --- |
| Eight-model benchmark before ModelLab training | [SVG](visuals/svg/1.5-model-evaluation-comparison.svg) · [PNG](visuals/png/1.5-model-evaluation-comparison.png) |

[Plotting script](visuals/visualizations.py) · [Regeneration command](commands.md#phase-52--regenerate-research-figures)

## Stage 5.3 — Paper figures

| Figure | Supporting runs | Exports |
| --- | --- | --- |
| Fine-tuning all linear layers vs. query and value layers | [E2 training](results/training/20261227T173947-qwen3-4bit-e2-5987e03f/summary.json) · [E2-QV training](results/training/20261228T133128-qwen3-4bit-e2-qv-23a225aa/summary.json) · [Shared development scorecard](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json) | [SVG](visuals/svg/3.3-adapter-layer-comparison.svg) · [PNG](visuals/png/3.3-adapter-layer-comparison.png) |
| How preference strength affected answer quality | [Shared development scorecard](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json) · [Beta variants and training runs](#stage-33--queryvalue-adapter-and-dpo-beta-variants) | [SVG](visuals/svg/3.3-preference-strength-comparison.svg) · [PNG](visuals/png/3.3-preference-strength-comparison.png) |
| Answer quality before and after training | [Shared development scorecard and run paths](results/evaluation/20261228T140348-stage3-dev-3173eb37/comparison.json) · [Before-and-after results](#before-and-after-development-comparison) | [SVG](visuals/svg/3.4-post-training-comparison.svg) · [PNG](visuals/png/3.4-post-training-comparison.png) |
| Where requests go: EC2 and the Luna API | [EC2 launch and firewall](#stage-43--ec2-launch-and-smoke-test) · [Deployment smoke test](#stage-44--vllm-deployment-smoke-test) · [Container, storage mounts, and port mapping](deployment/serve_e4.sh) · [Benchmark routing and workload](commands.md#phase-47--benchmark-hosted-e4-and-luna-under-load) | [SVG](visuals/svg/4.4-cloud-serving-diagram.svg) · [PNG](visuals/png/4.4-cloud-serving-diagram.png) |
| Final evaluation of general and domain-specific tasks | [Original Qwen3 on the laptop](results/evaluation/20261231T134134-e0-frozen-comparison-2d4d4480/comparison.json) · [General questions on trained Qwen3 and Luna](results/evaluation/20261228T145738-stage3-final-4efd9a02/comparison.json) · [Domain-specific cases on EC2 Qwen3 and Luna](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/summary.json) | [SVG](visuals/svg/4.6-final-evaluation-comparison.svg) · [PNG](visuals/png/4.6-final-evaluation-comparison.png) |
| How long users wait for the first text and full reply | [Hosted speed and capacity and source runs](#stage-47--hosted-speed-and-capacity) · [Matched 125–175 request sweep](results/benchmarks/20261230T143700-hosted-serving-20989efd/summary.json) | [SVG](visuals/svg/4.7-hosted-latency.svg) · [PNG](visuals/png/4.7-hosted-latency.png) |
| Replies per second and request failures under load | [Hosted speed and capacity and source runs](#stage-47--hosted-speed-and-capacity) · [Longer EC2 run at 100](results/benchmarks/20261230T140942-hosted-serving-ed906d8e/summary.json) | [SVG](visuals/svg/4.7-hosted-throughput-and-failures.svg) · [PNG](visuals/png/4.7-hosted-throughput-and-failures.png) |
| Projected hourly serving cost and EC2 servers needed | [Pricing and fleet sizing assumptions](#stage-48--inference-cost-and-break-even) · [Luna token usage](results/benchmarks/20261230T150730-hosted-serving-18c6867f/summary.json) · [EC2 capacity at 125 simultaneous requests](results/benchmarks/20261230T143700-hosted-serving-20989efd/summary.json) | [SVG](visuals/svg/4.8-hosted-hourly-cost-and-servers.svg) · [PNG](visuals/png/4.8-hosted-hourly-cost-and-servers.png) |
| Projected serving cost per request and per correct answer | [Traffic and pricing assumptions](#stage-48--inference-cost-and-break-even) · [Luna token usage](results/benchmarks/20261230T150730-hosted-serving-18c6867f/summary.json) · [Matched EC2 capacity benchmark](results/benchmarks/20261230T143700-hosted-serving-20989efd/summary.json) · [Held-out structured task scores](results/evaluation/20261230T133917-ec2-e4-sahara_final-a658bc3a/summary.json) | [SVG](visuals/svg/4.8-cost-per-request-and-correct-answer.svg) · [PNG](visuals/png/4.8-cost-per-request-and-correct-answer.png) |

### Supporting figures

| Figure | Supporting runs | Exports |
| --- | --- | --- |
| Retail support accuracy, speed, and GPU memory | [Development run files](#run-files) · [Timing and memory measurements](#inference-timing-and-memory) | [SVG](visuals/svg/1.5-retail-support-accuracy-speed-memory.svg) · [PNG](visuals/png/1.5-retail-support-accuracy-speed-memory.png) |
| How supervised fine-tuning learned the example answers | [E2 training and validation](results/training/20261227T173947-qwen3-4bit-e2-5987e03f/summary.json) | [SVG](visuals/svg/2.4-supervised-fine-tuning-learning-curve.svg) · [PNG](visuals/png/2.4-supervised-fine-tuning-learning-curve.png) |
| What supervised fine-tuning fixed and missed | [Matched E0 and E2 runs](results/evaluation/20261227T181115-e0-e2-f47e79c4/comparison.json) · [Case-level findings](#stage-26--what-changed-in-the-replies) | [SVG](visuals/svg/2.6-answers-fixed-and-missed-after-fine-tuning.svg) · [PNG](visuals/png/2.6-answers-fixed-and-missed-after-fine-tuning.png) |
| How preference training learned to rank replies | [E4 training and validation](results/training/20261227T222838-qwen3-dpo-e4-9aa209c2/summary.json) | [SVG](visuals/svg/3.2-preference-training-learning-curve.svg) · [PNG](visuals/png/3.2-preference-training-learning-curve.png) |
