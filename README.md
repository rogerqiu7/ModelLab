# ModelLab

Can a small model trained on a laptop match the customer-support quality of a proprietary model accessed through an API, at lower cost? The ModelLab study explored this question using **Sahara**, a fictional online retailer. We trained a small Qwen3 4B model on reviewed Sahara examples with supervised fine-tuning, then used direct preference optimization to teach it which replies were better. We compared its ticket classifications, extracted details, policy decisions, and support replies with GPT-6 Luna on shared tests. The cloud inference evaluation used a single-GPU EC2 deployment to measure Qwen3's quality, response speed, and capacity, and estimate when it could cost less than Luna's API.

**Research paper**

*Small Models, Big Savings? Evaluating Knowledge Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Cloud-Hosted Open-Weight LLMs*

## Model weights and dataset

E4 is the selected Qwen3-4B-Instruct-2507 adapter trained with SFT and DPO. [Download E4 on Hugging Face](https://huggingface.co/rogerqiu77/modellab-qwen3-4b-e4-sft-dpo) · [Verified release and checksums](results.md#e4-release-status) · [Loading example](deployment/huggingface/e4/README.md#load-the-adapter)

The Sahara dataset contains the synthetic SFT examples, DPO preference pairs, and retail-support evaluation cases used in the study, with the applicable policies and task definitions. [Download Sahara on Hugging Face](https://huggingface.co/datasets/rogerqiu77/modellab-sahara) · [Dataset release record](results.md#sahara-dataset-release)

## Technology stack

| Area | Tools and role |
| --- | --- |
| Local environment | Python 3.12 and PowerShell on Windows 11, with an NVIDIA RTX 5050 laptop GPU |
| Model loading and training | PyTorch with CUDA 12.8, Hugging Face Transformers, PEFT for LoRA adapters, and bitsandbytes for 4-bit NF4 quantization |
| Hosted models | DeepSeek V4 Pro drafted training answers, GPT-6 Luna served as the API baseline, and GPT-6.1 Terra graded open-ended replies alongside automatic checks |
| Cloud serving | Docker and vLLM on AWS EC2 `g6.xlarge` with an NVIDIA L4, accessed through AWS Systems Manager Session Manager |

[Verified environment](results.md#verified-local-environment) · [Python dependencies](requirements.txt)

## Repository layout

```text
ModelLab/
├── checks/                 GPU, model, data, and endpoint checks
├── data/
│   ├── retailer/           Sahara policies, task definitions, and schemas
│   ├── evaluation/         Development and frozen evaluation cases
│   └── training/           Reviewed answers and preference pairs
├── training/               Teacher data preparation, SFT, and DPO
├── evaluation/             Shared prompts, scoring, and checkpoint comparisons
├── benchmarks/             Local profiling and hosted load tests
├── deployment/             EC2 setup and vLLM startup scripts
├── results/                Saved run records, metrics, and predictions
├── models.py               Model registry and local loading
├── inference.py            Local generation and timing
└── api_inference.py        Requests to hosted models
```

## What we did

We benchmarked eight models on the same development questions and selected Qwen3-4B-Instruct-2507 as the student. On an RTX 5050 laptop, we used **distillation** to learn from reviewed DeepSeek answers. **Supervised fine-tuning (SFT)** taught Qwen3 from 300 worked examples, and **direct preference optimization (DPO)** continued training on 160 pairs of better and worse replies. We compared training variants on the same prompts and selected E4 for the held-out tests. [Model benchmark](results.md#development-benchmark) · [Training data](results.md#stage-22--retail-support-training-data) · [Checkpoint comparison](results.md#before-and-after-development-comparison)

```mermaid
flowchart LR
    A[Benchmark eight models] --> B[Select Qwen3 4B]
    B --> C[Fine-tune on reviewed teacher answers]
    C --> D[Train on preferred and rejected replies]
    D --> E[Select E4 and evaluate on held-out cases]
```

We then served the selected 4-bit model with vLLM on one AWS `g6.xlarge` with an NVIDIA L4. The laptop sent the same test workload to both endpoints to compare response quality, speed, and cost. [Deployment and smoke test](results.md#stage-44--vllm-deployment-smoke-test) · [Serving benchmark](results.md#stage-47--hosted-speed-and-capacity)

```mermaid
flowchart LR
    A[RTX 5050 laptop] -->|AWS Session Manager tunnel| B["EC2 in us-west-2 runs Qwen3 E4 with vLLM"]
    A -->|Hosted API| C[GPT-6 Luna]
    B --> D[Compare quality, speed, and cost]
    C --> D
```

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

## Key Findings

Hosted Qwen3 and Luna scored within one case of each other on ticket labeling and extraction. Self-hosting cost less in our estimates at sustained traffic above the break-even point. Luna gave better customer-facing replies and finished responses faster in the 125-concurrent-request test. [Evaluation and cost results](results.md#stage-46--hosted-held-out-retail-support-evaluation)

### Post-Training comparison

This table compares the original Qwen3, its fine-tuned versions, and GPT-6 Luna on the development questions. SFT teaches from reviewed example answers; DPO further trains the model to prefer better replies. The number columns count correct answers, while Terra's last two columns are average ratings from 1 to 5.

| Model | General /25 | Sahara ticket labels /13 | Sahara extraction /13 | Sahara policy decisions /12 | Terra policy correctness /5 | Terra support correctness /5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B + prompt context (E0, 4-bit, before Sahara fine-tuning) | 15 | 13 | 9 | 5 | 3.08 | 3.58 |
| GPT-6 Luna | 23 | 13 | 12 | 8 | 3.92 | 4.75 |
| [E2 — QLoRA fine-tuning, all linear layers](results.md#stage-24--full-e2-qlora-run) | 17 | 13 | 13 | 11 | 4.75 | 4.50 |
| E2 variant — QLoRA fine-tuning, query and value layers only | 16 | 13 | 12 | 11 | 4.58 | 3.92 |
| [E4 — E2 followed by DPO, beta 0.1](results.md#stage-32--full-e4-training) | 18 | 13 | 13 | 12 | 4.92 | 4.42 |
| E4 variant — E2 followed by DPO, beta 0.05 | 18 | 12 | 13 | 10 | 4.42 | 4.33 |
| E4 variant — E2 followed by DPO, beta 0.5 | 17 | 13 | 13 | 12 | 4.92 | 4.42 |

**Takeaway:** SFT raised Qwen3's automatic Sahara score from 27/38 to 37/38, and E4 with DPO at beta 0.1 raised it to 38/38. E4 was the strongest overall Qwen3 option on these development results, but E2 had a slightly better support rating, and Luna scored higher on general questions and customer replies. [Development comparison](results.md#before-and-after-development-comparison)

### Final evaluation of general and domain-specific tasks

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

Trained Qwen3 on EC2 scored 47/50 on ticket labeling and detail extraction combined, compared with 40/50 for base Qwen3 on the laptop and 46/50 for Luna. Luna led on general questions, policy decisions, policy explanations, and written support replies. [Figure 4.6](visuals/svg/4.6-final-evaluation-comparison.svg) · [Results and source runs](results.md#final-evaluation-of-general-and-domain-specific-tasks)

### Hosted speed and capacity comparison

This table shows how our EC2 hosted LLM performed as more requests arrived at once. The delay columns show the 95th-percentile time to first and final text; lower is faster. Replies per second shows how many answers the service completed.

| Concurrent requests | EC2 first / last text p95 (s) | Luna first / last text p95 (s) | EC2 replies/s | Luna replies/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.220 / 0.587 | 1.288 / 1.400 | 2.67 | 1.25 |
| 50 | 0.800 / 1.976 | 1.234 / 1.292 | 39.55 | 19.54 |
| 75 | 0.489 / 2.213 | 0.967 / 1.030 | 52.42 | 90.69 |
| 100 | 0.529 / 2.493 | 0.863 / 0.978 | 62.24 | 103.28 |
| 125 | 0.462 / 2.802 | 1.070 / 1.135 | 75.31 | 116.86 |
| 150 | 0.508 / 3.166 | 1.754 / 1.907 | 80.76 | 79.31 |
| 200 | 0.716 / 3.870 | — | 87.91 | — |

**Takeaway:** At 125 concurrent requests, EC2 started replying sooner, but Luna finished replies sooner and handled more replies per second. EC2 still met our 3-second final-text target in that short test; in a longer test at 100 requests, it sustained 67.59 replies per second with no failures. So EC2 showed useful capacity, but it was not faster in every comparison. [Capacity measurements](results.md#stage-47--hosted-speed-and-capacity)

### Inference cost and break-even

This table estimates hourly API and EC2 GPU-compute costs for the tested labeling and extraction workload. For the EC2 estimate, we assume up to 125 concurrent requests per server and add another server above that. The difference is Luna's estimated cost minus EC2 compute cost, so a positive number means EC2 compute is cheaper. It does not include other cloud costs such as storage or operations.

| Simultaneous LLM requests | `g6.xlarge` servers | EC2 compute / hour (up to 125 concurrent requests per server) | Luna input + output tokens / hour | Luna cost / hour | Cost difference / hour (Luna minus EC2 compute) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | $0.80 | 0.59 million | $0.07 | −$0.73 |
| 10 | 1 | $0.80 | 5.90 million | $0.71 | −$0.10 |
| **11.4 (break-even)** | **1** | **$0.80** | **6.73 million** | **$0.80** | **$0.00** |
| 100 | 1 | $0.80 | 59.03 million | $7.06 | +$6.25 |
| 200 | 2 | $1.61 | 118.07 million | $14.12 | +$12.51 |
| 500 | 4 | $3.22 | 295.17 million | $35.29 | +$32.08 |
| 1,000 | 8 | $6.44 | 590.33 million | $70.59 | +$64.15 |

**Takeaway:** The estimated break-even point is about 11.4 requests in progress on average, or roughly 24,730 requests per hour for this workload. Below that, Luna's API estimate is cheaper; above it, EC2 compute alone is estimated to cost less. This is a workload-specific estimate based on synthetic cases and depends on request length, sustained traffic, and server uptime. [Cost assumptions](results.md#stage-48--inference-cost-and-break-even) · [Held-out results](results.md#stage-37--frozen-final-evaluation) · [Hosted quality](results.md#stage-46--hosted-held-out-retail-support-evaluation)

### What this means

One EC2 `g6.xlarge` costs about **$0.80 per hour in compute**. In our
short load test, it handled **125 concurrent requests**, with 95% of
replies finishing within **2.802 seconds**.

At an average of **11.4 requests in progress**, GPT-6 Luna's estimated API
cost is also about **$0.80 per hour**, roughly matching one EC2 server's compute
cost. Using the throughput measured at 125 concurrent requests and
assuming it scales proportionally, this break-even workload corresponds
to about **24,730 requests per hour**.

If each ongoing support chat user sends one question every 30 seconds, it
generates **120 questions per hour**. So **24,730 ÷ 120 ≈ 206 ongoing
chats**. Above this level, EC2's estimated compute cost is lower than
Luna's API cost for this workload, but other cloud costs are not included
and EC2 is not automatically the better choice overall.

If **206 ongoing chats** represent an assumed **3% of online shoppers**,
that implies about **6,900 shoppers online**. These are illustrative
figures for fictional Sahara; we did not measure Amazon's traffic or
customer base. [Sahara traffic assumptions](roadmap.md#estimating-support-traffic-with-littles-law)

## Key visuals

### 1.5 · Eight-model starting benchmark

Compares eight models on general questions and retail support tasks before training. We used this benchmark to select Qwen3 4B for training.

[![Eight-model benchmark before training](visuals/png/1.5-model-evaluation-comparison.png)](visuals/svg/1.5-model-evaluation-comparison.svg)

### 3.4 · Answer quality before and after training

Compares base Qwen3, SFT, and SFT + DPO on the same development questions. The selected SFT + DPO checkpoint answered all 38 retail support questions with answer keys correctly.

[![Development scores before and after Qwen3 training](visuals/png/3.4-post-training-comparison.png)](visuals/svg/3.4-post-training-comparison.svg)

### 4.4 · How requests reach Qwen3 and Luna

Shows how the laptop reaches Qwen3 through an AWS Session Manager tunnel to EC2 in `us-west-2`, and how Docker, vLLM, and the NVIDIA L4 serve the model. The laptop calls Luna over HTTPS.

[![Cloud serving architecture and EC2 request sequence](visuals/png/4.4-cloud-serving-diagram.png)](visuals/svg/4.4-cloud-serving-diagram.svg)

### 4.6 · Final evaluation on held-out questions

Compares base Qwen3, Qwen3 + SFT + DPO, and Luna on 50 general questions and 100 retail support cases. Trained Qwen3 scored 47/50 on ticket labeling and detail extraction combined, and Luna scored 46/50.

[![Held-out general and domain-specific evaluation scores](visuals/png/4.6-final-evaluation-comparison.png)](visuals/svg/4.6-final-evaluation-comparison.svg)

### 4.7 · Time to first text and full reply

Shows the 95th-percentile wait for the first text and the full reply as load increased. At 125 simultaneous requests, EC2 started replying sooner and Luna finished sooner.

[![95th-percentile time to first text and full reply under load](visuals/png/4.7-hosted-latency.png)](visuals/svg/4.7-hosted-latency.svg)

## Reproduce the experiments

- [Roadmap](roadmap.md) covers the research design, completed stages, and publication plan.
- [Results](results.md) links the measurements and findings to saved runs.
- [Training commands](commands.md#phase-24--full-e2-qlora-training) start with the full SFT run and walk through checkpoint comparison and DPO.
- [Held-out evaluation](commands.md#phase-37--compare-e4-and-luna-on-the-frozen-final-questions) and [hosted load testing](commands.md#phase-47--benchmark-hosted-e4-and-luna-under-load) reproduce the quality and serving comparisons.

## License

ModelLab is released under the [MIT License](LICENSE).
