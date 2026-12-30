# ModelLab

Can a small model trained on a laptop match the customer-support quality of a proprietary model accessed through an API, at lower cost? ModelLab explored this question using **Sahara** (Amazon), a fictional online retailer. We trained Qwen3 on reviewed Sahara examples with supervised fine-tuning, then used direct preference optimization to teach it which replies were better. We compared its ticket classifications, extracted details, policy decisions, and support replies with GPT-6 Luna on shared tests. We then hosted Qwen3 on an AWS EC2 GPU instance to measure quality, response speed, and capacity, and estimate the traffic levels at which it could cost less than Luna's API.

**Research paper**

*Small Models, Big Savings? Evaluating Distillation, Supervised Fine-Tuning, and Direct Preference Optimization for Cost-Efficient Cloud-Hosted Open-Weight LLMs*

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

We benchmarked eight models on the same development questions and selected Qwen3-4B-Instruct-2507 as the student. On an RTX 5050 laptop, we used **distillation** to learn from reviewed DeepSeek answers. **Supervised fine-tuning (SFT)** taught Qwen3 from 300 worked examples, and **direct preference optimization (DPO)** continued training on 160 pairs of better and worse replies. We compared training variants on the same prompts and selected E4 for the held-out tests. [Model benchmark](results.md#development-benchmark) · [Training data](results.md#stage-22--sahara-training-data) · [Checkpoint comparison](results.md#before-and-after-development-comparison)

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
    A[RTX 5050 laptop] -->|AWS Session Manager tunnel| B["Oregon EC2 runs Qwen3 E4 with vLLM"]
    A -->|Hosted API| C[GPT-6 Luna]
    B --> D[Compare quality, speed, and cost]
    C --> D
```

## Key Findings

Hosted Qwen3 and Luna scored within one case of each other on ticket labeling and extraction. Self-hosting cost less in our estimates at sustained traffic above the break-even point. Luna gave better customer-facing replies and finished responses faster in the 125-concurrent-request test. [Evaluation and cost results](results.md#stage-46--hosted-held-out-sahara-evaluation)

### Post-Training comparison

This table compares the original Qwen3, its fine-tuned versions, and GPT-6 Luna on the development questions. SFT teaches from reviewed example answers; DPO further trains the model to prefer better replies. The number columns count correct answers, while Terra's last two columns are average ratings from 1 to 5.

| Model | General /25 | Sahara ticket labels /13 | Sahara extraction /13 | Sahara policy decisions /12 | Terra policy correctness /5 | Terra support correctness /5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B + prompt context (E0, 4-bit, before Sahara fine-tuning) | 15 | 13 | 9 | 5 | 3.08 | 3.58 |
| GPT-6 Luna | 23 | 13 | 12 | 8 | 3.92 | 4.75 |
| [E2 — QLoRA fine-tuning, all linear layers](#stage-24--full-e2-qlora-run) | 17 | 13 | 13 | 11 | 4.75 | 4.50 |
| E2 variant — QLoRA fine-tuning, query and value layers only | 16 | 13 | 12 | 11 | 4.58 | 3.92 |
| [E4 — E2 followed by DPO, beta 0.1](#stage-32--full-e4-training) | 18 | 13 | 13 | 12 | 4.92 | 4.42 |
| E4 variant — E2 followed by DPO, beta 0.05 | 18 | 12 | 13 | 10 | 4.42 | 4.33 |
| E4 variant — E2 followed by DPO, beta 0.5 | 17 | 13 | 13 | 12 | 4.92 | 4.42 |

**Takeaway:** SFT raised Qwen3's automatic Sahara score from 27/38 to 37/38, and E4 with DPO at beta 0.1 raised it to 38/38. E4 was the strongest overall Qwen3 option on these development results, but E2 had a slightly better support rating, and Luna scored higher on general questions and customer replies. [Development comparison](results.md#before-and-after-development-comparison)

### EC2 Hosted post-trained Qwen3 Qwen3 comparison vs Luna

This table compares our post-trained Qwen3 model on the laptop, the same model hosted on EC2, and GPT-6 Luna on 100 Sahara cases.

| Measure | Laptop Qwen3 | EC2 Qwen3 | GPT-6 Luna |
| --- | ---: | ---: | ---: |
| Ticket labels | 24/25 | 25/25 | 25/25 |
| Information extraction | 22/25 | 22/25 | 21/25 |
| Ticket labels and extraction combined | 46/50 | 47/50 | 46/50 |
| Policy decisions | 17/25 | 17/25 | 18/25 |
| Terra policy correctness | 3.80/5 | 3.76/5 | 4.08/5 |
| Terra support correctness | 4.04/5 | 4.08/5 | 4.68/5 |

**Takeaway:** EC2 Qwen3 slightly led on ticket labels and extraction combined (47/50 vs. Luna's 46/50) and matched laptop Qwen3 on policy decisions. Luna scored higher on policy and support quality, so EC2 Qwen3 was competitive on structured tasks but weaker on customer replies.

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

**Takeaway:** The estimated break-even point is about 11.4 requests in progress on average, or roughly 24,730 requests per hour for this workload. Below that, Luna's API estimate is cheaper; above it, EC2 compute alone is estimated to cost less. This is a workload-specific estimate based on synthetic cases and depends on request length, sustained traffic, and server uptime. [Cost assumptions](results.md#stage-48--inference-cost-and-break-even) · [Held-out results](results.md#stage-37--frozen-final-evaluation) · [Hosted quality](results.md#stage-46--hosted-held-out-sahara-evaluation)

### What break-even could mean for a company

If each customer sends one message every 30 seconds, this break-even volume
is equivalent to about **206 ongoing support chats**. Because each chat would generate
120 questions per hour (3,600 seconds ÷ 30 seconds), so 24,730 (our break-even requests per hour) ÷ 120 ≈ 206
chats. Assuming those chats represent **3% of online shoppers**, that
implies about **6,900 shoppers online** across the store. 
These are illustrative figures for fictional
Sahara; we did not measure Amazon's traffic or customer base.
[Sahara traffic assumptions](roadmap.md#sizing-saharas-traffic-with-littles-law)

## Reproduce the experiments

- [Roadmap](roadmap.md) covers the research design, completed stages, and publication plan.
- [Results](results.md) links the measurements and findings to saved runs.
- [Training commands](commands.md#phase-24--full-e2-qlora-training) start with the full SFT run and walk through checkpoint comparison and DPO.
- [Held-out evaluation](commands.md#phase-37--compare-e4-and-luna-on-the-frozen-final-questions) and [hosted load testing](commands.md#phase-47--benchmark-hosted-e4-and-luna-under-load) reproduce the quality and serving comparisons.

## License

ModelLab is released under the [MIT License](LICENSE).
