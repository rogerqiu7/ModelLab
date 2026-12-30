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

| Concurrent requests | EC2 first / last text p95 (s) | Luna first / last text p95 (s) | EC2 replies/s | Luna replies/s |
| ---: | ---: | ---: | ---: | ---: |
| 1 | 0.220 / 0.587 | 1.288 / 1.400 | 2.67 | 1.25 |
| 50 | 0.800 / 1.976 | 1.234 / 1.292 | 39.55 | 19.54 |
| 75 | 0.489 / 2.213 | 0.967 / 1.030 | 52.42 | 90.69 |
| 100 | 0.529 / 2.493 | 0.863 / 0.978 | 62.24 | 103.28 |
| 125 | 0.462 / 2.802 | 1.070 / 1.135 | 75.31 | 116.86 |
| 150 | 0.508 / 3.166 | 1.754 / 1.907 | 80.76 | 79.31 |
| 200 | 0.716 / 3.870 | — | 87.91 | — |

| Simultaneous LLM requests | `g6.xlarge` servers | EC2 compute / hour | Luna input + output tokens / hour | Luna cost / hour | Cost difference / hour (Luna minus EC2 compute) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 1 | $0.80 | 0.59 million | $0.07 | −$0.73 |
| 10 | 1 | $0.80 | 5.90 million | $0.71 | −$0.10 |
| **11.4 (break-even)** | **1** | **$0.80** | **6.73 million** | **$0.80** | **$0.00** |
| 100 | 1 | $0.80 | 59.03 million | $7.06 | +$6.25 |
| 200 | 2 | $1.61 | 118.07 million | $14.12 | +$12.51 |
| 500 | 4 | $3.22 | 295.17 million | $35.29 | +$32.08 |
| 1,000 | 8 | $6.44 | 590.33 million | $70.59 | +$64.15 |

| Measure | Qwen3 E4 on EC2 | GPT-6 Luna |
| --- | ---: | ---: |
| Held-out ticket labeling and extraction | 47/50 | 46/50 |
| Held-out support reply correctness (Terra judge) | 4.08/5 | 4.68/5 |
| Time to first text at 125 concurrent requests (95th percentile) | 0.46 s | 1.07 s |
| Time to full reply at 125 concurrent requests (95th percentile) | 2.80 s | 1.14 s |
| Estimated hourly cost for equal traffic at the 100-request EC2 load | $0.83 with disk and IP | $7.06 |

On the development set, Qwen3 improved from **27/38** to **37/38** on automatic Sahara checks after SFT and to **38/38** after DPO. In the held-out tests, Luna led on general questions and customer-facing support replies. [Development comparison](results.md#before-and-after-development-comparison) · [Held-out results](results.md#stage-37--frozen-final-evaluation) · [Hosted quality](results.md#stage-46--hosted-held-out-sahara-evaluation)

One EC2 server met the pilot’s 3-second target for 95% of replies at **125 concurrent requests** in a short test. In a longer test at 100, it sustained **67.59 replies per second** with zero failures. For the same short labeling and extraction tasks, the estimated compute break-even was **about 24,730 requests per hour**, equivalent to **11.4 requests in progress on average** on EC2. These estimates use synthetic cases and depend on request length, traffic, and server uptime. [Capacity measurements](results.md#stage-47--hosted-speed-and-capacity) · [Cost assumptions](results.md#stage-48--inference-cost-and-break-even)

## Quick start

From the repository root in PowerShell, create and activate the Python 3.12 environment using the [setup guide](commands.md#create-and-activate-the-environment). Start by checking the included evaluation data. This step uses local files and needs only Python.

```powershell
python -m checks.check_evaluation_data
```

Expect four `cases OK` lines followed by `Evaluation data version 1.0: OK`. For local inference and training, follow the guide to install the CUDA build of PyTorch and project dependencies, then run the GPU and model smoke checks. Hosted API runs use keys configured through [`.env.example`](.env.example). [GPU setup and smoke checks](commands.md#phase-11--setup-and-smoke-test)

## Reproduce the experiments

- [Roadmap](roadmap.md) covers the research design, completed stages, and publication plan.
- [Results](results.md) links the measurements and findings to saved runs.
- [Training commands](commands.md#phase-24--full-e2-qlora-training) start with the full SFT run and walk through checkpoint comparison and DPO.
- [Held-out evaluation](commands.md#phase-37--compare-e4-and-luna-on-the-frozen-final-questions) and [hosted load testing](commands.md#phase-47--benchmark-hosted-e4-and-luna-under-load) reproduce the quality and serving comparisons.

## License

ModelLab is released under the [MIT License](LICENSE).
