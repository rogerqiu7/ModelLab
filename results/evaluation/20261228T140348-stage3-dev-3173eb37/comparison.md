# Stage 3 development comparison

| Model | General /25 | Sahara ticket labels /13 | Sahara extraction /13 | Sahara policy decisions /12 | Terra policy correctness /5 | Terra support correctness /5 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Qwen3 4B + prompt context (E0, 4-bit, before Sahara fine-tuning) | 15 | 13 | 9 | 5 | 3.08 | 3.58 |
| GPT-6 Luna | 23 | 13 | 12 | 8 | 3.92 | 4.75 |
| E2 — QLoRA fine-tuning, all linear layers | 17 | 13 | 13 | 11 | 4.75 | 4.50 |
| E2 variant — QLoRA fine-tuning, query and value layers only | 16 | 13 | 12 | 11 | 4.58 | 3.92 |
| E4 — E2 followed by DPO, beta 0.1 | 18 | 13 | 13 | 12 | 4.92 | 4.42 |
| E4 variant — E2 followed by DPO, beta 0.05 | 18 | 12 | 13 | 10 | 4.42 | 4.33 |
| E4 variant — E2 followed by DPO, beta 0.5 | 17 | 13 | 13 | 12 | 4.92 | 4.42 |
