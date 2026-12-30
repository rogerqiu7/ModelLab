# Stage 4.7 — Hosted Sahara speed and capacity

Workload: 50 distinct cases, 30 s submission window per load level.

| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ec2 | 125 | 125 | 2387/2387 | 0.348 / 0.462 | 0.826 / 2.802 | 75.31 | 0.0% | 2211/2387 | yes |
| luna | 125 | 125 | 5194/5213 | 0.537 / 1.070 | 0.598 / 1.135 | 116.86 | 0.4% | 4897/5213 | no |
| ec2 | 150 | 150 | 2565/2565 | 0.392 / 0.508 | 0.987 / 3.166 | 80.76 | 0.0% | 2371/2565 | no |
| luna | 150 | 150 | 4581/4619 | 0.563 / 1.754 | 0.624 / 1.907 | 79.31 | 0.8% | 4302/4619 | no |
| ec2 | 175 | 175 | 2726/2726 | 0.455 / 0.570 | 1.257 / 3.496 | 85.71 | 0.0% | 2535/2726 | no |
| luna | 175 | 175 | 6819/6838 | 0.562 / 1.050 | 0.621 / 1.112 | 164.22 | 0.3% | 6395/6838 | no |

See `summary.json` for thresholds, elapsed time, and token totals. Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run before using its throughput to estimate capacity.
