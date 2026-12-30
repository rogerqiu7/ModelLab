# Stage 4.7 — Hosted Sahara speed and capacity

Workload: 50 distinct cases, 10 pass(es) per load level.

| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ec2 | 50 | 50 | 500/500 | 0.375 / 0.800 | 1.161 / 1.976 | 39.55 | 0.0% | 467/500 | yes |
| ec2 | 75 | 75 | 500/500 | 0.391 / 0.489 | 0.974 / 2.213 | 52.42 | 0.0% | 466/500 | yes |
| ec2 | 100 | 100 | 500/500 | 0.322 / 0.529 | 1.043 / 2.493 | 62.24 | 0.0% | 463/500 | yes |

See `summary.json` for thresholds, elapsed time, and token totals. Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run before using its throughput to estimate capacity.
