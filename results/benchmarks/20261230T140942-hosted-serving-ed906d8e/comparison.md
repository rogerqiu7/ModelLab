# Stage 4.7 — Hosted Sahara speed and capacity

Workload: 50 distinct cases, 150 pass(es) per load level.

| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ec2 | 100 | 100 | 7500/7500 | 0.317 / 0.414 | 1.057 / 2.557 | 67.59 | 0.0% | 6953/7500 | yes |

See `summary.json` for thresholds, elapsed time, and token totals. Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run before using its throughput to estimate capacity.
