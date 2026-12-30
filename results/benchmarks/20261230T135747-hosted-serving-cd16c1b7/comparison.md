# Stage 4.7 — Hosted Sahara speed and capacity

Workload: 4 distinct cases, 1 pass(es) per load level.

| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ec2 | 1 | 1 | 4/4 | 0.214 / 0.306 | 0.457 / 0.608 | 2.23 | 0.0% | 4/4 | yes |
| luna | 1 | 1 | 4/4 | 0.866 / 1.035 | 0.920 / 1.035 | 0.99 | 0.0% | 4/4 | no |
| ec2 | 2 | 2 | 4/4 | 0.240 / 0.365 | 0.608 / 1.257 | 2.60 | 0.0% | 4/4 | yes |
| luna | 2 | 2 | 4/4 | 0.799 / 0.912 | 0.808 / 0.983 | 2.25 | 0.0% | 4/4 | yes |

See `summary.json` for thresholds, elapsed time, and token totals. Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run before using its throughput to estimate capacity.
