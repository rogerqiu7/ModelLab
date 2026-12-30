# Stage 4.7 — Hosted Sahara speed and capacity

Workload: 50 distinct cases, 10 pass(es) per load level.

| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| luna | 50 | 50 | 500/500 | 0.755 / 1.234 | 0.817 / 1.292 | 19.54 | 0.0% | 471/500 | no |
| luna | 75 | 75 | 500/500 | 0.579 / 0.967 | 0.645 / 1.030 | 90.69 | 0.0% | 469/500 | yes |
| luna | 100 | 100 | 500/500 | 0.580 / 0.863 | 0.639 / 0.978 | 103.28 | 0.0% | 468/500 | yes |

See `summary.json` for thresholds, elapsed time, and token totals. Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run before using its throughput to estimate capacity.
