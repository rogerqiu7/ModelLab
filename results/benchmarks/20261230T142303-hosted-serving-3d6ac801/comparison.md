# Stage 4.7 — Hosted Sahara speed and capacity

Workload: 50 distinct cases, 30 s submission window per load level.

| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ec2 | 200 | 200 | 2811/2811 | 0.478 / 0.716 | 2.164 / 3.870 | 87.91 | 0.0% | 2625/2811 | no |
| ec2 | 300 | 300 | 3219/3219 | 0.819 / 1.100 | 1.847 / 4.970 | 98.94 | 0.0% | 2975/3219 | no |
| ec2 | 500 | 500 | 3390/3390 | 2.823 / 3.402 | 3.886 / 7.109 | 98.17 | 0.0% | 3134/3390 | no |

See `summary.json` for thresholds, elapsed time, and token totals. Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run before using its throughput to estimate capacity.
