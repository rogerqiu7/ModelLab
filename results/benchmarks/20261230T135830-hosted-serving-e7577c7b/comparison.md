# Stage 4.7 — Hosted Sahara speed and capacity

Workload: 50 distinct cases, 1 pass(es) per load level.

| Provider | Target load | Peak in flight | Replies | First text p50 / p95 (s) | Last text p50 / p95 (s) | Replies/s | Failed | Correct | Meets targets |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| ec2 | 1 | 1 | 50/50 | 0.191 / 0.220 | 0.344 / 0.587 | 2.67 | 0.0% | 47/50 | yes |
| luna | 1 | 1 | 50/50 | 0.622 / 1.288 | 0.695 / 1.400 | 1.25 | 0.0% | 47/50 | no |
| ec2 | 2 | 2 | 50/50 | 0.163 / 0.176 | 0.475 / 1.113 | 3.05 | 0.0% | 47/50 | yes |
| luna | 2 | 2 | 50/50 | 0.544 / 0.849 | 0.604 / 0.880 | 2.95 | 0.0% | 48/50 | yes |
| ec2 | 4 | 4 | 50/50 | 0.219 / 0.228 | 0.937 / 1.428 | 4.47 | 0.0% | 47/50 | yes |
| luna | 4 | 4 | 50/50 | 0.560 / 0.837 | 0.624 / 0.923 | 5.71 | 0.0% | 46/50 | yes |
| ec2 | 8 | 8 | 50/50 | 0.226 / 0.242 | 0.677 / 1.408 | 8.63 | 0.0% | 47/50 | yes |
| luna | 8 | 8 | 50/50 | 0.581 / 0.923 | 0.629 / 0.999 | 11.15 | 0.0% | 48/50 | yes |
| ec2 | 16 | 16 | 50/50 | 0.238 / 0.250 | 0.713 / 1.430 | 14.88 | 0.0% | 46/50 | yes |
| luna | 16 | 16 | 50/50 | 0.605 / 0.960 | 0.674 / 1.005 | 11.99 | 0.0% | 48/50 | yes |

See `summary.json` for thresholds, elapsed time, and token totals. Warm-ups are recorded separately. Confirm a passing EC2 level with a longer run before using its throughput to estimate capacity.
