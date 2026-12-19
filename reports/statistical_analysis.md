# Statistical Analysis of Paired Seed Comparisons

Source: `results/comparison.json`  |  Reference: `ultron` vs baseline: `nanogpt`  |  Max paired seeds: 5


Differences are `ultron - baseline`; negative is better for loss/perplexity, positive is better for accuracy. Confidence intervals and tests require n≥2 (bootstrap n≥4). With fewer seeds they are intentionally omitted rather than invented.


| Dataset | Protocol | Metric | n | ULTRON mean ± std | Baseline mean ± std | Mean diff | Rel. diff | ULTRON wins | p (paired t) | p (Wilcoxon) |
|---|---|---|---:|---|---|---:|---:|---:|---:|---:|
| arithmetic | A_token_matched | test_loss | 1 | 2.0428 ± 0.0000 | 1.8639 ± 0.0000 | +0.1790 | +9.60% | 0/1 | n/a | n/a |
| arithmetic | A_token_matched | test_perplexity | 1 | 7.7123 ± 0.0000 | 6.4486 ± 0.0000 | +1.2637 | +19.60% | 0/1 | n/a | n/a |
| arithmetic | A_token_matched | ood_loss | 1 | 3.2142 ± 0.0000 | 2.4254 ± 0.0000 | +0.7888 | +32.52% | 0/1 | n/a | n/a |
| arithmetic | A_token_matched | ood_perplexity | 1 | 24.8834 ± 0.0000 | 11.3068 ± 0.0000 | +13.5766 | +120.07% | 0/1 | n/a | n/a |
| arithmetic | A_token_matched | test_next_token_accuracy | 1 | 0.3110 ± 0.0000 | 0.3277 ± 0.0000 | -0.0167 | -5.09% | 0/1 | n/a | n/a |
| arithmetic | A_token_matched | test_exact_match_accuracy | 1 | 0.0018 ± 0.0000 | 0.0046 ± 0.0000 | -0.0028 | -60.87% | 0/1 | n/a | n/a |
| arithmetic | A_token_matched | ood_exact_match_accuracy | 1 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | +0.0000 | n/a | 0/1 | n/a | n/a |
| arithmetic | B_compute_matched | test_loss | 1 | 2.0428 ± 0.0000 | 1.8616 ± 0.0000 | +0.1812 | +9.73% | 0/1 | n/a | n/a |
| arithmetic | B_compute_matched | test_perplexity | 1 | 7.7123 ± 0.0000 | 6.4342 ± 0.0000 | +1.2781 | +19.86% | 0/1 | n/a | n/a |
| arithmetic | B_compute_matched | ood_loss | 1 | 3.2142 ± 0.0000 | 2.4110 ± 0.0000 | +0.8032 | +33.31% | 0/1 | n/a | n/a |
| arithmetic | B_compute_matched | ood_perplexity | 1 | 24.8834 ± 0.0000 | 11.1451 ± 0.0000 | +13.7383 | +123.27% | 0/1 | n/a | n/a |
| arithmetic | B_compute_matched | test_next_token_accuracy | 1 | 0.3110 ± 0.0000 | 0.3290 ± 0.0000 | -0.0181 | -5.49% | 0/1 | n/a | n/a |
| arithmetic | B_compute_matched | test_exact_match_accuracy | 1 | 0.0018 ± 0.0000 | 0.0052 ± 0.0000 | -0.0034 | -65.38% | 0/1 | n/a | n/a |
| arithmetic | B_compute_matched | ood_exact_match_accuracy | 1 | 0.0000 ± 0.0000 | 0.0000 ± 0.0000 | +0.0000 | n/a | 0/1 | n/a | n/a |
| logic | A_token_matched | test_loss | 1 | 0.3471 ± 0.0000 | 0.3667 ± 0.0000 | -0.0196 | -5.35% | 1/1 | n/a | n/a |
| logic | A_token_matched | test_perplexity | 1 | 1.4149 ± 0.0000 | 1.4429 ± 0.0000 | -0.0280 | -1.94% | 1/1 | n/a | n/a |
| logic | A_token_matched | ood_loss | 1 | 3.0133 ± 0.0000 | 0.3674 ± 0.0000 | +2.6459 | +720.22% | 0/1 | n/a | n/a |
| logic | A_token_matched | ood_perplexity | 1 | 20.3540 ± 0.0000 | 1.4439 ± 0.0000 | +18.9101 | +1309.61% | 0/1 | n/a | n/a |
| logic | A_token_matched | test_next_token_accuracy | 1 | 0.7695 ± 0.0000 | 0.7475 ± 0.0000 | +0.0220 | +2.94% | 1/1 | n/a | n/a |
| logic | A_token_matched | test_exact_match_accuracy | 1 | 0.5390 ± 0.0000 | 0.4950 ± 0.0000 | +0.0440 | +8.89% | 1/1 | n/a | n/a |
| logic | A_token_matched | ood_exact_match_accuracy | 1 | 0.1190 ± 0.0000 | 0.5040 ± 0.0000 | -0.3850 | -76.39% | 0/1 | n/a | n/a |
| logic | B_compute_matched | test_loss | 1 | 0.3471 ± 0.0000 | 0.3665 ± 0.0000 | -0.0194 | -5.29% | 1/1 | n/a | n/a |
| logic | B_compute_matched | test_perplexity | 1 | 1.4149 ± 0.0000 | 1.4426 ± 0.0000 | -0.0277 | -1.92% | 1/1 | n/a | n/a |
| logic | B_compute_matched | ood_loss | 1 | 3.0133 ± 0.0000 | 0.3672 ± 0.0000 | +2.6461 | +720.70% | 0/1 | n/a | n/a |
| logic | B_compute_matched | ood_perplexity | 1 | 20.3540 ± 0.0000 | 1.4436 ± 0.0000 | +18.9104 | +1309.92% | 0/1 | n/a | n/a |
| logic | B_compute_matched | test_next_token_accuracy | 1 | 0.7695 ± 0.0000 | 0.7475 ± 0.0000 | +0.0220 | +2.94% | 1/1 | n/a | n/a |
| logic | B_compute_matched | test_exact_match_accuracy | 1 | 0.5390 ± 0.0000 | 0.4950 ± 0.0000 | +0.0440 | +8.89% | 1/1 | n/a | n/a |
| logic | B_compute_matched | ood_exact_match_accuracy | 1 | 0.1190 ± 0.0000 | 0.5040 ± 0.0000 | -0.3850 | -76.39% | 0/1 | n/a | n/a |
| names | A_token_matched | test_loss | 1 | 2.1767 ± 0.0000 | 2.2034 ± 0.0000 | -0.0267 | -1.21% | 1/1 | n/a | n/a |
| names | A_token_matched | test_perplexity | 1 | 8.8172 ± 0.0000 | 9.0557 ± 0.0000 | -0.2385 | -2.63% | 1/1 | n/a | n/a |
| names | A_token_matched | test_next_token_accuracy | 1 | 0.3485 ± 0.0000 | 0.3377 ± 0.0000 | +0.0108 | +3.20% | 1/1 | n/a | n/a |
| names | B_compute_matched | test_loss | 1 | 2.1767 ± 0.0000 | 2.2034 ± 0.0000 | -0.0267 | -1.21% | 1/1 | n/a | n/a |
| names | B_compute_matched | test_perplexity | 1 | 8.8172 ± 0.0000 | 9.0557 ± 0.0000 | -0.2385 | -2.63% | 1/1 | n/a | n/a |
| names | B_compute_matched | test_next_token_accuracy | 1 | 0.3485 ± 0.0000 | 0.3377 ± 0.0000 | +0.0108 | +3.20% | 1/1 | n/a | n/a |
| patterns | A_token_matched | test_loss | 1 | 1.9354 ± 0.0000 | 1.8639 ± 0.0000 | +0.0715 | +3.84% | 0/1 | n/a | n/a |
| patterns | A_token_matched | test_perplexity | 1 | 6.9269 ± 0.0000 | 6.4488 ± 0.0000 | +0.4781 | +7.41% | 0/1 | n/a | n/a |
| patterns | A_token_matched | ood_loss | 1 | 2.4310 ± 0.0000 | 2.2815 ± 0.0000 | +0.1495 | +6.55% | 0/1 | n/a | n/a |
| patterns | A_token_matched | ood_perplexity | 1 | 11.3699 ± 0.0000 | 9.7915 ± 0.0000 | +1.5784 | +16.12% | 0/1 | n/a | n/a |
| patterns | A_token_matched | test_next_token_accuracy | 1 | 0.3920 ± 0.0000 | 0.3763 ± 0.0000 | +0.0157 | +4.17% | 1/1 | n/a | n/a |
| patterns | A_token_matched | test_exact_match_accuracy | 1 | 0.0250 ± 0.0000 | 0.0265 ± 0.0000 | -0.0015 | -5.66% | 0/1 | n/a | n/a |
| patterns | A_token_matched | ood_exact_match_accuracy | 1 | 0.0200 ± 0.0000 | 0.0160 ± 0.0000 | +0.0040 | +25.00% | 1/1 | n/a | n/a |
| patterns | B_compute_matched | test_loss | 1 | 1.9354 ± 0.0000 | 1.8596 ± 0.0000 | +0.0758 | +4.08% | 0/1 | n/a | n/a |
| patterns | B_compute_matched | test_perplexity | 1 | 6.9269 ± 0.0000 | 6.4212 ± 0.0000 | +0.5057 | +7.87% | 0/1 | n/a | n/a |
| patterns | B_compute_matched | ood_loss | 1 | 2.4310 ± 0.0000 | 2.2805 ± 0.0000 | +0.1505 | +6.60% | 0/1 | n/a | n/a |
| patterns | B_compute_matched | ood_perplexity | 1 | 11.3699 ± 0.0000 | 9.7815 ± 0.0000 | +1.5884 | +16.24% | 0/1 | n/a | n/a |
| patterns | B_compute_matched | test_next_token_accuracy | 1 | 0.3920 ± 0.0000 | 0.3777 ± 0.0000 | +0.0143 | +3.79% | 1/1 | n/a | n/a |
| patterns | B_compute_matched | test_exact_match_accuracy | 1 | 0.0250 ± 0.0000 | 0.0265 ± 0.0000 | -0.0015 | -5.66% | 0/1 | n/a | n/a |
| patterns | B_compute_matched | ood_exact_match_accuracy | 1 | 0.0200 ± 0.0000 | 0.0160 ± 0.0000 | +0.0040 | +25.00% | 1/1 | n/a | n/a |
| sequences | A_token_matched | test_loss | 1 | 3.3036 ± 0.0000 | 3.2638 ± 0.0000 | +0.0398 | +1.22% | 0/1 | n/a | n/a |
| sequences | A_token_matched | test_perplexity | 1 | 27.2107 ± 0.0000 | 26.1486 ± 0.0000 | +1.0621 | +4.06% | 0/1 | n/a | n/a |
| sequences | A_token_matched | ood_loss | 1 | 4.0990 ± 0.0000 | 4.1186 ± 0.0000 | -0.0196 | -0.48% | 1/1 | n/a | n/a |
| sequences | A_token_matched | ood_perplexity | 1 | 60.2790 ± 0.0000 | 61.4739 ± 0.0000 | -1.1950 | -1.94% | 1/1 | n/a | n/a |
| sequences | A_token_matched | test_next_token_accuracy | 1 | 0.1737 ± 0.0000 | 0.1767 ± 0.0000 | -0.0030 | -1.72% | 0/1 | n/a | n/a |
| sequences | A_token_matched | test_exact_match_accuracy | 1 | 0.0095 ± 0.0000 | 0.0075 ± 0.0000 | +0.0020 | +26.67% | 1/1 | n/a | n/a |
| sequences | A_token_matched | ood_exact_match_accuracy | 1 | 0.0020 ± 0.0000 | 0.0030 ± 0.0000 | -0.0010 | -33.33% | 0/1 | n/a | n/a |
| sequences | B_compute_matched | test_loss | 1 | 3.3036 ± 0.0000 | 3.2609 ± 0.0000 | +0.0427 | +1.31% | 0/1 | n/a | n/a |
| sequences | B_compute_matched | test_perplexity | 1 | 27.2107 ± 0.0000 | 26.0742 ± 0.0000 | +1.1365 | +4.36% | 0/1 | n/a | n/a |
| sequences | B_compute_matched | ood_loss | 1 | 4.0990 ± 0.0000 | 4.1229 ± 0.0000 | -0.0239 | -0.58% | 1/1 | n/a | n/a |
| sequences | B_compute_matched | ood_perplexity | 1 | 60.2790 ± 0.0000 | 61.7396 ± 0.0000 | -1.4606 | -2.37% | 1/1 | n/a | n/a |
| sequences | B_compute_matched | test_next_token_accuracy | 1 | 0.1737 ± 0.0000 | 0.1770 ± 0.0000 | -0.0034 | -1.90% | 0/1 | n/a | n/a |
| sequences | B_compute_matched | test_exact_match_accuracy | 1 | 0.0095 ± 0.0000 | 0.0075 ± 0.0000 | +0.0020 | +26.67% | 1/1 | n/a | n/a |
| sequences | B_compute_matched | ood_exact_match_accuracy | 1 | 0.0020 ± 0.0000 | 0.0030 ± 0.0000 | -0.0010 | -33.33% | 0/1 | n/a | n/a |
| shakespeare | A_token_matched | test_loss | 5 | 2.7214 ± 0.0081 | 2.8825 ± 0.0231 | -0.1611 | -5.59% | 5/5 | 0.0003 | 0.0625 |
| shakespeare | A_token_matched | test_perplexity | 5 | 15.2022 ± 0.1229 | 17.8631 ± 0.4150 | -2.6609 | -14.90% | 5/5 | 0.0004 | 0.0625 |
| shakespeare | A_token_matched | test_next_token_accuracy | 5 | 0.2468 ± 0.0032 | 0.2228 ± 0.0170 | +0.0240 | +10.77% | 5/5 | 0.0274 | 0.0625 |
| shakespeare | B_compute_matched | test_loss | 5 | 2.7214 ± 0.0081 | 2.8777 ± 0.0237 | -0.1563 | -5.43% | 5/5 | 0.0004 | 0.0625 |
| shakespeare | B_compute_matched | test_perplexity | 5 | 15.2022 ± 0.1229 | 17.7780 ± 0.4231 | -2.5759 | -14.49% | 5/5 | 0.0004 | 0.0625 |
| shakespeare | B_compute_matched | test_next_token_accuracy | 5 | 0.2468 ± 0.0032 | 0.2237 ± 0.0175 | +0.0231 | +10.33% | 5/5 | 0.0350 | 0.0625 |
| tinystories | A_token_matched | test_loss | 1 | 2.5500 ± 0.0000 | 2.4813 ± 0.0000 | +0.0688 | +2.77% | 0/1 | n/a | n/a |
| tinystories | A_token_matched | test_perplexity | 1 | 12.8076 ± 0.0000 | 11.9564 ± 0.0000 | +0.8512 | +7.12% | 0/1 | n/a | n/a |
| tinystories | A_token_matched | test_next_token_accuracy | 1 | 0.3019 ± 0.0000 | 0.3150 ± 0.0000 | -0.0131 | -4.16% | 0/1 | n/a | n/a |
| tinystories | B_compute_matched | test_loss | 1 | 2.5500 ± 0.0000 | 2.4826 ± 0.0000 | +0.0675 | +2.72% | 0/1 | n/a | n/a |
| tinystories | B_compute_matched | test_perplexity | 1 | 12.8076 ± 0.0000 | 11.9721 ± 0.0000 | +0.8355 | +6.98% | 0/1 | n/a | n/a |
| tinystories | B_compute_matched | test_next_token_accuracy | 1 | 0.3019 ± 0.0000 | 0.3152 ± 0.0000 | -0.0133 | -4.21% | 0/1 | n/a | n/a |

## Per-seed test values (primary protocol, test perplexity / exact match)


### arithmetic — test_perplexity

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 7.7123 | 6.4486 | +1.2637 |

### arithmetic — test_exact_match_accuracy

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 0.0018 | 0.0046 | -0.0028 |

### logic — test_perplexity

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 1.4149 | 1.4429 | -0.0280 |

### logic — test_exact_match_accuracy

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 0.5390 | 0.4950 | +0.0440 |

### names — test_perplexity

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 8.8172 | 9.0557 | -0.2385 |

### patterns — test_perplexity

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 6.9269 | 6.4488 | +0.4781 |

### patterns — test_exact_match_accuracy

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 0.0250 | 0.0265 | -0.0015 |

### sequences — test_perplexity

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 27.2107 | 26.1486 | +1.0621 |

### sequences — test_exact_match_accuracy

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 0.0095 | 0.0075 | +0.0020 |

### shakespeare — test_perplexity

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 15.1892 | 17.6315 | -2.4423 |
| 123 | 15.0299 | 18.4651 | -3.4352 |
| 456 | 15.1574 | 18.1182 | -2.9608 |
| 789 | 15.2844 | 17.6283 | -2.3440 |
| 2026 | 15.3499 | 17.4723 | -2.1224 |

### tinystories — test_perplexity

| Seed | ULTRON | Baseline | Difference |
|---:|---:|---:|---:|
| 42 | 12.8076 | 11.9564 | +0.8512 |
