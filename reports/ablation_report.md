# ULTRON-CDFN Ablation Study Report

Dataset: `shakespeare`, seed: 42, profile: quick, vocab: 69.

All values were produced by actual training and evaluation runs.  Disabled modules are not instantiated (conditional module construction), so inactive pathway parameters are never counted.


## Architecture variants

| Variant | Description | Flags | Natural params | Matched params | Matched hidden P/Q/R/C |
|---|---|---|---:|---:|---|
| A0 | Complete ULTRON-CDFN | `{}` | 10,135 | 10,038 | 58/24/11/8 |
| A1 | Disable independent pathway | `{'use_secondary': False}` | 8,623 | 10,010 | 58/24/12/27 |
| A2 | Disable refinement pathway | `{'use_refinement': False}` | 8,755 | 9,980 | 58/24/12/33 |
| A3 | Disable correction pathway | `{'use_correction': False}` | 9,527 | 10,012 | 58/24/17/8 |
| A4 | Fixed gate (0.5) replacing adaptive gate | `{'gate_mode': 'fixed', 'gate_fixed': 0.5}` | 10,062 | 9,989 | 58/24/12/7 |
| A5 | Disable secondary subsystem | `{'use_secondary': False, 'use_refinement': False, 'use_correction': False, 'gate_mode': 'off'}` | 7,066 | 9,957 | 117/24/12/8 |
| A6 | Fixed-width primary FFN (24) with adaptive gate | `{'primary_ffn_hidden': 24}` | 8,469 | 9,997 | 24/24/27/9 |

## Results (parameter-matched capacity)

| Variant | Description | Params | Val loss | Val PPL | Test loss | Test PPL | Test next-token acc | Gate mean ± std | Gate status | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---|---|---:|
| A0 | Complete ULTRON-CDFN | 10,038 | 2.7066 | 14.98 | 2.7206 | 15.19 | 0.2462 | 0.9741 ± 0.0379 | ok | 6.6 |
| A1 | Disable independent pathway | 10,010 | 2.7784 | 16.09 | 2.8017 | 16.47 | 0.2387 | 0.9799 ± 0.0255 | ok | 7.4 |
| A2 | Disable refinement pathway | 9,980 | 2.7732 | 16.01 | 2.7763 | 16.06 | 0.2348 | 0.9190 ± 0.1036 | ok | 5.5 |
| A3 | Disable correction pathway | 10,012 | 2.7387 | 15.47 | 2.7519 | 15.67 | 0.2443 | 0.9668 ± 0.0333 | ok | 6.2 |
| A4 | Fixed gate (0.5) replacing adaptive gate | 9,989 | 2.7019 | 14.91 | 2.7050 | 14.95 | 0.2558 | n/a | inactive | 7.6 |
| A5 | Disable secondary subsystem | 9,957 | 2.7212 | 15.20 | 2.7297 | 15.33 | 0.2482 | n/a | inactive | 7.6 |
| A6 | Fixed-width primary FFN (24) with adaptive gate | 9,997 | 2.7490 | 15.63 | 2.7667 | 15.91 | 0.2419 | 0.9972 ± 0.0049 | ok | 7.5 |

## Results (natural capacity, flags only — no hidden re-tuning)

| Variant | Description | Params | Val loss | Val PPL | Test loss | Test PPL | Test next-token acc | Time (s) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| A0 | Complete ULTRON-CDFN | 10,135 | 2.7221 | 15.21 | 2.7377 | 15.45 | 0.2459 | 7.4 |
| A1 | Disable independent pathway | 8,623 | 2.7709 | 15.97 | 2.7740 | 16.02 | 0.2423 | 6.6 |
| A2 | Disable refinement pathway | 8,755 | 2.8020 | 16.48 | 2.8260 | 16.88 | 0.2320 | 6.1 |
| A3 | Disable correction pathway | 9,527 | 2.6803 | 14.59 | 2.6931 | 14.78 | 0.2510 | 6.0 |
| A4 | Fixed gate (0.5) replacing adaptive gate | 10,062 | 2.7572 | 15.76 | 2.7651 | 15.88 | 0.2462 | 6.7 |
| A5 | Disable secondary subsystem | 7,066 | 2.8332 | 17.00 | 2.8507 | 17.30 | 0.2332 | 5.4 |
| A6 | Fixed-width primary FFN (24) with adaptive gate | 8,469 | 2.7439 | 15.55 | 2.7510 | 15.66 | 0.2403 | 7.1 |

**Interpretation note:** The two tables answer different questions.  The parameter-matched table isolates architectural contribution at fixed ~10k capacity (with remaining widths widened to compensate for removed parameters).  The natural table shows what happens when a pathway is simply removed without reallocating capacity; lower performance there reflects both the missing computation and reduced parameter count.

