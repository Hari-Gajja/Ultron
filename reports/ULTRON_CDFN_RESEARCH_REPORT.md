# ULTRON-CDFN Nano v0.1 — Research Report

*Generated from actual experiment artifacts on 2026-12-19 16:56:47 IST. Every number, chart, table and example in this report is loaded from executed project result files; missing or unexecuted items are explicitly marked unavailable.*


## 0. Executive Summary

**ULTRON-CDFN Nano v0.1** is a from-scratch PyTorch causal language model with an explicitly parameter-counted Cognitive Dual-Path Feedback Network feed-forward subsystem. The default vocab-64 model has exactly **10,015 trainable parameters**. It was trained, evaluated, ablated and benchmarked on CPU against the official unmodified nanoGPT baseline (parameter-matched by search) and secondary LSTM/GRU/RNN baselines, using a single AdamW optimizer, a single masked next-token cross-entropy loss, identical data splits, tokenizers, context lengths, seeds, evaluation windows and threading.

- Benchmark result rows collected: **50** successful runs across datasets ['arithmetic', 'logic', 'names', 'patterns', 'sequences', 'shakespeare', 'tinystories']; protocols: ['A_token_matched', 'B_compute_matched'].

- Primary Protocol A test perplexity for **ultron**: **15.202 ± 0.123** across n=5 run(s).

- Primary Protocol A test perplexity for **nanogpt**: **17.863 ± 0.415** across n=5 run(s).

- Paired Protocol A test-perplexity difference (ULTRON − nanoGPT) over 5 shared seeds: **-2.661 ± 0.531** (ULTRON lower on 5/5 seeds, 95% bootstrap CI [-3.122, -2.275], paired t-test p = 0.0004, Wilcoxon p = 0.0625 (smallest attainable at n=5)).

- Natural-language Protocol A test perplexity, seed 42 (ULTRON vs nanoGPT; lower is better): `names` 8.817 vs 9.056 (ULTRON lower); `shakespeare` 15.189 vs 17.632 (ULTRON lower); `tinystories` 12.808 vs 11.956 (nanoGPT lower). Shakespeare's five-seed evidence is in Section 5.1; Names and TinyStories are single-seed (n=1) descriptive comparisons (Shakespeare's 5-seed mean also appears in those tables).

- Synthetic `arithmetic` (seed 42, Protocol A, n=1): test PPL 7.712 vs 6.449; test exact-match 0.18% vs 0.46%; OOD exact-match 0.00% vs 0.00%; OOD loss 3.214 vs 2.425 (ULTRON vs nanoGPT).

- Synthetic `sequences` (seed 42, Protocol A, n=1): test PPL 27.211 vs 26.149; test exact-match 0.95% vs 0.75%; OOD exact-match 0.20% vs 0.30%; OOD loss 4.099 vs 4.119 (ULTRON vs nanoGPT).

- Synthetic `logic` (seed 42, Protocol A, n=1): test PPL 1.415 vs 1.443; test exact-match 53.90% vs 49.50%; OOD exact-match 11.90% vs 50.40%; OOD loss 3.013 vs 0.367 (ULTRON vs nanoGPT).

- Synthetic `patterns` (seed 42, Protocol A, n=1): test PPL 6.927 vs 6.449; test exact-match 2.50% vs 2.65%; OOD exact-match 2.00% vs 1.60%; OOD loss 2.431 vs 2.282 (ULTRON vs nanoGPT).

- Synthetic negative findings: both models stay below 5% test exact-match on `arithmetic`, `sequences`, `patterns`; ULTRON suffers a >10-point OOD exact-match deficit vs nanoGPT on `logic`. All synthetic comparisons are single-seed (n=1) and descriptive only.

- **Not executed:** the 5,000-step multi-seed × all-dataset matrix (see Section 6 and Section 12).

- All 16 charts were generated in both PNG and SVG under `results/charts/`; chart source files and descriptions are listed in `results/charts_manifest.json`.

- Test suite (`reports/test_results.txt`, latest saved run): **83 passed, 1 warning in 8.74s**; see Section 14 for the saved output tail.


## 1. Environment and Reproducibility

| Item | Value |
|---|---|
| Date/time of report | 2026-12-19 16:56:47 IST |
| Project root | /home/dell/Desktop/ultron |
| OS / platform | Linux-7.0.0-48-generic-x86_64-with-glibc2.43 |
| Python | 3.14.6 |
| PyTorch | 2.10.0+cpu |
| CUDA available | False |
| Device used | cpu |
| Logical / physical CPUs | 8 / 6 |
| RAM total GB | 14.81 |
| nanoGPT commit | 3adf61e154c3fe3fca428ad6bc3818b27a3b8291 |
| Python package `torch` | 2.10.0+cpu |
| Python package `numpy` | 2.5.5 |
| Python package `scipy` | 1.18.1 |
| Python package `pandas` | 3.1.2 |
| Python package `matplotlib` | 3.11.2 |
| Python package `seaborn` | 0.13.2 |
| Python package `PyYAML` | 6.0.5 |
| Python package `requests` | 2.34.2 |
| Python package `tqdm` | 4.70.2 |
| Python package `datasets` | 5.2.0 |
| Python package `psutil` | 7.2.2 |
| Python package `pytest` | 9.2.0 |
| Python package `tensorboard` | 2.22.0 |

Reproduction commands (run from the project root):
```bash
python setup_project.py            # create .venv + install requirements if missing, create dirs, prepare data
.venv/bin/python main.py validate  # re-run leakage/format checks and dataset reports
.venv/bin/python -m pytest -v      # full test suite
.venv/bin/python run_all.py --profile quick                 # full quick pipeline + charts + report
.venv/bin/python run_all.py --profile research --base-profile quick  # 5-seed primary comparison
# or step-by-step:
.venv/bin/python main.py setup
.venv/bin/python main.py train --profile quick --dataset shakespeare --model ultron --seed 42
.venv/bin/python main.py eval --checkpoint checkpoints/<run>_best.pt --dataset shakespeare
.venv/bin/python main.py compare --dataset shakespeare --seeds 42,123,456,789,2026 --profile research
.venv/bin/python main.py ablate --profile quick --seed 42
.venv/bin/python main.py efficiency
.venv/bin/python main.py analyze
.venv/bin/python main.py visualize
.venv/bin/python main.py report
```


## 2. Architecture and Parameter Accounting

ULTRON-CDFN Nano v0.1 is implemented from scratch in pure PyTorch (`ultron/`). It contains no `nn.Transformer`, `nn.MultiheadAttention`, fused attention kernel, Hugging Face model, or pretrained weights. Causal multi-head attention is computed with explicit Q/K/V/O projections, manual score and softmax computation, and an explicit causal mask. Only one optimizer and one next-token cross-entropy loss are used; there are no auxiliary losses.

Default configuration (vocab 64, context 64):

| Hyperparameter | Value |
|---|---|
| `vocab_size` | 64 |
| `context_length` | 64 |
| `embedding_dimension` | 24 |
| `attention_heads` | 2 |
| `head_dimension` | 12 |
| `transformer_blocks` | 1 |
| `primary_ffn_hidden` | 58 |
| `secondary_ffn_hidden` | 24 |
| `refinement_hidden` | 12 |
| `correction_hidden` | 8 |
| `dropout` | 0.0 |
| `activation` | gelu |
| `normalization` | layernorm |
| `positional_encoding` | sinusoidal |
| `weight_tying` | True |
| `linear_bias` | True |
| `output_projection_bias` | False |
| `target_parameters` | 10000 |
| `parameter_tolerance` | 0.005 |

The Cognitive Dual-Path Feedback Network (CDFN) block computes, for hidden state `H` after causal attention and residual addition:

```text
h = LayerNorm(H)
P = PrimaryFFN(h)
Q = IndependentFeatureNet(h)          [disabled in A1/A5]
R = RefinementNet([h, P, Q])          [disabled in A2/A5]
C = CorrectionNet([P, R])             [disabled in A3/A5]
G = sigmoid(Wg [h, P, Q] + bg)        [adaptive; fixed 0.5 in A4; absent in A5]
Y = H + P + G * (Q + R + C)
```

Disabled modules are conditionally not instantiated, so inactive pathway parameters are never counted. In ablations the active-input dimensions shrink accordingly (e.g. gate input excludes Q when A1 disables it).


**Initialization.** Token embeddings are initialized `N(0, 0.2²)`; hidden Linear weights use Xavier-normal; residual output projections (`attention.o_proj` and CDFN `fc2` layers) are scaled by `1/sqrt(2)`; biases start at zero and LayerNorm weights/biases at ones/zero (`ultron/initialization.py`, configured by `embedding_init_std`, `linear_init`, `residual_projection_scale`). Earlier diagnostics with an all-`0.02` scheme plus unit-scale fixed sinusoidal PE stalled near the unigram entropy floor on CPU budgets; that diagnosed optimization issue was fixed before generating every artifact in this report, and all ULTRON variants/ablations use the same initialization. Official nanoGPT keeps its upstream initialization; no separate initialization ablation was run.

Canonical model exact trainable parameter count: **10,015** (target 10,000; +0.150%).

| Component | Parameters | Share |
|---|---|---|
| Token embeddings (tied output projection) | 1,536 | 15.34% |
| Attention projections (Q, K, V, O) | 2,400 | 23.96% |
| LayerNorm modules | 144 | 1.44% |
| Primary FFN | 2,866 | 28.62% |
| Independent feature network (Q) | 1,200 | 11.98% |
| Refinement network (R) | 1,188 | 11.86% |
| Correction network (C) | 608 | 6.07% |
| Adaptive gate (G) | 73 | 0.73% |
| **Total** | **10,015** | **100.00%** |

![Parameter allocation](../results/charts/14_parameter_allocation.png)


## 3. Datasets, Tokenizers and Leakage Validation

| Dataset | Train | Validation | Test | OOD | Vocab | Max unknown rate | Leakage checks |
|---|---|---|---|---|---|---|---|
| shakespeare | 1,003,854 chars | 55,769 chars | 55,771 chars | no separate OOD | 69 | 0.000000% | pass |
| names | 23,595 | 2,949 | 2,950 | no separate OOD | 30 | 0.000000% | pass |
| tinystories | 10,000 | 1,000 | 1,000 | no separate OOD | 94 | 0.000379% | pass |
| arithmetic | 40,000 | 5,000 | 5,000 | OOD=2,000 | 19 | 0.000000% | pass |
| sequences | 16,000 | 2,000 | 2,000 | OOD=2,000 | 42 | 0.000000% | pass |
| logic | 8,000 | 1,000 | 1,000 | OOD=1,000 | 17 | 0.000000% | pass |
| patterns | 16,000 | 2,000 | 2,000 | OOD=1,000 | 42 | 0.000000% | pass |

Counts are actual samples/records (Shakespeare is split into contiguous character documents; its character counts are in `reports/dataset_report.md`). Splits: Shakespeare contiguous 90/5/5 character slices; Names deduplicated/lowercased then deterministic shuffled 80/10/10; TinyStories bounded HF streaming (train 10,000 / validation 1,000 / test 1,000 unique stories, bounded by design from the official splits); synthetic datasets deterministic 80/10/10 with grouped commutative arithmetic operands and an extra held-out OOD split. All cross-split overlap checks passed after OOD filtering.

Tokenizers are deterministic character tokenizers built **from the training split only** (special IDs 0..3: `<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`; all characters are sorted by code point). If a dataset's native alphabet exceeds the 64-token default budget, all training characters are retained and integer hidden widths are auto-tuned to keep ~10k trainable parameters; no characters are silently dropped. Unknown-character (`<UNK>`) rate is **0 on every other split**; the only non-zero rate is `tinystories`/validation: 3 of 791,515 characters (3.79e-06).

| Dataset | Kind/Source type | Source | License/note |
|---|---|---|---|
| shakespeare | text | https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt | Public domain (works of William Shakespeare); source repository karpathy/char-rnn |
| names | text | https://raw.githubusercontent.com/karpathy/makemore/master/names.txt | Public repository karpathy/makemore (see source repository) |
| tinystories | huggingface_stream | roneneldan/TinyStories | See Hugging Face dataset card for roneneldan/TinyStories |
| arithmetic | synthetic | locally generated deterministic synthetic generator | project-generated; see source |
| sequences | synthetic | locally generated deterministic synthetic generator | project-generated; see source |
| logic | synthetic | locally generated deterministic synthetic generator | project-generated; see source |
| patterns | synthetic | locally generated deterministic synthetic generator | project-generated; see source |

![Dataset splits](../results/charts/01_dataset_splits.png)

![Tokenizer vocabularies](../results/charts/02_tokenizer_vocab.png)

Raw-source download manifest checksums (first 16 hex chars of SHA-256; full values in `datasets/manifests/download_manifest.json`):

| Source | Bytes | SHA-256 prefix | License/source note |
|---|---|---|---|
| shakespeare | 1,115,394 | 86c4e6aa9db7c042 | Public domain Shakespeare text; source repository karpathy/char-rnn |
| names | 228,145 | 0a30b5557f192f32 | Public repository karpathy/makemore (see repository for license) |
| tinystories/train | 8,951,669 | f9dda20064caf907 | cdla-sharing-1.0 |
| tinystories/validation | 815,167 | 2af901769ab543c0 | cdla-sharing-1.0 |
| tinystories/test | 823,806 | 238c646aed23c6fa | cdla-sharing-1.0 |


## 4. Baselines and Parameter Matching

The primary baseline is the official unmodified nanoGPT `GPT` implementation cloned from `https://github.com/karpathy/nanoGPT` into `external/nanoGPT` (MIT license). The repository commit is `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`. `NanoGPTAdapter` only forwards token IDs and extracts full logits (by passing dummy targets, ignoring nanoGPT's internal loss); the shared masked cross-entropy loss and optimizer protocol are used for all models. Secondary baselines are standard LSTM, GRU and vanilla RNN language models (`benchmarks/recurrent_baselines.py`).

| Dataset/vocab key | Vocab | ULTRON exact (dev.) | nanoGPT nearest (dev.) | LSTM nearest (dev.) | GRU nearest (dev.) | RNN nearest (dev.) |
|---|---|---|---|---|---|---|
| default_vocab_64 | 64 | 10,015 (+0.15%) | L1 D24 b=0: 10,056 (+0.56%) | 10,016 (+0.16%) | 10,000 (+0.00%) | 10,016 (+0.16%) |
| names | 30 | 9,975 (-0.25%) | L2 D18 b=1: 9,972 (-0.28%) | 10,062 (+0.62%) | 10,002 (+0.02%) | 9,966 (-0.34%) |
| shakespeare | 69 | 10,038 (+0.38%) | L4 D13 b=0: 9,958 (-0.42%) | 9,979 (-0.21%) | 9,993 (-0.07%) | 9,993 (-0.07%) |
| tinystories | 94 | 10,007 (+0.07%) | L1 D23 b=0: 10,051 (+0.51%) | 9,998 (-0.02%) | 10,006 (+0.06%) | 9,986 (-0.14%) |
| arithmetic | 19 | 10,002 (+0.02%) | L3 D15 b=1: 9,960 (-0.40%) | 10,005 (+0.05%) | 10,029 (+0.29%) | 9,991 (-0.09%) |
| sequences | 42 | 9,972 (-0.28%) | L1 D24 b=1: 9,816 (-1.84%) | 10,002 (+0.02%) | 10,002 (+0.02%) | 9,990 (-0.10%) |
| logic | 17 | 9,954 (-0.46%) | L3 D15 b=1: 9,930 (-0.70%) | 10,019 (+0.19%) | 10,003 (+0.03%) | 10,013 (+0.13%) |

ULTRON auto-tuning adjusts integer hidden dimensions only when the default configuration is outside ±0.5% of 10,000, picking the nearest configuration at minimum L1 hidden-dimension change; all vocabulary-specific ULTRON configurations verified within ±0.5%, and all recurrent nearest matches landed within ±1%. nanoGPT counts include learned positional embeddings and tied token embeddings. **Honesty note:** the configured ±1% tolerance is **not achievable on the declared search grid for 1 vocabulary key(s): `sequences` (vocab 42: 9,816, -1.84%) (`patterns` shares the vocab-42 entry with `sequences`), so the exact nearest configuration is reported rather than hiding the mismatch, dropping characters, or relaxing the grid. Exact nearest counts and deviations are listed above.

Full per-configuration tuning records are in `results/parameter_matching.json` and `reports/parameter_accounting.md`.


## 5. Controlled Benchmark Results

**Protocol A (token-matched):** every model sees the same number of optimizer steps, batch size, context length, data ordering rule and random seed, so tokens seen and total training tokens are matched. **Protocol B (compute-matched):** estimated training FLOPs `6 × trainable_parameters × tokens_seen` of each baseline are matched to ULTRON's Protocol A budget by scaling its completed step count; ULTRON's Protocol B row reuses its Protocol A run (ratio 1.0). Both protocols use the same fixed evaluation windows/batches, shared masked cross-entropy and AdamW optimizer configuration.


### 5.1 Primary comparison: Shakespeare

![Training curves](../results/charts/03_training_curves.png)

![Validation perplexity by seed](../results/charts/04_validation_ppl_by_seed.png)


#### Protocol A — token-matched

| Model | n seeds | Params (mean) | Steps range | Val PPL mean ± std | Test PPL mean ± std | Test loss mean ± std | Test bits/token | Test next-token acc |
|---|---|---|---|---|---|---|---|---|
| ultron | 5 | 10038 | 500–500 | 15.062 ± 0.078 | 15.202 ± 0.123 | 2.7214 ± 0.0081 | 3.9262 ± 0.0117 | 0.2468 ± 0.0032 |
| nanogpt | 5 | 9958 | 500–500 | 17.779 ± 0.390 | 17.863 ± 0.415 | 2.8825 ± 0.0231 | 4.1586 ± 0.0333 | 0.2228 ± 0.0170 |
| lstm | 1 | 9979 | 500–500 | 23.036 ± 0.000 | 23.368 ± 0.000 | 3.1514 ± 0.0000 | 4.5464 ± 0.0000 | 0.1559 ± 0.0000 |
| gru | 1 | 9993 | 500–500 | 21.100 ± 0.000 | 21.256 ± 0.000 | 3.0566 ± 0.0000 | 4.4098 ± 0.0000 | 0.1823 ± 0.0000 |
| rnn | 1 | 9993 | 500–500 | 19.313 ± 0.000 | 19.434 ± 0.000 | 2.9670 ± 0.0000 | 4.2805 ± 0.0000 | 0.1918 ± 0.0000 |


#### Protocol B — compute-matched

| Model | n seeds | Params (mean) | Steps range | Val PPL mean ± std | Test PPL mean ± std | Test loss mean ± std | Test bits/token | Test next-token acc |
|---|---|---|---|---|---|---|---|---|
| ultron | 5 | 10038 | 500–500 | 15.062 ± 0.078 | 15.202 ± 0.123 | 2.7214 ± 0.0081 | 3.9262 ± 0.0117 | 0.2468 ± 0.0032 |
| nanogpt | 5 | 9958 | 504–504 | 17.698 ± 0.397 | 17.778 ± 0.423 | 2.8777 ± 0.0237 | 4.1517 ± 0.0341 | 0.2237 ± 0.0175 |
| lstm | 1 | 9979 | 503–503 | 22.991 ± 0.000 | 23.322 ± 0.000 | 3.1494 ± 0.0000 | 4.5436 ± 0.0000 | 0.1559 ± 0.0000 |
| gru | 1 | 9993 | 502–502 | 21.068 ± 0.000 | 21.221 ± 0.000 | 3.0550 ± 0.0000 | 4.4074 ± 0.0000 | 0.1819 ± 0.0000 |
| rnn | 1 | 9993 | 502–502 | 19.296 ± 0.000 | 19.417 ± 0.000 | 2.9662 ± 0.0000 | 4.2793 ± 0.0000 | 0.1920 ± 0.0000 |

![Test perplexity primary](../results/charts/05_test_perplexity_primary.png)

![Protocol A vs B](../results/charts/06_protocol_token_vs_compute_matched.png)


#### Per-seed values (Protocol A, ULTRON vs nanoGPT)

| Seed | Steps | ULTRON test PPL | nanoGPT test PPL | Δ PPL (ULTRON − nano) | ULTRON acc | nanoGPT acc |
|---|---|---|---|---|---|---|
| 42 | 500 | 15.189 | 17.632 | -2.442 | 0.2462 | 0.2390 |
| 123 | 500 | 15.030 | 18.465 | -3.435 | 0.2462 | 0.2028 |
| 456 | 500 | 15.157 | 18.118 | -2.961 | 0.2460 | 0.2085 |
| 789 | 500 | 15.284 | 17.628 | -2.344 | 0.2522 | 0.2400 |
| 2026 | 500 | 15.350 | 17.472 | -2.122 | 0.2434 | 0.2239 |

**Protocol B compute-budget audit (ULTRON and nanoGPT, all available seeds):**

| Seed | Model | Steps | Estimated FLOPs (6·N·T) | Ratio to ULTRON A budget | Test PPL |
|---|---|---|---|---|---|
| 42 | ultron | 500 | 6.167e+10 | 1.0000 | 15.189 |
| 123 | ultron | 500 | 6.167e+10 | 1.0000 | 15.030 |
| 456 | ultron | 500 | 6.167e+10 | 1.0000 | 15.157 |
| 789 | ultron | 500 | 6.167e+10 | 1.0000 | 15.284 |
| 2026 | ultron | 500 | 6.167e+10 | 1.0000 | 15.350 |
| 42 | nanogpt | 504 | 6.167e+10 | 1.0000 | 17.548 |
| 123 | nanogpt | 504 | 6.167e+10 | 1.0000 | 18.396 |
| 456 | nanogpt | 504 | 6.167e+10 | 1.0000 | 18.029 |
| 789 | nanogpt | 504 | 6.167e+10 | 1.0000 | 17.545 |
| 2026 | nanogpt | 504 | 6.167e+10 | 1.0000 | 17.373 |


### 5.2 Natural-language and synthetic dataset matrix

Rows below use seed 42, Protocol A, quick profile (500 optimizer steps at batch 32 unless noted) for a controlled cross-dataset comparison. For the multi-seed Shakespeare dataset, seed 42 is selected here to match the single-seed other datasets; full multi-seed Shakespeare results are above.

| Dataset | Model | Params | Steps | Val PPL | Test PPL | Test loss | Next-tok acc | Exact-match test | Exact-match OOD |
|---|---|---|---|---|---|---|---|---|---|
| names | ultron | 9,975 | 500 | 8.837 | 8.817 | 2.1767 | 0.3485 | n/a | n/a |
| names | nanogpt | 9,972 | 500 | 9.096 | 9.056 | 2.2034 | 0.3377 | n/a | n/a |
| shakespeare | ultron | 10,038 | 500 | 14.979 | 15.189 | 2.7206 | 0.2462 | n/a | n/a |
| shakespeare | nanogpt | 9,958 | 500 | 17.556 | 17.632 | 2.8697 | 0.2390 | n/a | n/a |
| tinystories | ultron | 10,007 | 500 | 12.870 | 12.808 | 2.5500 | 0.3019 | n/a | n/a |
| tinystories | nanogpt | 10,051 | 500 | 12.023 | 11.956 | 2.4813 | 0.3150 | n/a | n/a |
| arithmetic | ultron | 10,002 | 500 | 7.875 | 7.712 | 2.0428 | 0.3110 | 0.0018 | 0.0000 |
| arithmetic | nanogpt | 9,960 | 500 | 6.286 | 6.449 | 1.8639 | 0.3277 | 0.0046 | 0.0000 |
| sequences | ultron | 9,972 | 500 | 27.900 | 27.211 | 3.3036 | 0.1737 | 0.0095 | 0.0020 |
| sequences | nanogpt | 9,816 | 500 | 26.846 | 26.149 | 3.2638 | 0.1767 | 0.0075 | 0.0030 |
| logic | ultron | 9,954 | 500 | 1.418 | 1.415 | 0.3471 | 0.7695 | 0.5390 | 0.1190 |
| logic | nanogpt | 9,930 | 500 | 1.443 | 1.443 | 0.3667 | 0.7475 | 0.4950 | 0.5040 |
| patterns | ultron | 9,972 | 500 | 6.858 | 6.927 | 1.9354 | 0.3920 | 0.0250 | 0.0200 |
| patterns | nanogpt | 9,816 | 500 | 6.366 | 6.449 | 1.8639 | 0.3763 | 0.0265 | 0.0160 |

![Natural datasets](../results/charts/07_natural_datasets_comparison.png)

![Synthetic accuracy](../results/charts/08_synthetic_task_accuracy.png)

![OOD generalization gap](../results/charts/09_ood_generalization_gap.png)


### 5.3 Synthetic per-task exact-match breakdown (seed 42, test split)

| Dataset | Model | Per-task exact-match accuracy | Overall | Samples evaluated |
|---|---|---|---|---|
| arithmetic | ultron | addition: 0.1% (n=1509), division: 0.8% (n=388), multiplication: 0.0% (n=1523), subtraction: 0.3% (n=1580) | 0.0018 | 5,000 |
| arithmetic | nanogpt | addition: 0.4% (n=1509), division: 3.1% (n=388), multiplication: 0.0% (n=1523), subtraction: 0.3% (n=1580) | 0.0046 | 5,000 |
| sequences | ultron | alternating: 0.0% (n=493), copy: 0.0% (n=476), position: 3.7% (n=519), reverse: 0.0% (n=512) | 0.0095 | 2,000 |
| sequences | nanogpt | alternating: 0.0% (n=493), copy: 0.0% (n=476), position: 2.9% (n=519), reverse: 0.0% (n=512) | 0.0075 | 2,000 |
| logic | ultron | logic: 53.9% (n=1000) | 0.5390 | 1,000 |
| logic | nanogpt | logic: 49.5% (n=1000) | 0.4950 | 1,000 |
| patterns | ultron | alphabetical_progression: 3.3% (n=30), alternating_two_streams: 0.9% (n=747), arithmetic_progression: 0.9% (n=564), fibonacci_like: 0.0% (n=383), geometric_progression: 0.0% (n=16), repeating_sequence: 14.2% (n=260) | 0.0250 | 2,000 |
| patterns | nanogpt | alphabetical_progression: 0.0% (n=30), alternating_two_streams: 1.7% (n=747), arithmetic_progression: 0.7% (n=564), fibonacci_like: 0.0% (n=383), geometric_progression: 0.0% (n=16), repeating_sequence: 13.8% (n=260) | 0.0265 | 2,000 |


## 6. Standard 5,000-Step Budget Verification (if executed)

No completed 5,000-step standard-profile run was found in `results/training/`. The multi-seed results use the quick/research budget (500 optimizer steps); the default `standard` profile (`max_steps: 5000`) is implemented and reproducible via `python main.py train --profile standard`.


## 7. Ablation Study (A0–A6)

Dataset: `shakespeare`, seed: 42, profile: `quick`, vocab: 69. Each variant is evaluated in two capacity regimes. **Parameter-matched:** ablation flags are applied, then active integer hidden widths are auto-tuned to land within ±0.5% of 10,000 parameters (for A6 the primary FFN width is fixed at 24 and the other active widths absorb the adjustment). **Natural:** only the flags are applied with default hidden widths; disabled modules are not instantiated, so their parameters vanish and total capacity drops. The matched table isolates architectural contribution; the natural table shows the effect of simply removing a pathway.

| Variant | Description | Flags | Matched hidden P/Q/R/C | Natural params | Matched params |
|---|---|---|---|---|---|
| A0 | Complete ULTRON-CDFN | `{}` | 58/24/11/8 | 10,135 | 10,038 |
| A1 | Disable independent pathway | `{'use_secondary': False}` | 58/24/12/27 | 8,623 | 10,010 |
| A2 | Disable refinement pathway | `{'use_refinement': False}` | 58/24/12/33 | 8,755 | 9,980 |
| A3 | Disable correction pathway | `{'use_correction': False}` | 58/24/17/8 | 9,527 | 10,012 |
| A4 | Fixed gate (0.5) replacing adaptive gate | `{'gate_mode': 'fixed', 'gate_fixed': 0.5}` | 58/24/12/7 | 10,062 | 9,989 |
| A5 | Disable secondary subsystem | `{'use_secondary': False, 'use_refinement': False, 'use_correction': False, 'gate_mode': 'off'}` | 117/24/12/8 | 7,066 | 9,957 |
| A6 | Fixed-width primary FFN (24) with adaptive gate | `{'primary_ffn_hidden': 24}` | 24/24/27/9 | 8,469 | 9,997 |


### Ablations — Parameter-matched (~10k)

| Variant | Description | Params | P/Q/R/C widths | Val loss | Val PPL | Test loss | Test PPL | Test next-tok acc | Gate (mean ± std / status) | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Complete ULTRON-CDFN | 10,038 | 58/24/11/8 | 2.7066 | 14.979 | 2.7206 | 15.189 | 0.2462 | 0.9741 ± 0.0379 | 6.6 |
| A1 | Disable independent pathway | 10,010 | 58/24/12/27 | 2.7784 | 16.093 | 2.8017 | 16.472 | 0.2387 | 0.9799 ± 0.0255 | 7.4 |
| A2 | Disable refinement pathway | 9,980 | 58/24/12/33 | 2.7732 | 16.009 | 2.7763 | 16.060 | 0.2348 | 0.9190 ± 0.1036 | 5.5 |
| A3 | Disable correction pathway | 10,012 | 58/24/17/8 | 2.7387 | 15.466 | 2.7519 | 15.672 | 0.2443 | 0.9668 ± 0.0333 | 6.2 |
| A4 | Fixed gate (0.5) replacing adaptive gate | 9,989 | 58/24/12/7 | 2.7019 | 14.909 | 2.7050 | 14.954 | 0.2558 | inactive | 7.6 |
| A5 | Disable secondary subsystem | 9,957 | 117/24/12/8 | 2.7212 | 15.199 | 2.7297 | 15.328 | 0.2482 | inactive | 7.6 |
| A6 | Fixed-width primary FFN (24) with adaptive gate | 9,997 | 24/24/27/9 | 2.7490 | 15.628 | 2.7667 | 15.906 | 0.2419 | 0.9972 ± 0.0049 | 7.5 |


### Ablations — Natural capacity (flags only)

| Variant | Description | Params | P/Q/R/C widths | Val loss | Val PPL | Test loss | Test PPL | Test next-tok acc | Gate (mean ± std / status) | Time (s) |
|---|---|---|---|---|---|---|---|---|---|---|
| A0 | Complete ULTRON-CDFN | 10,135 | 58/24/12/8 | 2.7221 | 15.213 | 2.7377 | 15.451 | 0.2459 | 0.9943 ± 0.0063 | 7.4 |
| A1 | Disable independent pathway | 8,623 | 58/24/12/8 | 2.7709 | 15.974 | 2.7740 | 16.022 | 0.2423 | 0.9694 ± 0.0210 | 6.6 |
| A2 | Disable refinement pathway | 8,755 | 58/24/12/8 | 2.8020 | 16.478 | 2.8260 | 16.879 | 0.2320 | 0.9557 ± 0.0415 | 6.1 |
| A3 | Disable correction pathway | 9,527 | 58/24/12/8 | 2.6803 | 14.590 | 2.6931 | 14.777 | 0.2510 | 0.9499 ± 0.0541 | 6.0 |
| A4 | Fixed gate (0.5) replacing adaptive gate | 10,062 | 58/24/12/8 | 2.7572 | 15.756 | 2.7651 | 15.881 | 0.2462 | inactive | 6.7 |
| A5 | Disable secondary subsystem | 7,066 | 58/24/12/8 | 2.8332 | 17.000 | 2.8507 | 17.300 | 0.2332 | inactive | 5.4 |
| A6 | Fixed-width primary FFN (24) with adaptive gate | 8,469 | 24/24/12/8 | 2.7439 | 15.548 | 2.7510 | 15.659 | 0.2403 | 0.9748 ± 0.0224 | 7.1 |


**Reading the matched-capacity table (single seed, descriptive only):** relative to A0 test PPL 15.189, the changes are A1 +8.45%, A2 +5.73%, A3 +3.18%, A4 -1.55%, A5 +0.92%, A6 +4.72% (positive = worse perplexity). Removing the primary-Q / refinement / correction pathways or shrinking the primary FFN degrades matched test perplexity, while the fixed-gate A4 run is marginally lower than A0 in this one seed; with the adaptive gate nearly saturated near 1 (Section 8) and no multi-seed ablation run, this is weak evidence and no significance is claimed.

![Ablation perplexity](../results/charts/10_ablation_perplexity.png)


## 8. Gate, Gradient and Optimization Diagnostics

Primary ULTRON checkpoint (`primary_quick_A_shakespeare_ultron_seed42`) gate statistics over 2048 valid validation tokens: mean **0.9741**, std **0.0379**, min 0.5885, max 0.9990, saturation (<0.05 or >0.95) **87.65%** (<0.05: 0.00%, >0.95: 87.65%). Quantiles 5/25/50/75/95: 0.9057/0.9732/0.9864/0.9928/0.9963.

| Run | Gate mean | Gate std | Saturation fraction |
|---|---|---|---|
| primary_quick_A_shakespeare_ultron_seed42 | 0.9741 | 0.0379 | 0.8765 |
| primary_research_A_shakespeare_ultron_seed123 | 0.9295 | 0.0864 | 0.6323 |
| primary_research_A_shakespeare_ultron_seed2026 | 0.9759 | 0.0286 | 0.8760 |
| primary_research_A_shakespeare_ultron_seed42 | 0.9741 | 0.0379 | 0.8765 |
| primary_research_A_shakespeare_ultron_seed456 | 0.9066 | 0.1236 | 0.5723 |
| primary_research_A_shakespeare_ultron_seed789 | 0.9731 | 0.0250 | 0.8745 |

Gradient-flow probe (one fixed 32×64 validation batch, answer/all-position masked cross-entropy, total L2 grad norm 0.4518, probe loss 2.7286, zero-gradient parameter tensors 0/33).

| Component group | Parameters | Gradient L2 norm | Share of total L2 | Mean abs(grad) |
|---|---|---|---|---|
| Attention projections (Q, K, V, O) | 2400 | 0.3226 | 0.7141 | 0.0036 |
| Token embeddings (tied output projection) | 1656 | 0.1763 | 0.3902 | 0.0028 |
| Primary FFN | 2866 | 0.1560 | 0.3453 | 0.0020 |
| Independent feature network (Q) | 1200 | 0.1242 | 0.2749 | 0.0024 |
| Refinement network (R) | 1091 | 0.1182 | 0.2616 | 0.0022 |
| Correction network (C) | 608 | 0.0884 | 0.1957 | 0.0020 |
| LayerNorm modules | 144 | 0.0860 | 0.1903 | 0.0054 |
| Adaptive gate (G) | 73 | 0.0055 | 0.0121 | 0.0005 |

All groups receive non-zero gradients; disabled modules in ablations are not instantiated and therefore have no parameters or gradients to report.

![Gate histogram](../results/charts/11_gate_histogram.png)

![Gate by position](../results/charts/12_gate_by_position.png)

![Gradient norms by component](../results/charts/13_gradient_norms_by_component.png)


## 9. Qualitative Generated Examples (actual model outputs)

These are verbatim deterministic generations from the seed-42 quick-profile checkpoints. Prompt, decoding settings and sampling seed are recorded with every output. They are shown for qualitative inspection only; no outputs were cherry-picked or edited. Greedy decoding is deterministic, so for each checkpoint the report shows one example per distinct decoding setting (greedy, T=0.8 top-k/top-p, T=1.0 top-p); the remaining sampled outputs are stored unchanged in the evaluation JSON. At the 500-step quick budget, generations remain visibly repetitive and struggle with long-range syntax; this is a genuine negative finding at this scale, not a formatting artifact.


### ULTRON-CDFN on `shakespeare` (`primary_quick_A_shakespeare_ultron_seed42`, checkpoint step 500)

Prompt: `'ROMEO:'` — greedy, top_k=None, top_p=None, seed=1000, stop=max_new_tokens

```text
ROMEO:


AEhand the than than the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the the 
```

Prompt: `'ROMEO:'` — T=0.8, top_k=40, top_p=0.95, seed=1100, stop=max_new_tokens

```text
ROMEO:
Dord
TTir be taaroufes t t:
R:
LEhloup ag amd ce t l g y,


Ser t omecet s, ilanvend meigoul t land he be ase f s theurren sle te aas inon, mas bene terulalam,
```

Prompt: `'ROMEO:'` — T=1.0, top_k=None, top_p=0.95, seed=1200, stop=max_new_tokens

```text
ROMEO:MTanmalnol m',
MIilel mt s s etinece ly he, t siry rrlerowd, tos ouris wapsorogheng s:R:

WR d

Fartig ols
Qevawims casod hasis
he hel saan n.'ay milthstave ima
```


### ULTRON-CDFN on `names` (`primary_quick_A_names_ultron_seed42`, checkpoint step 500)

Prompt: `''` — greedy, top_k=None, top_p=None, seed=1000, stop=eos

```text
arari
```

Prompt: `''` — T=0.8, top_k=40, top_p=0.95, seed=1100, stop=eos

```text
jazon
```


### ULTRON-CDFN on `tinystories` (`primary_quick_A_tinystories_ultron_seed42`, checkpoint step 500)

Prompt: `'Once upon a time'` — greedy, top_k=None, top_p=None, seed=1000, stop=max_new_tokens

```text
Once upon a time t t the the t the the the the the the t t t t t the t the t the the the the the the the the the the the the the the t the the the the the the the the the the t
```

Prompt: `'Once upon a time'` — T=0.8, top_k=40, top_p=0.95, seed=1100, stop=max_new_tokens

```text
Once upon a time tony ar. saad s thed tet Th de be forans tt s r pirerithoai tany be ithelinly he. artacowhit d t Thehe wud u s deee higheroaed a miliinleo tohe t d t doe she t
```


### nanoGPT on `shakespeare` (`primary_quick_A_shakespeare_nanogpt_seed42`, checkpoint step 500)

Prompt: `'ROMEO:'` — greedy, top_k=None, top_p=None, seed=1000, stop=max_new_tokens

```text
ROMEO:
































































































































































```

*This output contains only whitespace (newlines). Exact Python repr of the first 200 characters:* `'\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n\n'`

Prompt: `'ROMEO:'` — T=0.8, top_k=40, top_p=0.95, seed=1100, stop=max_new_tokens

```text
ROMEO:s w d
OTirare taaro fesst tiuter chlis  ,unamd cp l let ,,
-eher ge mhothls, elannnond bigo m t lat u o bpor e  miwoleusr w rletan  be d onf cl keenr te uuneam,
```

Prompt: `'ROMEO:'` — T=1.0, top_k=None, top_p=0.95, seed=1200, stop=max_new_tokens

```text
ROMEO:'ranmklnhe mo,lr isel pt s
Zaetinecetly u.ONCLUz y rplerokd,itos ouris RU!
3
Y
Q;nif :R:

We d
qryhar tols
Q3;awimhwlasoIyussis
?
Cqy weaan n hfy
Cilt,s akt

Ga
```


### Synthetic greedy predictions (seed 42, test split)

- **arithmetic / ultron:** input `1*910=` → target `910`, prediction `10` (correct=False, task=multiplication).
- **arithmetic / nanogpt:** input `1*910=` → target `910`, prediction `111` (correct=False, task=multiplication).
- **sequences / ultron:** input `copy:obpr7=` → target `obpr7`, prediction `0` (correct=False, task=copy).
- **sequences / nanogpt:** input `copy:obpr7=` → target `obpr7`, prediction `ooo` (correct=False, task=copy).
- **logic / ultron:** input `(1 AND 1) OR (NOT 0)=` → target `1`, prediction `1` (correct=True, task=logic).
- **logic / nanogpt:** input `(1 AND 1) OR (NOT 0)=` → target `1`, prediction `1` (correct=True, task=logic).
- **patterns / ultron:** input `26,8,34,42,76,118,194=` → target `312`, prediction `1` (correct=False, task=fibonacci_like).
- **patterns / nanogpt:** input `26,8,34,42,76,118,194=` → target `312`, prediction `11` (correct=False, task=fibonacci_like).


## 10. Statistical Analysis

Paired analysis of `ultron` vs `nanogpt` across common seeds. Differences are `ULTRON − baseline`; negative is better for loss/perplexity, positive for accuracy. With n=1 no inferential statistics are computed or fabricated; with n≥2 a paired t-test is reported, 95% bootstrap CIs are reported when n≥4, and with n≥5 Wilcoxon signed-rank is also computed.

| Dataset | Metric | n | ULTRON mean ± std | Baseline mean ± std | Mean diff | 95% CI | ULTRON wins | p (paired t) | p (Wilcoxon) | Note |
|---|---|---|---|---|---|---|---|---|---|---|
| arithmetic | test loss | 1 | 2.043 ± 0.000 | 1.864 ± 0.000 | +0.179 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| arithmetic | test perplexity | 1 | 7.712 ± 0.000 | 6.449 ± 0.000 | +1.264 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| arithmetic | OOD loss | 1 | 3.214 ± 0.000 | 2.425 ± 0.000 | +0.789 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| arithmetic | OOD perplexity | 1 | 24.883 ± 0.000 | 11.307 ± 0.000 | +13.577 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| arithmetic | test next-token accuracy | 1 | 0.311 ± 0.000 | 0.328 ± 0.000 | -0.017 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| arithmetic | test exact-match accuracy | 1 | 0.002 ± 0.000 | 0.005 ± 0.000 | -0.003 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| arithmetic | OOD exact-match accuracy | 1 | 0.000 ± 0.000 | 0.000 ± 0.000 | +0.000 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| logic | test loss | 1 | 0.347 ± 0.000 | 0.367 ± 0.000 | -0.020 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| logic | test perplexity | 1 | 1.415 ± 0.000 | 1.443 ± 0.000 | -0.028 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| logic | OOD loss | 1 | 3.013 ± 0.000 | 0.367 ± 0.000 | +2.646 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| logic | OOD perplexity | 1 | 20.354 ± 0.000 | 1.444 ± 0.000 | +18.910 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| logic | test next-token accuracy | 1 | 0.769 ± 0.000 | 0.748 ± 0.000 | +0.022 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| logic | test exact-match accuracy | 1 | 0.539 ± 0.000 | 0.495 ± 0.000 | +0.044 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| logic | OOD exact-match accuracy | 1 | 0.119 ± 0.000 | 0.504 ± 0.000 | -0.385 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| names | test loss | 1 | 2.177 ± 0.000 | 2.203 ± 0.000 | -0.027 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| names | test perplexity | 1 | 8.817 ± 0.000 | 9.056 ± 0.000 | -0.238 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| names | test next-token accuracy | 1 | 0.348 ± 0.000 | 0.338 ± 0.000 | +0.011 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| patterns | test loss | 1 | 1.935 ± 0.000 | 1.864 ± 0.000 | +0.072 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| patterns | test perplexity | 1 | 6.927 ± 0.000 | 6.449 ± 0.000 | +0.478 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| patterns | OOD loss | 1 | 2.431 ± 0.000 | 2.282 ± 0.000 | +0.149 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| patterns | OOD perplexity | 1 | 11.370 ± 0.000 | 9.792 ± 0.000 | +1.578 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| patterns | test next-token accuracy | 1 | 0.392 ± 0.000 | 0.376 ± 0.000 | +0.016 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| patterns | test exact-match accuracy | 1 | 0.025 ± 0.000 | 0.026 ± 0.000 | -0.001 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| patterns | OOD exact-match accuracy | 1 | 0.020 ± 0.000 | 0.016 ± 0.000 | +0.004 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| sequences | test loss | 1 | 3.304 ± 0.000 | 3.264 ± 0.000 | +0.040 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| sequences | test perplexity | 1 | 27.211 ± 0.000 | 26.149 ± 0.000 | +1.062 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| sequences | OOD loss | 1 | 4.099 ± 0.000 | 4.119 ± 0.000 | -0.020 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| sequences | OOD perplexity | 1 | 60.279 ± 0.000 | 61.474 ± 0.000 | -1.195 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| sequences | test next-token accuracy | 1 | 0.174 ± 0.000 | 0.177 ± 0.000 | -0.003 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| sequences | test exact-match accuracy | 1 | 0.009 ± 0.000 | 0.007 ± 0.000 | +0.002 | n/a | 1/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| sequences | OOD exact-match accuracy | 1 | 0.002 ± 0.000 | 0.003 ± 0.000 | -0.001 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| shakespeare | test loss | 5 | 2.721 ± 0.008 | 2.883 ± 0.023 | -0.161 | [-0.188, -0.139] | 5/5 | 0.0003 | 0.0625 |  |
| shakespeare | test perplexity | 5 | 15.202 ± 0.123 | 17.863 ± 0.415 | -2.661 | [-3.122, -2.275] | 5/5 | 0.0004 | 0.0625 |  |
| shakespeare | test next-token accuracy | 5 | 0.247 ± 0.003 | 0.223 ± 0.017 | +0.024 | [0.012, 0.037] | 5/5 | 0.0274 | 0.0625 |  |
| tinystories | test loss | 1 | 2.550 ± 0.000 | 2.481 ± 0.000 | +0.069 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| tinystories | test perplexity | 1 | 12.808 ± 0.000 | 11.956 ± 0.000 | +0.851 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |
| tinystories | test next-token accuracy | 1 | 0.302 ± 0.000 | 0.315 ± 0.000 | -0.013 | n/a | 0/1 | n/a | n/a | n=1: inferential statistics (t-test, Wilcoxon, confidence intervals) are not computed; descriptive values only |

Detailed per-seed paired values and secondary baseline comparisons are in `results/statistical_analysis.json` and `reports/statistical_analysis.md`.


## 11. Measured Efficiency

Measured on `cpu` (CPU: 8 logical CPUs; threads=4; Linux-7.0.0-48-generic-x86_64-with-glibc2.43) using the same thread count for every model. Protocol: training step = batch 32 × context 64, AdamW lr 1e-3, 3 warmup + 10 timed steps; inference = batch 1 greedy decoding of 16 tokens without KV cache, 3 timed repeats after 2 warmups. RSS is process resident memory after model construction, not a peak measurement.

| Model | Params | Param fp32 KiB | Train ms/step | Train tokens/s | Infer ms/tok @8 | @16 | @32 | @64 | RSS MB |
|---|---|---|---|---|---|---|---|---|---|
| ultron | 10,038 | 39.21 | 9.15 | 223,853 | 0.447 | 0.649 | 0.473 | 0.528 | 801.2 |
| nanogpt | 9,958 | 38.90 | 13.05 | 156,975 | 0.699 | 0.610 | 0.738 | 0.676 | 803.2 |
| lstm | 9,979 | 38.98 | 6.44 | 317,943 | 0.664 | 0.447 | 0.428 | 0.308 | 803.2 |
| gru | 9,993 | 39.04 | 10.29 | 198,958 | 0.267 | 0.345 | 0.569 | 0.987 | 811.6 |
| rnn | 9,993 | 39.04 | 5.37 | 381,099 | 0.159 | 0.157 | 0.235 | 0.381 | 810.6 |

![Training efficiency](../results/charts/15_efficiency_training_throughput.png)

![Inference latency](../results/charts/16_efficiency_inference_latency.png)


## 12. Limitations, Negative Findings and Incomplete Work (honest disclosure)

- **Compute scale:** this is a CPU-only (no CUDA) study of ~10k-parameter models. Quick/research comparisons use 500 optimizer steps (32×64 = 2,048 tokens/step; 1,024,000 training tokens per run) unless a run is explicitly in the 5,000-step standard verification section. Conclusions should not be extrapolated to larger models, longer training, or GPU hardware.
- **Not every requested scale was exhausted:** the five-seed research matrix was executed on the primary Shakespeare dataset; the remaining natural/synthetic datasets and the A0–A6 ablations were run for seed 42 only at the quick budget to fit the available CPU time. Secondary recurrent baselines (LSTM/GRU/RNN) were run for seed 42 under both protocols on Shakespeare; their paired comparisons have n=1, so no significance tests are claimed. No 5,000-step multi-seed ablation or all-dataset matrix was run.
- **Synthetic task results are mixed and mostly weak at 500 steps:** exact-match accuracy on arithmetic, sequences and patterns stays below 3% for both models, while logic shows partial in-distribution success but a large out-of-distribution drop for ULTRON (see the per-task and OOD tables in Section 5.2/5.3). These are genuine negative findings for this model and budget, not evaluation bugs; all test/OOD accuracy figures are greedy exact-match on the generated answer.
- **Gate saturation:** the learned adaptive gate frequently saturates near its upper bound on the validation probe at this scale (exact fraction in Section 8). This is reported transparently from the actual diagnostics; no auxiliary loss or gate regularizer was added, because the specification requires a single next-token loss and no auxiliary losses.
- **nanoGPT matching tolerance:** official nanoGPT includes learned positional embeddings and tied embeddings; its nearest integer configuration matches ULTRON's ~10k budget within ±1% for every vocabulary except vocab 42 (`sequences`, shared with `patterns`), where the nearest is 9,816 parameters (-1.84%). ULTRON's parameter-matched results on `sequences`/`patterns` therefore use a slightly larger baseline (9,816 vs 9,972 parameters, +1.59% more ULTRON parameters) and should be read with that caveat; all nearest configurations and deviations are reported rather than hidden or relaxed.
- **Evaluation subsets:** perplexity is token-weighted over fixed deterministic evaluation windows/batches (quick profile caps validation/test batches; exact token counts are stored in every evaluation JSON). Synthetic exact-match accuracy is computed greedily over the split samples (or the explicitly recorded cap, if any). For natural datasets there is no separate OOD split, so OOD metrics are not applicable.
- **Inference efficiency:** latency is reported without KV cache or batching optimizations; it is not a production serving benchmark. Memory is process RSS after model construction, not peak training memory.
- **No external LLM/API/pretrained weights or Hugging Face models were used.** The only Hugging Face usage was bounded streaming acquisition of the TinyStories dataset itself.


**Observed run coverage in `results/comparison.json` (successful rows only):**

| Dataset | Model | A rows | B rows | Seeds | Profile | Steps (first) |
|---|---|---|---|---|---|---|
| shakespeare | ultron | 5 | 5 | 42, 123, 456, 789, 2026 | research(base=quick) | 500 |
| shakespeare | nanogpt | 5 | 5 | 42, 123, 456, 789, 2026 | research(base=quick) | 500 |
| shakespeare | lstm | 1 | 1 | 42 | quick | 500 |
| shakespeare | gru | 1 | 1 | 42 | quick | 500 |
| shakespeare | rnn | 1 | 1 | 42 | quick | 500 |
| names | ultron | 1 | 1 | 42 | quick | 500 |
| names | nanogpt | 1 | 1 | 42 | quick | 500 |
| tinystories | ultron | 1 | 1 | 42 | quick | 500 |
| tinystories | nanogpt | 1 | 1 | 42 | quick | 500 |
| arithmetic | ultron | 1 | 1 | 42 | quick | 500 |
| arithmetic | nanogpt | 1 | 1 | 42 | quick | 500 |
| sequences | ultron | 1 | 1 | 42 | quick | 500 |
| sequences | nanogpt | 1 | 1 | 42 | quick | 500 |
| logic | ultron | 1 | 1 | 42 | quick | 500 |
| logic | nanogpt | 1 | 1 | 42 | quick | 500 |
| patterns | ultron | 1 | 1 | 42 | quick | 500 |
| patterns | nanogpt | 1 | 1 | 42 | quick | 500 |


- **Initialization revision disclosure:** the earlier all-`0.02` initialization + unit-scale sinusoidal PE was replaced before final artifact generation after it stalled near unigram entropy in diagnostics. All final ULTRON numbers (benchmark, ablations, efficiency-trained checkpoints) use the revised Xavier/residual-scaled scheme in Section 2; nanoGPT uses its official initialization. No separate initialization ablation was run.


## 13. Artifact Index

| Artifact | Location |
|---|---|
| Architecture source | `ultron/` |
| Training primitives | `training/` |
| Datasets and loaders | `data/`, `datasets/` |
| Benchmarks/ablations | `benchmarks/` |
| Evaluation | `evaluation/` |
| Inference | `inference/` |
| Visualization/report generator | `visualization/` |
| Tests | `tests/` |
| Parameter accounting | `reports/parameter_accounting.md`, `results/parameter_matching.json` |
| Dataset report/stats | `reports/dataset_report.md`, `reports/dataset_statistics.json`, `datasets/manifests/` |
| Comparison | `results/comparison.json`, `results/comparison_metrics.csv` |
| Ablations | `reports/ablation_report.md`, `results/ablations.json`, `results/ablations.csv` |
| Statistical analysis | `reports/statistical_analysis.md`, `results/statistical_analysis.json` |
| Efficiency | `results/efficiency.json`, `results/efficiency.csv` |
| Charts | `results/charts/*.png`, `results/charts/*.svg`, `results/charts_manifest.json` |
| Checkpoints | `checkpoints/*.pt` (+ `.json` sidecars) |
| Logs | `logs/*.jsonl`, `results/training/*_history.csv` |
| Trained run records | `results/runs/*.json` |

### Embedded figure list (PNG shown; SVG siblings in `results/charts/`)

- `01_dataset_splits` — [results/charts/01_dataset_splits.png](../results/charts/01_dataset_splits.png) / [results/charts/01_dataset_splits.svg](../results/charts/01_dataset_splits.svg): Split sizes for all prepared datasets
- `02_tokenizer_vocab` — [results/charts/02_tokenizer_vocab.png](../results/charts/02_tokenizer_vocab.png) / [results/charts/02_tokenizer_vocab.svg](../results/charts/02_tokenizer_vocab.svg): Actual tokenizer vocab sizes built from training splits
- `03_training_curves` — [results/charts/03_training_curves.png](../results/charts/03_training_curves.png) / [results/charts/03_training_curves.svg](../results/charts/03_training_curves.svg): Training/validation loss curves from actual seed-42 quick-profile histories
- `04_validation_ppl_by_seed` — [results/charts/04_validation_ppl_by_seed.png](../results/charts/04_validation_ppl_by_seed.png) / [results/charts/04_validation_ppl_by_seed.svg](../results/charts/04_validation_ppl_by_seed.svg): Validation perplexity per seed for ULTRON and nanoGPT
- `05_test_perplexity_primary` — [results/charts/05_test_perplexity_primary.png](../results/charts/05_test_perplexity_primary.png) / [results/charts/05_test_perplexity_primary.svg](../results/charts/05_test_perplexity_primary.svg): Test perplexity by model on Shakespeare Protocol A
- `06_protocol_token_vs_compute_matched` — [results/charts/06_protocol_token_vs_compute_matched.png](../results/charts/06_protocol_token_vs_compute_matched.png) / [results/charts/06_protocol_token_vs_compute_matched.svg](../results/charts/06_protocol_token_vs_compute_matched.svg): Token-matched vs compute-matched protocol outcomes
- `07_natural_datasets_comparison` — [results/charts/07_natural_datasets_comparison.png](../results/charts/07_natural_datasets_comparison.png) / [results/charts/07_natural_datasets_comparison.svg](../results/charts/07_natural_datasets_comparison.svg): ULTRON vs nanoGPT test perplexity across natural-language datasets
- `08_synthetic_task_accuracy` — [results/charts/08_synthetic_task_accuracy.png](../results/charts/08_synthetic_task_accuracy.png) / [results/charts/08_synthetic_task_accuracy.svg](../results/charts/08_synthetic_task_accuracy.svg): Exact-match accuracy on synthetic test and OOD splits
- `09_ood_generalization_gap` — [results/charts/09_ood_generalization_gap.png](../results/charts/09_ood_generalization_gap.png) / [results/charts/09_ood_generalization_gap.svg](../results/charts/09_ood_generalization_gap.svg): OOD loss gap and accuracy drop for synthetic tasks
- `10_ablation_perplexity` — [results/charts/10_ablation_perplexity.png](../results/charts/10_ablation_perplexity.png) / [results/charts/10_ablation_perplexity.svg](../results/charts/10_ablation_perplexity.svg): Test perplexity for A0-A6 parameter-matched and natural variants
- `11_gate_histogram` — [results/charts/11_gate_histogram.png](../results/charts/11_gate_histogram.png) / [results/charts/11_gate_histogram.svg](../results/charts/11_gate_histogram.svg): Histogram of learned adaptive gate values
- `12_gate_by_position` — [results/charts/12_gate_by_position.png](../results/charts/12_gate_by_position.png) / [results/charts/12_gate_by_position.svg](../results/charts/12_gate_by_position.svg): Mean gate value per token position
- `13_gradient_norms_by_component` — [results/charts/13_gradient_norms_by_component.png](../results/charts/13_gradient_norms_by_component.png) / [results/charts/13_gradient_norms_by_component.svg](../results/charts/13_gradient_norms_by_component.svg): Per-component gradient norms for the trained ULTRON model
- `14_parameter_allocation` — [results/charts/14_parameter_allocation.png](../results/charts/14_parameter_allocation.png) / [results/charts/14_parameter_allocation.svg](../results/charts/14_parameter_allocation.svg): Trainable parameter breakdown of the canonical vocab-64 ULTRON-CDFN
- `15_efficiency_training_throughput` — [results/charts/15_efficiency_training_throughput.png](../results/charts/15_efficiency_training_throughput.png) / [results/charts/15_efficiency_training_throughput.svg](../results/charts/15_efficiency_training_throughput.svg): Measured training step time and throughput
- `16_efficiency_inference_latency` — [results/charts/16_efficiency_inference_latency.png](../results/charts/16_efficiency_inference_latency.png) / [results/charts/16_efficiency_inference_latency.svg](../results/charts/16_efficiency_inference_latency.svg): Inference latency as prefix length grows


## 14. Test Suite Status

Last saved test output tail (`reports/test_results.txt`):

```text
tests/test_training.py ........                                          [ 96%]
tests/test_visualization.py ...                                          [100%]
=============================== warnings summary ===============================
tests/test_ablations_and_stats.py::test_paired_stats_guards_small_n_and_computes_effect
  /home/dell/Desktop/ultron/.venv/lib/python3.14/site-packages/scipy/stats/_axis_nan_policy.py:431: RuntimeWarning: Precision loss occurred in moment calculation due to catastrophic cancellation. This occurs when the data are nearly identical. Results may be unreliable.
    return hypotest_fun_in(*args, **kwds)
-- Docs: https://docs.pytest.org/en/stable/how-to/capture-warnings.html
======================== 83 passed, 1 warning in 8.74s =========================
```
