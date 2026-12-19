# ULTRON-CDFN Nano v0.1

A from-scratch, ~10k-parameter experimental character-level language model in pure PyTorch, with a manual causal
multi-head attention block and a **Cognitive Dual-Path Feedback Network (CDFN)** feed-forward subsystem. The project
contains the model, data acquisition and validation, training, checkpoint evaluation, autoregressive inference,
controlled baselines (official unmodified nanoGPT plus LSTM/GRU/RNN), A0–A6 ablations, statistical analysis,
efficiency benchmarks, 16 charts (PNG+SVG) and an evidence-driven research report.

> **Core constraints honored:** no `nn.Transformer`, no `nn.MultiheadAttention`, no fused attention kernels, no
> Hugging Face models/pretrained weights and no external LLM APIs. Training uses one AdamW optimizer and one masked
> next-token cross-entropy loss; there are no auxiliary losses. Every number in the reports and charts is loaded from
> executed result files.

## Quick Start

```bash
# 1) Environment: create .venv, install requirements.txt, create directories, download/prepare data,
#    resolve parameter matching and verify the canonical model (already done in this workspace).
python setup_project.py

# 2) Run the test suite
.venv/bin/python -m pytest -v

# 3) Reproduce the full quick pipeline (setup + 7-dataset matrix + 5-seed research comparison
#    + A0-A6 ablations in matched/natural capacity + efficiency + stats + charts + report)
.venv/bin/python run_all.py --profile quick

# Or invoke stages through the CLI (run `python main.py --help` for all options)
.venv/bin/python main.py setup
.venv/bin/python main.py validate
.venv/bin/python main.py train --model ultron --dataset shakespeare --profile quick --seed 42
.venv/bin/python main.py eval --checkpoint checkpoints/<run_id>_best.pt
.venv/bin/python main.py generate --checkpoint checkpoints/<run_id>_best.pt --prompt "ROMEO:"
.venv/bin/python main.py compare --dataset shakespeare --seeds 42,123,456,789,2026 --profile research
.venv/bin/python main.py matrix --profile quick --seeds 42
.venv/bin/python main.py ablate --dataset shakespeare --profile quick --seed 42
.venv/bin/python main.py efficiency
.venv/bin/python main.py analyze
.venv/bin/python main.py visualize
.venv/bin/python main.py report
```

Training profiles (`configs/training.yaml`): `smoke` (20 steps, batch 8), `quick` (500 steps, batch 32), `standard`
(5,000 steps, batch 32) and `research` (multi-seed list using `--base-profile`, default `quick`). The default
`standard` settings are `max_steps: 5000`, AdamW `lr 1e-3`, weight decay `0.01`, `β=(0.9, 0.95)`, `eps=1e-8`,
gradient clipping `1.0`, 100-step warmup, cosine decay to `1e-4`, batch 32, context 64, fp32, seed 42, seeds
`[42, 123, 456, 789, 2026]`.

## Model

`ultron/` implements the entire model from scratch. For an input token sequence, token embeddings are combined with
a **non-trainable** fixed sinusoidal positional encoding, passed through one pre-norm causal attention block, one
CDFN block, a final LayerNorm and a weight-tied output projection (embedding matrix transpose). Attention computes
Q/K/V/O projections, scaled dot-product scores and softmax with an explicit causal mask in plain PyTorch.

CDFN block equations:

```text
h = LayerNorm(H)
P = PrimaryFFN(h)                     # Linear(d, p) -> GELU -> Linear(p, d)
Q = IndependentFeatureNet(h)          # secondary pathway; disabled in A1/A5
R = RefinementNet([h, P, Q])          # disabled in A2/A5
C = CorrectionNet([P, R])             # disabled in A3/A5
G = sigmoid(Wg [h, P, Q] + bg)        # adaptive gate; 0.5 in A4; absent in A5
Y = H + P + G * (Q + R + C)           # residual around attention output H
```

Disabled modules are **not instantiated** (and gate input widths adapt), so inactive parameters are never counted.

### Default configuration (vocab 64, context 64)

| Hyperparameter | Value |
|---|---|
| `embedding_dimension` / `attention_heads` / `head_dimension` | 24 / 2 / 12 |
| `transformer_blocks` | 1 |
| `primary_ffn_hidden` / `secondary_ffn_hidden` / `refinement_hidden` / `correction_hidden` | 58 / 24 / 12 / 8 |
| `dropout` / `activation` / `normalization` / `positional_encoding` | 0.0 / GELU / LayerNorm / fixed sinusoidal |
| `weight_tying` / `linear_bias` / `output_projection_bias` | true / true / false |
| `vocab_size` / `context_length` | 64 / 64 |
| **Exact trainable parameters** | **10,015** (+0.15% vs 10,000 target) |

Parameter breakdown: token embedding (tied) 1,536; attention projections 2,400; LayerNorms 144; Primary FFN 2,866;
Independent Feature Net (Q) 1,200; Refinement Net (R) 1,188; Correction Net (C) 608; adaptive gate 73. Full shapes
and per-dataset matching records are in `reports/parameter_accounting.md` and `results/parameter_matching.json`.

### Initialization

`ultron/initialization.py` applies a deterministic from-scratch scheme tailored to a tiny residual network with a
large unit-scale positional encoding: token embeddings `N(0, 0.2²)`, hidden linear weights Xavier-normal (fan-in/fan-out
aware), residual output projections (`attention.o_proj` and CDFN `fc2` layers) additionally scaled by `1/sqrt(2)`,
all biases zero, LayerNorm weights ones / biases zero. The earlier all-`0.02` initialization plus fixed sinusoidal PE
caused the model to stall at the unigram entropy floor on CPU budgets; the change is documented in the report and
kept identical for all controlled comparisons.

## Datasets and Tokenizers

`data/` implements downloads, deterministic synthetic generators, grouped/split construction, tokenizers and
validation. All data and manifests live under `datasets/`; validation reports are `reports/dataset_report.md`,
`reports/dataset_statistics.json` and `datasets/manifests/`.

| Dataset | Source / license note | Train / Val / Test (+ OOD) | Vocab | Tokenizer max unknown rate |
|---|---|---|---:|---:|
| `shakespeare` | Tiny Shakespeare from `karpathy/char-rnn` (public-domain Shakespeare text) | 1,003,854 / 55,769 / 55,771 chars (90/5/5 contiguous slices) | 69 | 0 |
| `names` | Names from `karpathy/makemore` (see source repo) | 23,595 / 2,949 / 2,950 names (80/10/10) | 30 | 0 |
| `tinystories` | Hugging Face `roneneldan/TinyStories`, bounded streaming | 10,000 / 1,000 / 1,000 unique stories | 94 | 3.79e-6 (validation: 3/791,515 chars; other splits 0) |
| `arithmetic` | Deterministic synthetic generator | 40,000 / 5,000 / 5,000 + 2,000 OOD | 19 | 0 |
| `sequences` | Deterministic synthetic generator | 16,000 / 2,000 / 2,000 + 2,000 OOD | 42 | 0 |
| `logic` | Deterministic synthetic generator | 8,000 / 1,000 / 1,000 + 1,000 OOD | 17 | 0 |
| `patterns` | Deterministic synthetic generator | 16,000 / 2,000 / 2,000 + 1,000 OOD | 42 | 0 |

- **Character tokenizers** are built from the training split only, sorted by Unicode code point, with special IDs
  0–3: `<PAD>`, `<BOS>`, `<EOS>`, `<UNK>`. Native alphabets are never truncated; when vocab differs from 64,
  integer hidden widths are auto-tuned to stay within ±0.5% of 10,000 parameters.
- **Splits/leakage:** natural data use contiguous slices (Shakespeare) or deduplicated deterministic splits
  (Names, bounded TinyStories); synthetic data use deterministic **grouped** 80/10/10 splits (commutative operand
  groups kept together) plus a held-out OOD split. Validation checks cross-split text/input overlap, commutative
  group overlap, OOD disjointness and label correctness for all 80,000 synthetic records (all pass).
- **Download integrity:** downloads are validated and checksummed in `datasets/manifests/download_manifest.json`.

## Baselines, Parameter Matching and Protocols

- **Primary baseline:** official unmodified nanoGPT cloned from `https://github.com/karpathy/nanoGPT` into
  `external/nanoGPT` (commit `3adf61e154c3fe3fca428ad6bc3818b27a3b8291`, MIT license). `NanoGPTAdapter` only extracts
  logits so all models share the same masked loss and trainer.
- **Secondary baselines:** standard LSTM, GRU and vanilla RNN language models (`benchmarks/recurrent_baselines.py`).
- **Parameter matching:** `benchmarks/parameter_match.py` searches integer configurations by instantiating real
  modules. ULTRON hits ±0.5% for every vocabulary. nanoGPT/recurrent nearest matches are at ±1% tolerance, but the
  nearest achievable nanoGPT configuration for vocab 42 (`sequences`, shared with `patterns`) is **9,816 params
  (-1.84%)**, outside the ±1% tolerance; this mismatch and every other nearest match are reported explicitly.
- **Protocol A (token-matched):** identical steps, batch size, context length, data order, schedule, seed and evaluation
  windows. **Protocol B (compute-matched):** baseline steps are scaled so `6 × trainable_parameters × tokens_seen`
  equals ULTRON's Protocol A compute budget; ULTRON's Protocol B row reuses its Protocol A run.

## Observed Results (executed quick profile, 500 steps)

All figures below are loaded from the executed artifacts in `results/` and `reports/`; the full tables, per-task
breakdown, charts and generated examples are in `reports/ULTRON_CDFN_RESEARCH_REPORT.md`.

- **Primary five-seed Shakespeare comparison (Protocol A, seeds 42/123/456/789/2026):** test perplexity
  **15.202 ± 0.123** for ULTRON vs **17.863 ± 0.415** for param-matched official nanoGPT; paired difference
  **−2.661 ± 0.531** (ULTRON lower on 5/5 seeds; 95% bootstrap CI [−3.122, −2.275]; paired t-test p = 0.0004;
  Wilcoxon p = 0.0625, the smallest attainable two-sided value at n=5). Validation perplexity: 15.062 ± 0.078 vs
  17.779 ± 0.390. Protocol B (compute-matched, nanoGPT at 504 steps) is also reported.
- **Seed-42 dataset matrix (Protocol A, n=1 descriptive):** ULTRON vs nanoGPT test perplexity is lower on `names`
  (8.817 vs 9.056) and `logic` (1.415 vs 1.443), higher on `tinystories` (12.808 vs 11.956), `arithmetic`
  (7.712 vs 6.449), `sequences` (27.211 vs 26.149) and `patterns` (6.927 vs 6.449). Synthetic greedy exact-match
  is weak for both models on arithmetic (0.18% vs 0.46%), sequences (0.95% vs 0.75%) and patterns (2.50% vs 2.65%),
  and partial on logic in-distribution (53.9% vs 49.5%) but much worse for ULTRON out-of-distribution
  (11.9% vs 50.4%, OOD loss 3.013 vs 0.367).
- **Ablations (Shakespeare, seed 42):** in the parameter-matched regime, removing Q (A1), R (A2), C (A3) or shrinking
  the primary FFN (A6) worsens test PPL from 15.189 (A0) to 16.472 / 16.060 / 15.672 / 15.906 respectively; the fixed
  gate (A4, 14.954) and disabling the secondary subsystem with a widened primary FFN (A5, 15.328) are also reported.
  The natural-capacity table (flags only, no hidden re-tuning; A0 = 15.451) is included in the report. All ablation
  conclusions are single-seed, descriptive evidence.
- **Diagnostics:** on the seed-42 validation gate probe the learned gate mean is **0.974** with **87.65%** of values
  outside [0.05, 0.95] (saturated near 1); all eight component groups receive non-zero gradients. With only one
  loss and no auxiliary gate regularizer (per specification), saturation is a genuine limitation.
- **Efficiency (CPU, 4 PyTorch threads, efficiency probe checkpoints):** ULTRON trains at 9.15 ms/step
  (223,853 tokens/s) vs nanoGPT 13.05 ms/step (156,975 tokens/s); greedy inference latency at prefix length 64 is
  0.528 ms/token for ULTRON vs 0.676 ms/token for nanoGPT. LSTM and RNN baselines are faster but have worse
  perplexity; the GRU baseline is slower than ULTRON in these measurements.
- **Test suite:** 83 passed (`reports/test_results.txt`).

**Honest scope/limitations:** all benchmarked runs use the CPU-friendly `quick` budget (500 optimizer steps,
1,024,000 tokens); the `standard` 5,000-step profile is implemented and reproducible, but the full 5,000-step
multi-seed × all-dataset matrix was not executed. The nearest official nanoGPT configuration for vocab 42
(`sequences`/`patterns`) is 9,816 parameters (−1.84% vs 10,000, outside the declared ±1% tolerance); this is
reported rather than hidden. Secondary LSTM/GRU/RNN baselines have n=1 (no inferential statistics). Generated
text at 500 steps is visibly repetitive/low-quality, and gate saturation and weak synthetic OOD performance are
real negative findings documented in the report.

## Evaluation, Ablations and Outputs

- `evaluation/` computes token-weighted perplexity/loss/next-token accuracy on fixed evaluation windows, synthetic
  exact-match accuracy (greedy generation of the answer) per task and OOD, gate statistics (mean/std/quantiles/
  histogram/saturation/per-position), gradient-flow norms by component, and deterministic qualitative generations.
- `inference/` provides autoregressive decoding (greedy, temperature, top-k, top-p, EOS stop) from checkpoints.
- `benchmarks/ablation.py` runs variants **A0** (complete), **A1** (no Q), **A2** (no R), **A3** (no C), **A4**
  (fixed gate 0.5), **A5** (no secondary subsystem or gate), **A6** (primary FFN fixed at width 24) in both
  **matched** (~10k via hidden tuning, A6 fixes primary width) and **natural** (flags only, inactive params absent)
  capacity regimes on Shakespeare.
- `benchmarks/efficiency.py` measures step time, tokens/s, inference latency (lengths 8/16/32/64), parameter bytes and
  RSS with shared thread settings.
- `benchmarks/statistical_analysis.py` performs paired seed-level comparisons (paired t-test, bootstrap CI, Wilcoxon
  when n≥5; no tests fabricated for n=1).
- `visualization/` generates the 16 charts in `results/charts/` as both `.png` and `.svg` with
  `results/charts_manifest.json`, and the report `reports/ULTRON_CDFN_RESEARCH_REPORT.md`.

### Key Artifacts

| Artifact | Location |
|---|---|
| Dataset validation | `reports/dataset_report.md`, `reports/dataset_statistics.json`, `datasets/manifests/` |
| Parameter accounting & matching | `reports/parameter_accounting.md`, `results/parameter_matching.json` |
| Trained run records / histories | `results/runs/*.json`, `results/training/`, `logs/` |
| Checkpoints | `checkpoints/*.pt` with `.json` sidecars |
| Checkpoint evaluations (incl. generated examples) | `results/eval/*_eval.json` |
| Controlled comparison (Protocol A/B, 7 datasets, secondary baselines) | `results/comparison.json`, `results/comparison_metrics.csv`, `results/research_comparison.json`, `results/matrix_quick.json` |
| Ablations | `results/ablations.json`, `results/ablations.csv`, `reports/ablation_report.md` |
| Statistics | `results/statistical_analysis.json`, `reports/statistical_analysis.md` |
| Efficiency | `results/efficiency.json`, `results/efficiency.csv` |
| 16 charts | `results/charts/*.png`, `results/charts/*.svg`, `results/charts_manifest.json` |
| Final research report | `reports/ULTRON_CDFN_RESEARCH_REPORT.md` |
| Tests | `tests/` (run with `.venv/bin/python -m pytest -v`; saved output `reports/test_results.txt`) |

## Repository Layout

```text
configs/          YAML configs (model, training, datasets, experiments, baseline)
ultron/           From-scratch model, CDFN modules, attention, tokenizer, initialization, utils
data/             Downloads, synthetic generators, preprocessing/splits, loaders, validation
training/         Trainer, optimizer/scheduler, masked loss, checkpointing
benchmarks/       Parameter matching, model builders, comparison, ablations, efficiency, stats
evaluation/       Perplexity, synthetic accuracy, gate/gradient diagnostics, checkpoint evaluation
inference/        Sampling, high-level generation, interactive CLI
visualization/    16 chart scripts, style helpers and research report generator
experiments/      Experiment-suite stage driver (run_suite.py)
datasets/         Raw files, splits, synthetic JSONL, processed tokenizers, manifests
checkpoints/      Trained checkpoints and sidecars
results/          Metrics, evaluations, run records, training summaries, charts
reports/          Dataset report, parameter accounting, ablation/stats reports, final report
logs/             Training logs and TensorBoard event files
tests/            Unit and integration tests (pytest)
main.py           Unified CLI (download, prepare, setup, validate, train, eval, generate, compare, matrix, ablate, efficiency, analyze, visualize, report, all)
run_all.py        End-to-end orchestrated pipeline with profiles
setup_project.py  One-shot environment/data/project setup and verification
```

## Reproducibility Notes

- Environment used for the executed experiments: Python 3.14.6, PyTorch 2.10.0+cpu, NumPy 2.5.5, SciPy 1.18.1,
  pandas 3.1.2, matplotlib 3.11.2, seaborn 0.13.2, PyYAML 6.0.5, requests 2.34.2, datasets 5.2.0, psutil 7.2.2,
  pytest 9.2.0, tensorboard 2.22.0; CPU-only (6 physical / 8 logical cores; the default
  `cpu_threads_fraction: 0.5` resolves to 4 PyTorch intra-op threads for every model).
- Seeds are controlled with `torch.random.fork_rng` around diagnostic model instantiations; checkpoints are written
  atomically and include RNG, sampler, optimizer, scheduler and tokenizer state for bit-exact resume.
- **Scale honesty:** the five-seed primary comparison and the dataset matrix use the CPU-friendly `quick` budget
  (500 optimizer steps = 1,024,000 tokens per run at batch 32 × context 64). The `standard` 5,000-step profile is
  implemented and reproducible via `main.py train --profile standard` / `run_all.py --profile standard`, but the full
  5,000-step multi-seed × all-dataset matrix was not executed on this CPU environment. See the final report's
  limitations section for a complete, explicit account of executed vs unexecuted work and all negative findings.
