# ULTRON-CDFN Nano v0.1 Parameter Accounting and Baseline Matching

All counts below were verified by instantiating the actual `nn.Module` classes.  Target budget: **10,000 trainable parameters**; ULTRON tolerance: ±0.5%; nanoGPT/recurrent matching tolerance: ±1% (nearest configuration is always reported).


## Default ULTRON-CDFN (vocab 64, context 64)

- **Exact trainable parameter count: 10,015** (target 10,000; deviation +0.150%).


| Component | Parameters | Share |
|---|---:|---:|
| Token embeddings (tied output projection) | 1,536 | 15.34% |
| Attention projections (Q, K, V, O) | 2,400 | 23.96% |
| LayerNorm modules | 144 | 1.44% |
| Primary FFN | 2,866 | 28.62% |
| Independent feature network (Q) | 1,200 | 11.98% |
| Refinement network (R) | 1,188 | 11.86% |
| Correction network (C) | 608 | 6.07% |
| Adaptive gate (G) | 73 | 0.73% |
| **Total** | **10,015** | **100.00%** |


### Default parameter shapes

| Parameter | Shape | Parameters |
|---|---|---:|
| `embed.embedding.weight` | [64, 24] | 1,536 |
| `blocks.0.attn_norm.weight` | [24] | 24 |
| `blocks.0.attn_norm.bias` | [24] | 24 |
| `blocks.0.attention.q_proj.weight` | [24, 24] | 576 |
| `blocks.0.attention.q_proj.bias` | [24] | 24 |
| `blocks.0.attention.k_proj.weight` | [24, 24] | 576 |
| `blocks.0.attention.k_proj.bias` | [24] | 24 |
| `blocks.0.attention.v_proj.weight` | [24, 24] | 576 |
| `blocks.0.attention.v_proj.bias` | [24] | 24 |
| `blocks.0.attention.o_proj.weight` | [24, 24] | 576 |
| `blocks.0.attention.o_proj.bias` | [24] | 24 |
| `blocks.0.cdfn.norm.weight` | [24] | 24 |
| `blocks.0.cdfn.norm.bias` | [24] | 24 |
| `blocks.0.cdfn.primary.fc1.weight` | [58, 24] | 1,392 |
| `blocks.0.cdfn.primary.fc1.bias` | [58] | 58 |
| `blocks.0.cdfn.primary.fc2.weight` | [24, 58] | 1,392 |
| `blocks.0.cdfn.primary.fc2.bias` | [24] | 24 |
| `blocks.0.cdfn.secondary.fc1.weight` | [24, 24] | 576 |
| `blocks.0.cdfn.secondary.fc1.bias` | [24] | 24 |
| `blocks.0.cdfn.secondary.fc2.weight` | [24, 24] | 576 |
| `blocks.0.cdfn.secondary.fc2.bias` | [24] | 24 |
| `blocks.0.cdfn.refinement.net.fc1.weight` | [12, 72] | 864 |
| `blocks.0.cdfn.refinement.net.fc1.bias` | [12] | 12 |
| `blocks.0.cdfn.refinement.net.fc2.weight` | [24, 12] | 288 |
| `blocks.0.cdfn.refinement.net.fc2.bias` | [24] | 24 |
| `blocks.0.cdfn.correction.net.fc1.weight` | [8, 48] | 384 |
| `blocks.0.cdfn.correction.net.fc1.bias` | [8] | 8 |
| `blocks.0.cdfn.correction.net.fc2.weight` | [24, 8] | 192 |
| `blocks.0.cdfn.correction.net.fc2.bias` | [24] | 24 |
| `blocks.0.cdfn.gate.proj.weight` | [1, 72] | 72 |
| `blocks.0.cdfn.gate.proj.bias` | [1] | 1 |
| `final_norm.weight` | [24] | 24 |
| `final_norm.bias` | [24] | 24 |


## Dataset-vocabulary matching

When a tokenizer's native alphabet expands beyond the 64-token default budget, integer hidden dimensions are auto-tuned to remain within ±0.5% of 10,000 parameters; no characters are dropped.  The table records the natural (default-hidden) count, the resolved tuned count, and the nearest official nanoGPT / recurrent baseline counts.

| Dataset/Vocab | Vocab | ULTRON natural | ULTRON tuned (hidden P/Q/R/C) | ULTRON dev | nanoGPT nearest | nanoGPT dev | LSTM nearest | GRU nearest | RNN nearest |
|---|---:|---:|---|---:|---|---:|---:|---:|---:|
| default_vocab_64 | 64 | 10,015 | 10,015 (58/24/12/8) | +0.15% | L1 D24 H4 bias=False = 10,056 | +0.56% | 10,016 (+0.16%) | 10,000 (+0.00%) | 10,016 (+0.16%) |
| names | 30 | 9,199 | 9,975 (58/24/20/8) | -0.25% | L2 D18 H3 bias=True = 9,972 | -0.28% | 10,062 (+0.62%) | 10,002 (+0.02%) | 9,966 (-0.34%) |
| shakespeare | 69 | 10,135 | 10,038 (58/24/11/8) | +0.38% | L4 D13 H1 bias=False = 9,958 | -0.42% | 9,979 (-0.21%) | 9,993 (-0.07%) | 9,993 (-0.07%) |
| tinystories | 94 | 10,735 | 10,007 (57/24/5/8) | +0.07% | L1 D23 H1 bias=False = 10,051 | +0.51% | 9,998 (-0.02%) | 10,006 (+0.06%) | 9,986 (-0.14%) |
| arithmetic | 19 | 8,935 | 10,002 (58/24/23/8) | +0.02% | L3 D15 H3 bias=True = 9,960 | -0.40% | 10,005 (+0.05%) | 10,029 (+0.29%) | 9,991 (-0.09%) |
| sequences | 42 | 9,487 | 9,972 (58/24/17/8) | -0.28% | L1 D24 H4 bias=True = 9,816 | -1.84% | 10,002 (+0.02%) | 10,002 (+0.02%) | 9,990 (-0.10%) |
| logic | 17 | 8,887 | 9,954 (58/24/23/8) | -0.46% | L3 D15 H3 bias=True = 9,930 | -0.70% | 10,019 (+0.19%) | 10,003 (+0.03%) | 10,013 (+0.13%) |

### Notes on matching honesty

- For vocab 64/context 64, the nearest valid official nanoGPT configuration under the declared search grid is `n_layer=1, n_head=4, n_embd=24, bias=False` with **10,056 trainable parameters** (+0.56% versus 10,000), which is within the configured ±1% tolerance. nanoGPT includes learned positional embeddings (context × d) and tied input/output embeddings, so the grid may not contain a width within ±1% for every vocabulary; the exact nearest configuration is always reported.
- nanoGPT entries outside ±1%: `sequences` (9,816, -1.84%) (see table above).
- Official nanoGPT source was cloned unmodified from https://github.com/karpathy/nanoGPT; commit `3adf61e154c3fe3fca428ad6bc3818b27a3b8291` (MIT license).
- The odd-looking tuned hidden dimensions for some vocabularies are a direct consequence of integer parameter matching; the natural-default counts are reported alongside so readers can judge capacity differences.
