# DeltaGPS — Comprehensive Reference

> A full technical reference for the three-phase study of graph Transformers on the ZINC-12k molecular benchmark: EDA (Phase 0), exact GraphGPS replication (Phase 1), and the Differential Attention extension Delta-GPS (Phase 2).

---

## Table of Contents

1. [Dataset: ZINC-12k](#1-dataset-zinc-12k)
2. [Graph Neural Network Foundations](#2-graph-neural-network-foundations)
3. [Transformer Theory for Graphs](#3-transformer-theory-for-graphs)
4. [Positional & Structural Encodings](#4-positional--structural-encodings)
5. [GraphGPS Architecture (Phase 1)](#5-graphgps-architecture-phase-1)
6. [Differential Attention Theory](#6-differential-attention-theory)
7. [Delta-GPS Architecture (Phase 2)](#7-delta-gps-architecture-phase-2)
8. [Training Protocol](#8-training-protocol)
9. [Benchmarks & Expected Results](#9-benchmarks--expected-results)
10. [Implementation Notes](#10-implementation-notes)
11. [References](#11-references)

---

## 1. Dataset: ZINC-12k

### What is ZINC?

ZINC is a free database of commercially available compounds for virtual screening. The **ZINC-12k** benchmark (`PyG.datasets.ZINC(subset=True)`) is a standard graph regression dataset widely used to evaluate graph learning models.

| Property | Value |
|---|---|
| **Total graphs** | 12,000 |
| **Train / Val / Test** | 10,000 / 1,000 / 1,000 |
| **Node feature** | Atom type — 28 integer categories |
| **Edge feature** | Bond type — 4 integer categories |
| **Target** | Penalized logP (continuous, regression) |
| **Task** | Graph-level regression |
| **Metric** | Mean Absolute Error (MAE, lower is better) |

### Target: Penalized logP

The regression target is the **penalized log-octanol-water partition coefficient**:

$$y = \log P(m) - \text{SA}(m) - \text{RingPenalty}(m)$$

where:
- $\log P$ measures lipophilicity (octanol–water partition coefficient)
- $\text{SA}$ is the synthetic accessibility score (penalises hard-to-synthesise molecules)
- $\text{RingPenalty}$ penalises large ring sizes (> 6 atoms)

Negative values are common (hydrophilic, synthesisable molecules). The distribution is roughly symmetric around zero.

### Graph Statistics

- **Atoms per molecule:** typically 15–38, median ≈ 23
- **Degree distribution:** peaks at degree 2 (linear chains, rings) — highly sparse
- **Atom types (28):** C, N, O, F, S, Cl, Br, etc. (encoded as integers 0–27)
- **Bond types (4):** single, double, triple, aromatic (encoded as integers 0–3)

These properties motivate the GraphGPS design: GINEConv captures local bond-level chemistry while global self-attention learns long-range functional group interactions without over-squashing.

---

## 2. Graph Neural Network Foundations

### Message Passing Neural Networks (MPNNs)

The standard GNN framework iterates:

$$h_i^{(l+1)} = \text{UPDATE}\!\left(h_i^{(l)},\; \text{AGG}_{j \in \mathcal{N}(i)}\!\left(\text{MSG}^{(l)}(h_i^{(l)}, h_j^{(l)}, e_{ij})\right)\right)$$

where $\mathcal{N}(i)$ is the set of neighbours, $e_{ij}$ are edge features, and $l$ is the layer index.

### GINEConv (Graph Isomorphism Network with Edge features)

Used as the **local branch** in GraphGPS and Delta-GPS:

$$h_i^{(l+1)} = \text{MLP}^{(l)}\!\left((1 + \varepsilon^{(l)}) \cdot h_i^{(l)} + \sum_{j \in \mathcal{N}(i)} \text{ReLU}\!\left(h_j^{(l)} + e_{ij}^{(l)}\right)\right)$$

- $\varepsilon$ is a learnable scalar (`train_eps=True`)
- Edge features are added to neighbour features before aggregation
- The 2-layer MLP after aggregation is a standard GIN design

**Expressiveness:** GIN is at least as powerful as the Weisfeiler-Leman graph isomorphism test (1-WL), the known theoretical limit for standard MPNNs.

### The Over-Squashing Problem

Standard MPNNs suffer from **over-squashing**: information from distant nodes must pass through bottlenecks in the graph, and exponentially many features are compressed into fixed-size vectors over $L$ hops. This limits the range of interactions a learned representation can capture.

Transformers address over-squashing by allowing every node to attend directly to every other node ($O(N^2)$ interactions), bypassing the graph topology for global communication.

---

## 3. Transformer Theory for Graphs

### Scaled Dot-Product Attention

The fundamental attention operation:

$$\text{Attn}(Q, K, V) = \text{softmax}\!\left(\frac{QK^T}{\sqrt{d_{\text{head}}}}\right) V$$

where:
- $Q = XW_Q$, $K = XW_K$, $V = XW_V$ — learned linear projections
- $d_{\text{head}} = d_{\text{model}} / H$ — per-head dimension (scaling factor prevents vanishing gradients in softmax)
- Output for each query is a weighted sum of values, with weights from query-key similarities

### Multi-Head Attention (MHA)

Run $H$ attention heads in parallel, each with independent $W_Q^h, W_K^h, W_V^h$:

$$\text{MHA}(X) = \text{Concat}(\text{Head}_1, \ldots, \text{Head}_H) W_O$$
$$\text{Head}_h = \text{Attn}(XW_Q^h, XW_K^h, XW_V^h)$$

Multiple heads allow the model to attend to different aspects simultaneously (e.g., one head to ring structures, another to functional groups).

### Transformer Layer Structure

```
Input X
   │
   ├── LayerNorm / BatchNorm
   │        │
   │    Self-Attention  (global)
   │        │
   │    Dropout
   │        │
   └──→ + (residual)
        │
   ├── LayerNorm / BatchNorm
   │        │
   │    Feed-Forward Network (FFN)
   │        │
   │    Dropout
   │        │
   └──→ + (residual)
        │
       X'
```

The FFN is typically 2 linear layers with non-linearity:

$$\text{FFN}(x) = W_2 \cdot \text{ReLU}(W_1 x + b_1) + b_2$$

### Attention Complexity

Standard attention is $O(N^2 d)$ per layer in both time and memory. For molecules with $N \leq 50$ nodes, this is fully tractable — which is why standard dense attention is used here without approximations.

### BatchNorm vs LayerNorm in Transformers

| Norm | Formula | Use case |
|---|---|---|
| **LayerNorm** | Normalise across feature dimension per sample | NLP Transformers (variable-length sequences) |
| **BatchNorm1d** | Normalise across batch dimension per feature | Vision / graph models with fixed-size domains |

GraphGPS uses **BatchNorm1d** in its GPS layers (`gt.batch_norm: True`), while original NLP Transformers use LayerNorm. BatchNorm has been found empirically more stable for graph tasks.

---

## 4. Positional & Structural Encodings

Transformers are permutation-equivariant by design (attention scores don't depend on node ordering). Graph structure information must be **explicitly injected** via positional or structural encodings.

### Random Walk Structural Encoding (RWSE)

Used in both Phase 1 and Phase 2. Gives each node a $k$-dimensional structural fingerprint:

$$\text{RWSE}(i) = \left[M^1_{ii},\; M^2_{ii},\; \ldots,\; M^k_{ii}\right]$$

where $M = D^{-1}A$ is the random-walk transition matrix and $M^t_{ii}$ is the probability of being back at node $i$ after $t$ steps of a random walk starting from $i$.

**Intuitions:**
- Node $i$ in a ring has a high $M^L_{ii}$ for $L$ = ring length (returns to start)
- Leaf nodes (degree 1) have higher return probabilities
- Dense clusters show elevated diagonal entries at short walk lengths

**Implementation:**
1. Build transition matrix $M = D^{-1}A$ (sparse)
2. Compute $M^1, M^2, \ldots, M^k$ iteratively: $M^{t+1} = M^t \cdot M$
3. Extract diagonal at each step: $\text{RWSE}[:, t] = \text{diag}(M^{t+1})$

**Original GraphGPS encoding pipeline:**
```
raw RWSE [N, 20] → BatchNorm1d(20) → Linear(20, 28) → [N, 28]
Atom type        → Embedding(28, 36)                → [N, 36]
                   Concatenate                       → [N, 64]
```

The RWSE is concatenated with the atom type embedding to form the initial node feature, with `dim_pe = 28` (PE dimension) and `hidden_dim - dim_pe = 36` (atom type dimension).

### Shortest-Path Distance (SPD) Bias

Used in Phase 2 (Delta-GPS). Adds a structural bias to the attention logits:

$$\tilde{A}_{ij} = \frac{Q_i K_j^T}{\sqrt{d}} + E_{\text{bias}}[\text{SPD}(i, j)]$$

where $E_{\text{bias}} \in \mathbb{R}^{(d_{\text{max}}+2) \times H}$ is a learned embedding table with one entry per SPD bucket (0, 1, …, `max_spd`, unreachable).

**Intuition:** Nodes at distance 1 (directly bonded) should attend differently from nodes at distance 3 (same ring). The SPD bias lets the model learn these patterns.

### Cycle Count Features (Optional, Phase 2)

Optional node-level features: for each node $i$, count the number of cycles of size 3, 4, 5, 6 it participates in, computed via:

$$\text{CycleCount}_k(i) = \frac{[A^k]_{ii}}{2k}$$

Ring membership is a crucial chemical descriptor — 6-membered rings (benzene) behave very differently from 5-membered rings (furan).

### Laplacian Positional Encodings (LapPE) — Not used here

An alternative to RWSE: eigenvectors of the graph Laplacian $L = D - A$. More expensive but carries different structural information (global topology). GraphGPS supports both; this project uses RWSE only.

---

## 5. GraphGPS Architecture (Phase 1)

### Overview

GPS (General, Powerful, Scalable graph Transformer) combines local MPNN with global Transformer in a parallel, residual fashion.

**Paper:** Rampášek et al., *Recipe for a General, Powerful, Scalable Graph Transformer*, NeurIPS 2022.  
**Config:** [`configs/GPS/zinc-GPS+RWSE.yaml`](https://github.com/rampasek/GraphGPS/blob/main/configs/GPS/zinc-GPS%2BRWSE.yaml)

### Full Architecture Diagram

```
Input
  x [N, 1 int]       ──→  Embedding(28, 36)       ──→  h_atom [N, 36]
  RWSE [N, 20 float]  ──→  BN1d(20) → Linear(20,28) ──→  h_rwse [N, 28]
  edge_attr [E, 1 int] ─→  Embedding(4, 64)        ──→  h_bond [E, 64]

  h₀ = concat(h_atom, h_rwse)   [N, 64]  ← no extra projection needed

  ┌─────────────────── GPS Layer × 10 ───────────────────┐
  │                                                       │
  │   h_local  = GINEConv(h, edge_index, h_bond)         │
  │   h_global = MultiheadAttention(h, key_pad_mask)     │
  │                                                       │
  │   h  = h + h_local + Dropout(h_global)               │
  │   h  = BatchNorm1d(h)            ← norm1             │
  │                                                       │
  │   h  = h + FFN(h)                                    │
  │   h  = BatchNorm1d(h)            ← norm2             │
  └───────────────────────────────────────────────────────┘

  h_graph = global_add_pool(h, batch)      [B, 64]

  ── Post-MP Head (san_graph, layers_post_mp=3) ──────────
  Linear(64,64) → BN1d(64) → ReLU
  Linear(64,64) → BN1d(64) → ReLU
  Linear(64, 1)
  ──────────────────────────────────────────────────────────
  ŷ   [B]
```

### GPS Layer Equation

$$h_i^{(l+1)} = \text{BN}\!\left(h_i^{(l)} + \underbrace{\text{GINEConv}^{(l)}(h_i^{(l)})}_{\text{local}} + \underbrace{\text{MHSA}^{(l)}(h_i^{(l)})}_{\text{global}}\right)$$

$$h_i^{(l+1)} \leftarrow \text{BN}\!\left(h_i^{(l+1)} + \text{FFN}^{(l)}\!\left(h_i^{(l+1)}\right)\right)$$

### Why Run Local and Global in Parallel?

- **Sequential** (MPNN then Transformer): risks over-reliance on one stream
- **Parallel** (simultaneous): both streams see the same $h^{(l)}$ and their outputs are summed, allowing each to specialise without interference
- Residual connections ensure gradient flow through both paths

### Exact Hyperparameters (Official YAML)

| Parameter | Value | YAML key |
|---|---|---|
| `hidden_dim` | 64 | `gt.dim_hidden` |
| `num_layers` | 10 | `gt.layers` |
| `num_heads` | 4 | `gt.n_heads` |
| `dropout` | 0.0 | `gt.dropout` |
| `attn_dropout` | **0.5** | `gt.attn_dropout` |
| Norm | **BatchNorm1d** | `gt.batch_norm: True` |
| FFN activation | **ReLU** | `gnn.act: relu` |
| RWSE `dim_pe` | 28 | `posenc_RWSE.dim_pe` |
| RWSE raw norm | BatchNorm | `posenc_RWSE.raw_norm_type` |
| `batch_size` | 32 | `train.batch_size` |
| `lr` | 1e-3 | `optim.base_lr` |
| `weight_decay` | 1e-5 | `optim.weight_decay` |
| `epochs` | **2000** | `optim.max_epoch` |
| `lr_warmup_epochs` | **50** | `optim.num_warmup_epochs` |
| Scheduler | cosine+warmup | `optim.scheduler` |
| Readout | 3-layer MLP+BN | `gnn.head: san_graph` |
| Pooling | global_add_pool | `model.graph_pooling: add` |
| Loss | L1 (MAE) | `model.loss_fun: l1` |
| Grad clip | yes | `optim.clip_grad_norm: True` |

> Note: early work (500 epochs, attn_dropout=0.0) can still converge but typically to MAE ≈ 0.09–0.12 vs the paper's ≈ 0.070.

---

## 6. Differential Attention Theory

### Motivation

Standard softmax attention produces an **attention map** $A \in [0,1]^{N \times N}$ that can be noisy — many entries are diffuse (near-uniform), encoding global background structure rather than task-relevant relationships. For molecules, this "background" often reflects common scaffolds (e.g., benzene rings, carbon chains) rather than the functional groups that differentiate properties.

**Core idea:** Compute two attention maps ($A_1$: signal, $A_2$: noise) and subtract them:

$$A_{\text{diff}} = A_1 - \lambda \cdot A_2$$

This is a **learnable high-pass filter** — if $A_2$ learns to encode structural scaffold patterns, $A_{\text{diff}}$ amplifies task-relevant divergences from the scaffold baseline.

### Differential Attention (per head)

Given input $X \in \mathbb{R}^{N \times d}$, for each head $h$:

**Signal Map:**
$$A_1 = \text{softmax}\!\left(\frac{Q_1 K_1^T}{\sqrt{d_h}} + E_{\text{bias}}\right)$$

**Noise Map:**
$$A_2 = \text{softmax}\!\left(\frac{Q_2 K_2^T}{\sqrt{d_h}} + E_{\text{bias}}\right)$$

**Differential Map:**
$$A_{\text{diff}} = A_1 - \lambda \cdot A_2$$

**Output:**
$$\text{Head}_h = (1 - \lambda_{\text{init}}) \cdot \text{sub-LN}(A_{\text{diff}} \cdot V)$$

where $\text{sub-LN}$ is a sub-LayerNorm applied within each head.

### Lambda Reparameterisation

A naive scalar $\lambda$ leads to training instability (gradient explosions when $\lambda \approx 1$ makes $A_{\text{diff}}$ near-zero). The stability reparameterisation uses learnable vectors $\lambda_{q1}, \lambda_{k1}, \lambda_{q2}, \lambda_{k2} \in \mathbb{R}^{d_h}$:

$$\lambda = \exp(\lambda_{q1} \cdot \lambda_{k1}) - \exp(\lambda_{q2} \cdot \lambda_{k2}) + \lambda_{\text{init}}$$

**Properties:**
- The exp-difference form guarantees $\lambda > 0$ (noise map is always subtracted, not added)
- $\lambda_{\text{init}} = 0.8$ ensures the noise subtraction is active from the start
- The dot product inside exp allows $\lambda$ to vary per-head (different heads can learn different levels of noise filtering)

### The $(1 - \lambda_{\text{init}})$ Scaling

The output is scaled down by $(1 - \lambda_{\text{init}}) = 0.2$ to compensate for the fact that $A_{\text{diff}}$ has smaller magnitude than $A_1$ alone (we removed the noise component). This keeps activations in a stable range.

### Analogy: Signal Processing

In signal processing, a high-pass filter removes low-frequency (background) components. Here:
- $A_1$: raw attention = signal + noise
- $A_2$: noise attention ≈ background scaffold structure
- $A_1 - \lambda A_2$: filtered attention = signal above the baseline

---

## 7. Delta-GPS Architecture (Phase 2)

### Motivation

GraphGPS uses standard MHSA as the global branch. Delta-GPS replaces this with **Differential Graph Attention** to:

1. Filter out common molecular scaffolds (ring structures, carbon chains) from the attention maps
2. Inject structural SPD bias for graph-aware positional information
3. Regularise via an auxiliary scaffold loss that explicitly trains $A_2$ to represent adjacency

### Full Architecture

```
Input
  x [N, 1 int]        ──→  Embedding(28, 36)              ──→  h_atom [N, 36]
  RWSE [N, 20 float]  ──→  BN1d(20) → Linear(20,28)        ──→  h_rwse [N, 28]
  edge_attr [E, 1 int] ─→  Embedding(4, 64)               ──→  h_bond [E, 64]
  SPD [N, N int]       ──→  Embedding(max_spd+2, H)        ──→  E_bias [B,H,N,N]

  h₀ = concat(h_atom, h_rwse)    [N, 64]

  ┌────────────────── Delta-GPS Layer × 10 ──────────────────┐
  │                                                           │
  │  h_local = GINEConv(h, edge_index, h_bond)               │
  │                                                           │
  │  ── Differential Graph Attention ────────────────────     │
  │  Q1,K1 = proj(h)       → signal attentions               │
  │  Q2,K2 = proj(h)       → noise  attentions               │
  │  V      = proj(h)       → values                         │
  │                                                           │
  │  A1 = softmax((Q1K1ᵀ/√d) + E_bias[SPD])                  │
  │  A2 = softmax((Q2K2ᵀ/√d) + E_bias[SPD])                  │
  │  λ  = exp(λq1·λk1) - exp(λq2·λk2) + λ_init              │
  │                                                           │
  │  A_diff = A1 - λ·A2                                       │
  │  h_global = (1-λ_init) · sub-LN(A_diff·V) → out_proj     │
  │  ─────────────────────────────────────────────            │
  │                                                           │
  │  h  = h + h_local + Dropout(h_global)                    │
  │  h  = BatchNorm1d(h)                                      │
  │  h  = h + FFN(h)                                          │
  │  h  = BatchNorm1d(h)                                      │
  └───────────────────────────────────────────────────────────┘

  h_graph = global_add_pool(h, batch)   [B, 64]

  ── Post-MP Head ────────────────────────────────────────────
  Linear→BN→ReLU → Linear→BN→ReLU → Linear(1)
  ŷ  [B]
```

### Auxiliary Scaffold Loss

The noise attention head $A_2$ is regularised to approximate the adjacency matrix:

$$\mathcal{L}_{\text{scaffold}} = \frac{1}{BL} \sum_b \sum_l \|A_2^{(l,b)} - A_{\text{adj}}^{(b)}\|_F$$

where $A_{\text{adj}}^{(b)}$ is the adjacency matrix of graph $b$ (averaged over heads).

**Intuition:** The adjacency matrix encodes the direct bond structure (the molecular scaffold). Forcing $A_2 \approx A_{\text{adj}}$ trains the noise head to represent immediate connectivity, so $A_1 - \lambda A_2$ captures **above-scaffold** interactions — the longer-range functional group effects.

**Total loss:**

$$\mathcal{L} = \mathcal{L}_{\text{L1}} + w_{\text{scaffold}} \cdot \mathcal{L}_{\text{scaffold}}$$

with $w_{\text{scaffold}} = 0.1$.

### SPD Structural Bias Detail

The SPD matrix $D \in \mathbb{Z}^{N \times N}$ is computed once per graph and cached. During the forward pass:

1. Pack block-diagonal `data.spd` into dense `[B, max_N, max_N]`
2. Clip to `[0, max_spd+1]` (unreachable nodes → bucket `max_spd+1`)
3. Look up `spd_bias_embed[D[b,i,j]]` → per-head bias scalar
4. Add to both $A_1$ and $A_2$ logits before softmax

This biases attention toward chemically meaningful distances (e.g., bonds d=1, same ring d≤6) without hard-coding structure.

### Delta-GPS Hyperparameters

All GPS base hyperparameters match the official YAML. Delta-GPS specific:

| Parameter | Value | Notes |
|---|---|---|
| `lambda_init` | 0.8 | Initial noise subtraction strength |
| `max_spd` | 5 | SPD clip / number of buckets |
| `use_cycle_counts` | False | Optional ring count features |
| `use_rmsnorm` | False | BatchNorm1d by default |
| `use_scaffold_loss` | True | Auxiliary adjacency regularisation |
| `scaffold_loss_weight` | 0.1 | Relative weight in total loss |

---

## 8. Training Protocol

### Optimizer: AdamW

$$\theta_{t+1} = \theta_t - \alpha \cdot \frac{\hat{m}_t}{\sqrt{\hat{v}_t} + \epsilon} - \alpha \cdot \lambda_{\text{wd}} \cdot \theta_t$$

- Adam with decoupled weight decay ($\lambda_{\text{wd}} = 10^{-5}$)
- Weight decay acts directly on parameters (not on gradient-scaled updates)
- `lr = 1e-3`, `weight_decay = 1e-5` (matching `optim.*` in official YAML)

### Learning Rate Scheduler: Linear Warmup + Cosine Decay

$$\text{lr}(t) = \begin{cases} \alpha_{\max} \cdot \frac{t}{t_{\text{warmup}}} & t < t_{\text{warmup}} \\ \alpha_{\min} + \frac{1}{2}(\alpha_{\max} - \alpha_{\min})\!\left(1 + \cos\!\frac{\pi(t - t_{\text{warmup}})}{T - t_{\text{warmup}}}\right) & t \geq t_{\text{warmup}} \end{cases}$$

- **Warmup:** 50 epochs (linear ramp from 0 to `lr_max = 1e-3`)
- **Cosine decay:** remaining 1950 epochs (down to `lr_min = 1e-6`)
- **Total:** 2000 epochs

**Why warmup?** In the early stages of training, random parameters produce high-variance gradients. A slow start prevents large, destabilising updates to the embedding layers and attention projections.

### Loss Function

**Primary:** L1 loss (equivalent to MAE), which is robust to outliers and directly optimises the evaluation metric:

$$\mathcal{L}_{\text{L1}} = \frac{1}{B}\sum_b |\hat{y}_b - y_b|$$

**Why L1 over MSE?** MSE squares large errors and is sensitive to outliers. L1 is a standard choice for molecular regression where the penalised logP target can have heavy-tailed outliers.

### Gradient Clipping

```python
torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
```

Prevents gradient explosions, especially important in Differential Attention where $A_{\text{diff}}$ can be close to zero in early training.

### Best Checkpoint Strategy

The model is checkpointed whenever `val_MAE < best_val_MAE`. Final test evaluation uses the best validation checkpoint (not the last epoch checkpoint), preventing overfitting evaluation.

### Batch Strategy: Per-Graph Dense Batching

Unlike typical sequence Transformers (uniform length), molecular graphs have variable numbers of nodes. Two approaches:

1. **PyG `to_dense_batch`** (Phase 1): packs graphs into `[B, max_N, dim]`, creates boolean padding mask, and uses `nn.MultiheadAttention`
2. **Manual dense packing** (Phase 2 DiffAttn): explicit `[B, H, max_N, d]` packs with `scatter/gather` ops, needed for the two-stream differential computation and SPD bias injection

---

## 9. Benchmarks & Expected Results

### ZINC-12k Published Results

| Model | Test MAE | Parameters | Notes |
|---|---|---|---|
| GIN | 0.526 | ~100k | Baseline MPNN |
| PNA (2020) | 0.142 | ~300k | Multi-aggregation MPNN |
| DGN (2020) | 0.168 | ~110k | Directional GNN |
| SAN (2021) | 0.139 | ~500k | Spectral attention |
| **GPS+RWSE (2022)** | **0.070** | **~424k** | **Phase 1 target** |
| Exphormer (2023) | 0.069 | ~400k | Sparse Transformer |
| GRIT (2023) | 0.059 | ~440k | Graph inductive bias |

*Source: GraphGPS paper (Table 2) and follow-up benchmarks on ZINC-12k.*

### Delta-GPS Expected Outcomes

Delta-GPS is a research extension. Expected performance depending on tuning:

| Configuration | Expected Val MAE |
|---|---|
| GPS baseline (exact config) | ≈ 0.070–0.075 |
| Delta-GPS (scaffold loss ON) | ≈ 0.065–0.075 |
| Delta-GPS (cycles + SPD) | ≈ 0.060–0.075 |

> The auxiliary scaffold loss and SPD bias are hypotheses — gains depend on the degree to which differential attention successfully separates scaffold vs functional-group patterns.

### Quick Smoke Test

Set `epochs = 200` in CONFIG to verify convergence before committing to the full 2000-epoch run. A healthy run should show:
- Train MAE dropping below 0.10 by epoch 100
- Val MAE following train MAE within ~0.02
- No NaN losses (which would indicate attention collapse)

---

## 10. Implementation Notes

### Repository Structure

```
DeltaGPS/
├── Phase0_EDA.ipynb                          ← Dataset exploration
├── Phase1_GraphGPS_Baseline.ipynb            ← Exact GPS replication
├── Phase2_DeltaGPS.ipynb                     ← Delta-GPS extension
├── DeltaGPS_Reference.md                     ← This document
├── torch_scatter-2.1.2-cp312-cp312-linux_x86_64.whl
├── torch_sparse-0.6.18-cp312-cp312-linux_x86_64.whl
├── torch_cluster-1.6.3-cp312-cp312-linux_x86_64.whl
└── torch_spline_conv-1.2.2-cp312-cp312-linux_x86_64.whl
```

### Installing PyG Extensions from Local `.whl` Files

The `.whl` files are pre-built for **Python 3.12 on Linux x86_64**. Install order matters (torch_sparse depends on torch_scatter):

```bash
pip install torch_geometric
pip install torch_scatter-2.1.2-cp312-cp312-linux_x86_64.whl
pip install torch_sparse-0.6.18-cp312-cp312-linux_x86_64.whl
pip install torch_cluster-1.6.3-cp312-cp312-linux_x86_64.whl
pip install torch_spline_conv-1.2.2-cp312-cp312-linux_x86_64.whl
```

> On **Windows** or **macOS** you need differently built wheels. On cloud platforms (Colab, Kaggle) with matching PyTorch version, the whl approach works directly.

### Key Deviations from Custom Code vs Official Repo

| Aspect | Official GraphGPS repo | This notebook |
|---|---|---|
| Framework | Hydra + PyG graphgym | Pure PyTorch + PyG |
| Config system | YAML configs | Python `dict` |
| MHSA implementation | `nn.MultiheadAttention` | `nn.MultiheadAttention` (Phase 1), manual split-head (Phase 2) |
| RWSE raw norm | BatchNorm | BatchNorm (replicated) |
| Atom encoder dim | `hidden_dim - dim_pe = 36` | 36 (replicated) |
| BatchNorm in layers | BatchNorm1d | BatchNorm1d (replicated) |
| LR scheduler | custom cosine+warmup | `LambdaLR` implementation |
| Logging | WandB | console + matplotlib |

### Data Caching

Both `ZINC` and the `pre_transform` (RWSE, SPD) are cached on disk under `data/ZINC/`:

```
data/ZINC/raw/         ← downloaded ZINC files
data/ZINC/processed/   ← pre-transformed graph objects
```

If you change the `pre_transform` (e.g., add `CycleCountTransform`), delete `data/ZINC/processed/` to force recomputation.

### Memory Considerations

The SPD transform stores an `[N, N]` int64 matrix per graph. For ZINC with max ~38 nodes, this is small (~1.1 KB/graph, ~11 MB total). For larger graphs, SPD storage can become prohibitive.

### Reproducibility

Both notebooks call `seed_everything(42)` which fixes:
- Python `random`
- NumPy random
- PyTorch random (CPU + CUDA)
- cuDNN deterministic mode

Note: `torch.backends.cudnn.deterministic = True` may reduce GPU throughput by ~5–10%.

---

## 11. References

1. **GraphGPS:** Rampášek, L., Galkin, M., Dwivedi, V. P., Luu, A. T., Wolf, G., & Beaini, D. (2022). *Recipe for a General, Powerful, Scalable Graph Transformer.* NeurIPS 2022. [[Paper]](https://arxiv.org/abs/2205.12454) [[Code]](https://github.com/rampasek/GraphGPS)

2. **Differential Transformer:** Ye, T., et al. (2024). *Differential Transformer.* [[Paper]](https://arxiv.org/abs/2410.05258)

3. **GIN / GINE:** Xu, K., Hu, W., Leskovec, J., & Jegelka, S. (2019). *How Powerful are Graph Neural Networks?* ICLR 2019. [[Paper]](https://arxiv.org/abs/1810.00826)

4. **Attention is All You Need:** Vaswani, A., et al. (2017). *Attention Is All You Need.* NeurIPS 2017. [[Paper]](https://arxiv.org/abs/1706.03762)

5. **RWSE / LapPE:** Dwivedi, V. P., et al. (2022). *Graph Neural Networks with Learnable Structural and Positional Representations.* ICLR 2022. [[Paper]](https://arxiv.org/abs/2110.07875)

6. **Over-Squashing in GNNs:** Alon, U., & Yahav, E. (2021). *On the Bottleneck of Graph Neural Networks and Its Practical Implications.* ICLR 2021. [[Paper]](https://arxiv.org/abs/2006.05205)

7. **PNA:** Corso, G., et al. (2020). *Principal Neighbourhood Aggregation for Graph Nets.* NeurIPS 2020. [[Paper]](https://arxiv.org/abs/2004.05718)

8. **ZINC benchmark:** Irwin, J. J., et al. *ZINC: A Free Tool to Discover Chemistry for Biology.* J. Chem. Inf. Model. 2012. [[Dataset via PyG]](https://pytorch-geometric.readthedocs.io/en/latest/generated/torch_geometric.datasets.ZINC.html)

---

*Last updated: February 2026. Configuration verified against [GraphGPS commit history](https://github.com/rampasek/GraphGPS) and `configs/GPS/zinc-GPS+RWSE.yaml`.*
