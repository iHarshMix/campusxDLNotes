# 🤖 Transformers — Master Map of Content (Videos 71–84)

**Source**: CampusX — 100 Days of Deep Learning  
**Prerequisite**: [[S00 - Seq2Seq & Attention MOC]] — Attention mechanism must be clear first  
**Tags**: #transformer #self-attention #positional-encoding #multi-head-attention #BERT #GPT

---

## 📁 Folder Structure

```
Transformers/
│
├── T00 - Transformers Master MOC.md          ← you are here
│
├── T1 - Foundation (71-73)/
│   ├── T1 - Batch MOC.md
│   ├── T01 - Introduction to Transformers.md
│   ├── T02 - What is Self Attention.md
│   └── T03 - Self Attention with Code.md
│
├── T2 - Self Attention Deep Dive (74-76)/
│   ├── T2 - Batch MOC.md
│   ├── T04 - Scaled Dot Product Attention.md
│   ├── T05 - Self Attention Geometric Intuition.md
│   └── T06 - Why is it called Self Attention.md
│
├── T3 - Transformer Components (77-79)/
│   ├── T3 - Batch MOC.md
│   ├── T07 - Multi-Head Attention.md
│   ├── T08 - Positional Encoding.md
│   └── T09 - Layer Normalization.md
│
├── T4 - Full Architecture & Inference (80-84)/
│   ├── T4 - Batch MOC.md                     ← breakdown already done
│   ├── T10 - Transformer Encoder Architecture.md
│   ├── T11 - Masked Self Attention.md
│   ├── T12 - Cross Attention in Transformers.md
│   ├── T13 - Transformer Decoder Architecture.md
│   └── T14 - Transformer Inference.md
│
└── _Reference/
    ├── T-Revision Summary.md
    └── T-Interview Questions.md
```

---

## 📌 Full Learning Flow

| Batch | # | Note | Core Idea | Video |
|-------|---|------|-----------|-------|
| **T1** | 1 | [[T01 - Introduction to Transformers]] | Why Transformers; what's wrong with LSTM+Attention | 71 |
| **T1** | 2 | [[T02 - What is Self Attention]] | Concept of attending to your own sequence | 72 |
| **T1** | 3 | [[T03 - Self Attention with Code]] | Q, K, V matrices; full math + implementation | 73 |
| **T2** | 4 | [[T04 - Scaled Dot Product Attention]] | Why divide by √d; softmax saturation | 74 |
| **T2** | 5 | [[T05 - Self Attention Geometric Intuition]] | Visualising attention in vector space | 75 |
| **T2** | 6 | [[T06 - Why is it called Self Attention]] | Self vs cross attention; vs Luong attention | 76 |
| **T3** | 7 | [[T07 - Multi-Head Attention]] | Parallel attention heads; concatenation + projection | 77 |
| **T3** | 8 | [[T08 - Positional Encoding]] | Sine/cosine encoding; why order must be injected | 78 |
| **T3** | 9 | [[T09 - Layer Normalization]] | LayerNorm vs BatchNorm; why Transformers use LayerNorm | 79 |
| **T4** | 10 | [[T10 - Transformer Encoder Architecture]] | Full encoder stack: MHA + Add&Norm + FFN | 80 |
| **T4** | 11 | [[T11 - Masked Self Attention]] | Causal masking; why decoder can't see future tokens | 81 |
| **T4** | 12 | [[T12 - Cross Attention in Transformers]] | Q from decoder, K/V from encoder | 82 |
| **T4** | 13 | [[T13 - Transformer Decoder Architecture]] | Full decoder stack assembly | 83 |
| **T4** | 14 | [[T14 - Transformer Inference]] | Autoregressive generation; encoder once, decoder loops | 84 |

---

## 🗺️ Concept Map

```
Problem: LSTM + Attention is sequential → can't parallelize
              │
              ▼
    TRANSFORMERS (2017) — "Attention Is All You Need"
    Remove LSTM entirely. Use only Attention + Dense layers.
              │
    ┌─────────┴──────────────────────────────────┐
    │                                            │
ENCODER SIDE                              DECODER SIDE
    │                                            │
Input tokens                            Output tokens (autoregressive)
    ↓                                            ↓
Embedding + Positional Encoding [T08]   Embedding + Positional Encoding [T08]
    ↓                                            ↓
┌─── N × ──────────────┐         ┌───── N × ─────────────────────────┐
│ Multi-Head            │         │ Masked Self-Attention [T11]        │
│ Self-Attention [T07]  │         │         ↓                         │
│         ↓             │         │ Add & Norm [T09]                  │
│ Add & Norm [T09]      │         │         ↓                         │
│         ↓             │         │ Cross-Attention [T12]             │
│ FFN [T10]             │         │ (Q←decoder, K/V←encoder output)  │
│         ↓             │         │         ↓                         │
│ Add & Norm [T09]      │         │ Add & Norm [T09]                  │
└───────────────────────┘         │         ↓                         │
    ↓                             │ FFN [T10]                         │
Encoder output                    │         ↓                         │
(K and V for Cross-Attn) ────────►│ Add & Norm [T09]                  │
                                  └───────────────────────────────────┘
                                           ↓
                                    Linear + Softmax
                                           ↓
                                    Output word
```

---

## ⚡ Key Equations at a Glance

**Self-Attention**:
```
Q = X·Wq,   K = X·Wk,   V = X·Wv

Attention(Q, K, V) = softmax( Q·Kᵀ / √d_k ) · V
```

**Multi-Head Attention**:
```
head_i = Attention(Q·Wq_i, K·Wk_i, V·Wv_i)
MultiHead(Q,K,V) = concat(head_1,...,head_h) · Wo
```

**Positional Encoding**:
```
PE(pos, 2i)   = sin( pos / 10000^(2i/d_model) )
PE(pos, 2i+1) = cos( pos / 10000^(2i/d_model) )
```

**Layer Normalization**:
```
LN(x) = γ · (x - μ) / (σ + ε) + β
```

---

## 🔗 Batch Sub-MOCs

| Batch | Sub-MOC | Videos | Status |
|-------|---------|--------|--------|
| T1 | [[T1 - Batch MOC]] | 71–73 | ⏳ pending transcripts |
| T2 | [[T2 - Batch MOC]] | 74–76 | ⏳ pending transcripts |
| T3 | [[T3 - Batch MOC]] | 77–79 | ⏳ pending transcripts |
| T4 | [[T4 - Batch MOC]] | 80–84 | ⏳ pending transcripts |

---

## 🔭 Prerequisites & What Comes After

**Must know before starting**:
- [[S03 - Attention Mechanism]] — attention weights, alignment scores
- [[S04 - Bahdanau vs Luong Attention]] — Luong dot-product → Self-Attention derives from it
- [[L00 - LSTM-GRU Module MOC]] — why sequential processing is a bottleneck

**What comes after**:
- BERT — Encoder-only Transformer + masked language modeling
- GPT — Decoder-only Transformer + causal language modeling
- Fine-tuning pre-trained Transformers
