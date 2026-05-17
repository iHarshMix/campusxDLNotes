# T4 — Full Transformer Architecture & Inference (Videos 80–84)

**Parent**: [[T00 - Transformers Master MOC]]  
**Prev Batch**: [[T3 - Batch MOC]]  
**Tags**: #transformer #encoder #decoder #masked-attention #cross-attention #inference

---

## What This Batch Covers

This is the **assembly batch**. Everything from T1, T2, T3 comes together here.

```
T1 → Self-Attention mechanism
T2 → Scaled + geometric understanding
T3 → Multi-head + Positional Encoding + LayerNorm (the components)
                    ↓
T4 → Assemble into full Encoder + Decoder → run Inference
```

---

## 📌 Notes in This Batch

| # | Note | Video | Core Idea |
|---|------|-------|-----------|
| 1 | [[T10 - Transformer Encoder Architecture]] | 80 | Full encoder block: Embedding → PE → N×(MHA + Add&Norm + FFN + Add&Norm) |
| 2 | [[T11 - Masked Self Attention]] | 81 | Causal masking with −∞; why decoder can't see future tokens during training |
| 3 | [[T12 - Cross Attention in Transformers]] | 82 | Q from decoder, K and V from encoder; bridge between encoder and decoder |
| 4 | [[T13 - Transformer Decoder Architecture]] | 83 | Full decoder block: Masked MHA → Cross-Attn → FFN, all with Add&Norm |
| 5 | [[T14 - Transformer Inference]] | 84 | Encoder runs once; decoder loops autoregressively until `<END>` |

---

## Note-Level Breakdown

### [[T10 - Transformer Encoder Architecture]] — Video 80
**One note — self-contained**

```
Sections:
  1. What goes into the encoder
     Input = token embeddings + positional encoding (added, not concatenated)

  2. One encoder block (the repeating unit):
     Multi-Head Self-Attention
           ↓
     Add & Norm  (residual connection + LayerNorm)
           ↓
     Feed-Forward Network (2 Dense layers, ReLU between)
           ↓
     Add & Norm

  3. Stacking N encoder blocks (N=6 in original paper)

  4. What the encoder outputs:
     One vector per input token — same sequence length as input
     This output becomes K and V for all decoder cross-attention layers

  5. Residual connections — what "Add" means, why critical for deep networks
```

---

### [[T11 - Masked Self Attention]] — Video 81
**One note — self-contained**

```
Sections:
  1. The problem:
     During training, decoder receives all target tokens at once (for parallelism)
     But it must NOT see future tokens — that's cheating (data leakage)

  2. The solution — causal mask:
     Replace future positions with −∞ before softmax
     After softmax: −∞ → 0, so future tokens get zero attention weight

  3. Mask matrix (lower triangular):
     Position 1 can see: [1]
     Position 2 can see: [1, 2]
     Position 3 can see: [1, 2, 3]
     etc.

  4. At inference: no mask needed
     Decoder generates one token at a time — no future tokens exist yet

  [!remember] Masking only applies to decoder SELF-attention
              Cross-attention has no mask — decoder freely attends to all encoder positions
```

---

### [[T12 - Cross Attention in Transformers]] — Video 82
**One note — self-contained**

```
Sections:
  1. What is Cross-Attention?
     Same formula as Self-Attention: softmax(Q·Kᵀ/√d)·V
     DIFFERENT source for Q vs K and V

  2. Where Q, K, V come from:
     Q  ← decoder's previous sub-layer output  (what decoder needs)
     K  ← encoder final output                  (what encoder knows)
     V  ← encoder final output                  (what encoder knows)

  3. Why this is the encoder-decoder bridge:
     Decoder "queries" the encoder's knowledge at every decoder step

  4. Connection back to [[S03 - Attention Mechanism]]:
     Same weighted-sum idea — s(i-1) is now Q, h(j) is now K and V

  [!remember] Encoder output is computed ONCE
              Then reused as K and V for ALL decoder layers at ALL decoder steps
```

---

### [[T13 - Transformer Decoder Architecture]] — Video 83
**One note — self-contained**

```
Sections:
  1. One decoder block (the repeating unit):
     Masked Multi-Head Self-Attention
           ↓
     Add & Norm
           ↓
     Cross-Attention (Q←decoder, K/V←encoder)
           ↓
     Add & Norm
           ↓
     Feed-Forward Network
           ↓
     Add & Norm

  2. Stacking N decoder blocks (N=6 in paper)

  3. Final output layer:
     Linear projection → vocab_size dimensions
     Softmax → probability over all words
     argmax → predicted word

  4. Full architecture diagram: encoder stack + decoder stack side by side
```

---

### [[T14 - Transformer Inference]] — Video 84
**One note — self-contained**

```
Sections:
  1. Training vs Inference comparison:
     Training:   parallel (all target tokens at once) + teacher forcing + masking
     Inference:  sequential (one token at a time) + no teacher forcing + no mask

  2. Step-by-step inference:
     Step 1: Run full encoder on input sentence ONCE → get encoder K, V
     Step 2: Feed <START> to decoder → predict first word
     Step 3: Append predicted word → feed back → predict next word
     Step 4: Repeat until <END> predicted

  3. KV Cache (Added Context):
     Encoder K, V don't need recomputing — cached after step 1
     Previous decoder states also cached for efficiency

  4. Greedy decoding vs Beam Search (Added Context):
     Greedy: take argmax at each step → fast, suboptimal
     Beam search: keep top-k candidates at each step → slower, better quality
```

---

## How the 5 Notes Connect

```
T10 (Encoder)
  └── produces encoder output → becomes K and V
                                        │
                                        ▼
T11 (Masked Self-Attn) ←── sits inside decoder block, position 1
T12 (Cross-Attention)  ←── sits inside decoder block, position 2 ← uses K,V from T10
                                        │
                                        ▼
T13 (Decoder Architecture)
  └── assembles T11 + T12 + FFN into full decoder
  └── stacks with T10 encoder into complete Transformer

T14 (Inference)
  └── shows the complete system running at test time
  └── encoder (T10) runs once, decoder (T13) loops
```

---

## `[!remember]` — T4 Batch Key Gotchas

> [!remember] **Residual connections (the "Add" in Add&Norm)**  
> `output = LayerNorm(x + sublayer(x))` — input is added to the sub-layer's output before normalizing. This shortcut lets gradients bypass the sub-layer entirely, making very deep stacks trainable.

> [!remember] **Masking only in decoder self-attention**  
> Cross-attention has NO mask. Decoder can see all encoder positions freely. Only decoder-to-decoder attention is masked.

> [!remember] **Encoder runs once; decoder loops**  
> At inference: one encoder pass for the whole input. One decoder pass per output token. Encoder K and V are cached and reused — never recomputed.

> [!remember] **Q, K, V sources in cross-attention**  
> Q = decoder | K = encoder | V = encoder  
> This is the ONE place in the Transformer where encoder and decoder communicate.
