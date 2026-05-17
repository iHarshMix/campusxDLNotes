# S03 — Attention Mechanism

**Module**: [[S00 - Seq2Seq & Attention MOC]]  
**Prev**: [[S02 - Encoder-Decoder Architecture]]  
**Next**: [[S04 - Bahdanau vs Luong Attention]]  
**Tags**: #attention #alignment #context-vector #seq2seq #NMT

---

## Why Attention Was Needed #imp

**Standard Encoder-Decoder has two problems**:

**Problem 1 — Encoder side**: Must compress the entire sentence into ONE fixed-length context vector. Works for short sentences, collapses beyond ~30 words. Early words get diluted (recency bias in LSTM).

**Problem 2 — Decoder side**: Same ==static context vector(since it is not changing over time)== is used at every decoder time step — regardless of which output word is being generated. The decoder has no way to focus on the relevant part of the input.

**Human analogy**: When translating a long text, humans don't memorize the whole thing then translate. They read progressively — eye focuses on the current region, ignores the rest. ==Attention brings this capability to the decoder.==



---
## The Core Idea

![[03 human analogy of attention.png|219]]
From Human Analogy- *wish it would be better if the context vector can be dynamic and we could have focused on the exact input on the encoder side to build that respective dynamic context vector*

**Standard Encoder-Decoder**:
```
Encoder → ONE context vector → Decoder uses it at EVERY step
```

**Attention-based Encoder-Decoder**:
```
Encoder → ALL hidden states {h1, h2, h3, h4} stored
Decoder → at EACH step i, ==computes== a DYNAMIC context vector c(i)
         c(i) = weighted sum of all encoder hidden states
         weights = how relevant each encoder state is right now
```

This means the decoder can "look at" any part of the input at any time.

---

## Notation Setup

```
Encoder hidden states:  h1, h2, h3, h4    (one per input word)
Decoder hidden states:  s0, s1, s2, s3    (s = "state" — paper notation)
Decoder inputs:         y0, y1, y2, y3    (via teacher forcing during training)
Attention context:      c1, c2, c3, c4    (new — one per decoder step)
```

**New addition to decoder input**: At each decoder step, instead of 2 inputs, now 3:
```
Standard:   { s(i-1),  y(i-1) }
Attention:  { s(i-1),  y(i-1),  c(i) }  ← c(i) is the new piece
```

---

## The Context Vector c(i)

$$c(i) = \sum_j \alpha(i,j) \cdot h(j)$$
A **weighted sum** of all encoder hidden states.

| Symbol | Meaning |
|--------|---------|
| `h(j)` | Encoder hidden state at step j |
| `α(i,j)` | Attention weight — how much h(j) contributes at decoder step i |
| `c(i)` | Resulting context vector for decoder step i |

**Properties of α(i,j)**:
- ==All positive (from softmax)==
- Sum to 1 across j for fixed i
- High α(i,j) → decoder "attends to" encoder word j when generating output word i

> [!note]- Softmax over Alignment Scores
> For decoder step $i$, first collect all alignment scores across encoder positions:
>
> $$
> \mathbf{e}_i =
> [e_{i,1}, e_{i,2}, \dots, e_{i,T_x}]
> $$
>
> Then apply softmax over this full vector:
>
> $$
> \boldsymbol{\alpha}_i = \text{softmax}(\mathbf{e}_i)
> $$
>
> This gives the attention-weight vector:
>
> $$
> \boldsymbol{\alpha}_i =
> [\alpha_{i,1}, \alpha_{i,2}, \dots, \alpha_{i,T_x}]
> $$
>
> where each element is:
>
> $$
> \alpha_{i,j}
> =
> \frac{\exp(e_{i,j})}
> {\sum_{k=1}^{T_x}\exp(e_{i,k})}
> $$
>
> Here, softmax is applied across all encoder positions for the fixed decoder step $i$.

**Example** (English → Hindi, 4 input words, 4 output words):
```
To generate "लाइट" (lights):  α(1,4) very high → h4 ("lights") dominates
To generate "बंद"  (off):      α(2,1), α(2,2) high → h1 ("turn"), h2 ("off") dominate
```

**Total α values** = (input length) × (output length) = 4 × 4 = **16 alignment scores**

---

## How α(i,j) Is Computed

**α(i,j) depends on**:
1. `h(j)` — which encoder state (which input word)
2. ==`s(i-1)` — previous decoder state (how much has been translated)==

In encoder–decoder attention, attention weight is calculated as:    

$$\alpha(i,j) = \frac{\exp(e(i,j))}{\sum_k \exp(e(i,k))}$$
  where:
$$  
e_{i,j} = f(s_{i-1}, h_j)  
$$

Where `e(i,j)` is the **alignment score** — a measure of compatibility between `h(j)` and `s(i-1)`.

**How to compute `e(i,j)`?** → Use a small neural network (the **alignment model**).

### Major question regarding `s(i-1)`

#### 1. Why `s(i-1)` at all?

Attention is NOT asking:
> "Which encoder word is generally important?"

It is asking:
> "Which encoder word is important **right now**, given what has already been generated?"

`s(i-1)` carries that "right now" — what has been translated so far and what the decoder needs next.

Without it, scores would only depend on `h(j)` → **attention becomes static** — same weights at every decoder step → decoder has no idea where to focus.

| Decoder Step | Needs to generate | Should attend to |
|---|---|---|
| Step 1 | "मैंने" | "I" |
| Step 2 | "सेब" | "apple" |
| Step 3 | "खाया" | "ate" |

Each step needs **different focus** → attention must be decoder-state-dependent.

#### 2. What if we use only `h(j)?  
  
If we calculate score as:  
  
$$  
e_{i,j} = a(h_j)  
$$  
  
then attention depends only on the encoder word.  
  
That means the attention score for each source word will be almost the same at every decoder step.  
  
#### Problem  
  
The decoder will not know where to focus while generating different target words.  
  
For example:  
  
| Decoder Step | Need to Generate | Should Attend To |  
|---|---|---|  
| Step 1 | “मैंने” | “I” |  
| Step 2 | “सेब” | “apple” |  
| Step 3 | “खाया” | “ate” |  
  
Translation needs changing focus at every step.  
So attention must depend on the decoder state.  
  
#### Key Idea  
  
$$  
\text{Without } s_{i-1}, \text{ attention becomes almost static.}  
$$  
  
But attention should be:  
  
$$  
\text{dynamic and decoder-step dependent.}  
$$
#### 3. Why `s(i-1)` and NOT `s(i)`?

Because `s(i)` does not exist yet when attention is computed. The flow is strictly:

$$s_{i-1} \;\rightarrow\; e_{i,j} \;\rightarrow\; \alpha_{i,j} \;\rightarrow\; c_i \;\rightarrow\; s_i$$

Using `s(i)` creates a **circular dependency**:



---

## ---
--- 

## The Alignment Model (Small ANN)

#imp==**The key insight**: Instead of manually choosing what function `(f)` to use, use an ANN — a universal function approximator. Let it learn the right similarity function from data.==

```
Input:  concatenation of [s(i-1), h(j)]
Output: e(i,j)  — a single scalar score

Structure: one hidden layer (tanh) + one output node
Trains: automatically via backpropagation alongside encoder and decoder
```
![[03 Attention Layer feed forward through time.png]]
> [!remember] The alignment ANN has its **own weight matrices** (W and V). These are not shared with the encoder or decoder LSTM. They are learned jointly during training via backpropagation through the entire architecture.

### Full Forward Pass — Decoder Step i (Example: i=2, printing "बंद")

Step 1 already produced "लाइट". Decoder state updated to s1.

```
Step 1 — Compute alignment scores e(i): [e(i,1), e(i,2), ..., e(i,T_x)]:

  For each encoder state h(j):
    input = [s1 ; h(j)]     ← concatenate
    pass through alignment ANN
    get e(2,j)
  similarly for all state encoders till T_x-
  e(2,1) = ANN([s1, h1])   ← "turn"
  e(2,2) = ANN([s1, h2])   ← "off"
  e(2,3) = ANN([s1, h3])   ← "the"
  e(2,4) = ANN([s1, h4])   ← "lights"

Step 2 — Softmax to get α:
  α(2,j) = softmax(e(2,j)) over all j
  → α(2,1), α(2,2) expected to be highest (turn off → बंद)

Step 3 — Compute context vector c2:
  c2 = α(2,1)·h1 + α(2,2)·h2 + α(2,3)·h3 + α(2,4)·h4

Step 4 — Feed into decoder LSTM:
  Inputs: { s1,  y1(="लाइट"),  c2 }
  Output: "बंद" + updated state s2
```

==Key: `h1, h2, h3, h4` stay **fixed** across all decoder steps — only `s(i-1)` changes, giving different α values each step.==

---

## Attention Architecture Diagram

```
Encoder:
  x1→[LSTM]→h1  x2→[LSTM]→h2  x3→[LSTM]→h3  x4→[LSTM]→h4

                   All h's stored ↓
                         ┌──────────────────────┐
                         │  Alignment Model     │
                         │  (small ANN)         │
                         │  input: [s(i-1);h(j)]│
                         │  output: e(i,j)      │
                         └──────────┬───────────┘
                                    ↓
                              Softmax → α(i,j)
                                    ↓
                         c(i) = Σ α(i,j)·h(j)
                                    ↓
Decoder:       {s(i-1), y(i-1), c(i)} → [LSTM] → output word i
```

---

## Does It Work? Empirical Evidence

**BLEU score vs sentence length** (from original Attention paper):

![[03 BLEU score and heat map of inpu and output words on alpha.png]]

```
Standard Encoder-Decoder:
  Short sentences (< 20 words):  BLEU ≈ 30
  Long sentences (> 40 words):   BLEU ≈ 10 (collapses)

Attention-based model:
  Short sentences: BLEU ≈ 30
  Long sentences:  BLEU ≈ 28 (stays stable) ✅
```

#note **Visualization**: The α weights can be plotted as a heatmap (input words × output words). The diagonal pattern shows the model learned correct word alignments — confirming attention is working as designed.

```
e.g. "European" → "européenne" : high α ✅
     "agreement" → "accord"   : high α ✅
     "area" → "zone"          : high α ✅
```

---

## Original Paper

**Paper**: *"Neural Machine Translation by Jointly Learning to Align and Translate"*  
**Authors**: Dzmitry Bahdanau, KyungHyun Cho, Yoshua Bengio (2015)

**Key detail from paper**: ==The encoder used a **Bidirectional LSTM** (not unidirectional).==
- Forward LSTM reads left → right
- Backward LSTM reads right → left
- Concatenate both → richer encoder hidden states for better alignment scores

See [[L06 - Bidirectional RNN and BiLSTM]] for BiLSTM mechanics.

---

## Limitation of Attention

Computing α(i,j) for every (i,j) pair = **O(N × M)** complexity where N = input length, M = output length.

For long documents this becomes very expensive. Plus, LSTM is still sequential — it processes one word at a time and cannot be parallelized.

Both issues are addressed by Transformers (Self-Attention with parallel processing).

> See [[S04 - Bahdanau vs Luong Attention]] for the two concrete implementations of the alignment score.



## Why `s(i-1)` in the Alignment Score?

$$e_{i,j} = a(s_{i-1},\ h_j)$$

| Symbol | Meaning |
|--------|---------|
| `h(j)` | Encoder hidden state — *information at source word j* |
| `s(i-1)` | Previous decoder hidden state — *decoder's current need* |
| `e(i,j)` | Alignment score — *how useful is source word j right now?* |

---



---

