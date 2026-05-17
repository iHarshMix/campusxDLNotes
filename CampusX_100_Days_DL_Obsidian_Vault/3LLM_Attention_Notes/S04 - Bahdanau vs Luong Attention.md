# S04 — Bahdanau vs Luong Attention

**Module**: [[S00 - Seq2Seq & Attention MOC]]  
**Prev**: [[S03 - Attention Mechanism]]  
**Next**: [[S05 - Seq2Seq & Attention Revision Summary]]  
**Tags**: #attention #bahdanau #luong #additive #multiplicative #transformers

---

## Why Two Types of Attention?

[[S03 - Attention Mechanism]] established the idea: compute alignment score `e(i,j)` between encoder state `h(j)` and decoder state, then softmax → α → weighted sum → context vector.

The question left open: **exactly how to compute `e(i,j)`?**

Two researchers gave two different answers:
- **Bahdanau (2015)**: Use a small feedforward neural network — *Additive Attention*
- **Luong (2015)**: Use a dot product — *Multiplicative Attention*

> Studying both carefully is essential — **Self-Attention in Transformers is directly derived from Luong's dot-product idea**.

---

## Shared Foundation

Both methods share the same outer structure:

```
c(i) = Σⱼ [ α(i,j) · h(j) ]          ← weighted sum of encoder states

[for all j α(i,1)] = softmax([for all j e(i,j)] )      ← normalize scores to probabilities
```

The **only difference** is how `e(i,j)` is computed and which decoder state is used.

---

## Bahdanau Attention (Additive)
![[04 Bandhaeu attention architecture.webp|264]]
**Scoring function** — a small feedforward ANN:

$$e(i,j) =  \tanh\!\bigl(W \cdot [s(i-1)\,;\,h(j)] + b\bigr) \cdot V$$

- `[s(i-1) ; h(j)]` = **concatenation** of previous decoder state and encoder hidden state
- `W` = weight matrix (learned), maps concat vector to hidden layer
- `V` = weight vector (learned), maps hidden to scalar
- `tanh` = activation inside the alignment ANN

**Which decoder state**: `s(i-1)` — the **previous** (not current) decoder hidden state.

![[04 ban input matrix.webp|454]]
![[04 bhandanau ANN.png|454]]
![[04 bhandanau Softmax.webp|454]]
### Step-by-Step (Decoder step 1, 4 encoder states)

```
Input ==matrix== i.e batch size is 4(number of hidden state of encoder):  
	stack [s0 ; h1], [s0 ; h2], [s0 ; h3], [s0 ; h4]
               shape: (4, 8)  if h and s each have dim 4
    input matrix= [ [s0 ; h1],
				    [s0 ; h2],
				    [s0 ; h3]
				    [s0 ; h4]] 4x8

Hidden layer:  (4,8) × W(8×3) = (4,3) → tanh → (4,3)
Output layer:  (4,3) × V(3×1) = (4,1)  → 4 scalars: e(1,1)..e(1,4)

Softmax:       α(1,j) = exp(e(1,j)) / Σ exp(e(1,k))

Context:       c1 = α(1,1)·h1 + α(1,2)·h2 + α(1,3)·h3 + α(1,4)·h4

Decoder input: { s0, y0 (<START>), c1 } → LSTM → "लाइट" + new state s1
```

> [!remember] The alignment ANN uses the **same weights W and V at every decoder time step** (time-distributed). Weights update only during backpropagation at the end of each sentence.

---

## Luong Attention (Multiplicative)

**Scoring function** — a simple dot product:

$$e(i,j) = s(i) \cdot h(j)$$

- No neural network, no learned parameters for scoring
- Just a dot product — naturally measures vector similarity

**Which decoder state**: `s(i)` — the **current** decoder hidden state (not previous).

![[04 Luoung Attention.png]]
### Key Architectural Difference in Flow

```
Bahdanau flow:
  attention scores computed BEFORE decoder LSTM step
  c(i) fed as INPUT to decoder LSTM
  { s(i-1), y(i-1), c(i) } → LSTM → output word

Luong flow:
  decoder LSTM runs FIRST
  then attention scores computed using the fresh s(i)
  c(i) CONCATENATED with s(i) — NOT fed to LSTM
  { s(i-1), y(i-1) } → LSTM → s(i)
                                 ↓
                         e(i,j) = s(i)·h(j) for each j
			                     ↓
                         α(i)= [α(i,j) for each j] Softmax layer
                                 ↓
                         c(i) = Σ α(i)·h(j) [softmax layer]
                                 ↓
                         ã(i) = concat[s(i) ; c(i)]
                                 ↓
                         Dense → Softmax → output word
```

### Step-by-Step (Decoder step 1)

```
Step 1: Run LSTM first
  { s0, y0 } → LSTM → s1

Step 2: Dot products
  e(1,1) = s1 · h1
  e(1,2) = s1 · h2
  e(1,3) = s1 · h3
  e(1,4) = s1 · h4

Step 3: Softmax → α(1,1)..α(1,4)

Step 4: Context vector
  c1 = Σ α(1,j)·h(j)

Step 5: Concatenate + output
  ã1 = [s1 ; c1]
  Feedforward → Softmax → "लाइट"
```

**Why dot product works as similarity**: High dot product = vectors point in similar directions = highly relevant. No extra parameters needed — simple, fast.

---

## Full Comparison Table

| Aspect | Bahdanau (Additive) | Luong (Multiplicative) |
|--------|--------------------|-----------------------|
| Also called | Additive Attention | Multiplicative / Dot-Product Attention |
| Year | 2015 | 2015 (after Bahdanau) |
| Alignment score `e(i,j)` | `V·tanh(W·[s(i-1);h(j)]+b)` — ANN | `s(i)·h(j)` — dot product |
| Decoder state used | `s(i-1)` — **previous** | `s(i)` — **current** |
| Context vector usage | Fed as **input** to decoder LSTM | **Concatenated** with LSTM output |
| Extra learned params | Yes — W and V matrices | No |
| Computational cost | Higher (ANN forward pass per pair) | Lower (just dot product) |
| Training speed | Slower | Faster |
| Performance | Good | Empirically better on NMT tasks |

---

## Equations Side by Side

**Bahdanau**:
```
e(i,j) = V · tanh( W · [s(i-1) ; h(j)] + b )
α(i,j) = softmax( e(i,j) )
c(i)   = Σⱼ α(i,j)·h(j)
Decoder input = { s(i-1), y(i-1), c(i) } → LSTM → output
```

**Luong**:
```
e(i,j) = s(i) · h(j)
α(i,j) = softmax( e(i,j) )
c(i)   = Σⱼ α(i,j)·h(j)
ã(i)   = concat[ s(i) ; c(i) ] → Dense → Softmax → output
```

---

## Connection to Transformers

> This is why this video exists — it's a direct bridge.

| Attention concept | Transformers equivalent |
|------------------|------------------------|
| Luong's dot product `s(i)·h(j)` | Query `Q` dot Key `K`: `Q·Kᵀ / √d` |
| Encoder hidden states `h(j)` | Key `K` and Value `V` matrices |
| Decoder state `s(i)` | Query `Q` matrix |
| Weighted sum `Σ α·h(j)` | `softmax(QKᵀ/√d)·V` |
| Bahdanau's learned ANN | Replaced by learned linear projections |

**Self-Attention** in Transformers is essentially Luong-style dot-product attention, applied so that every word attends to every other word in the *same* sequence — no separate encoder/decoder distinction.

> **Added Context**: The `√d` scaling factor in Transformers (dividing dot product by the square root of the dimension) was not in Luong's original formulation. It was added in the "Attention Is All You Need" paper to prevent dot products from growing too large in high dimensions, which would push softmax into saturation regions with near-zero gradients.
