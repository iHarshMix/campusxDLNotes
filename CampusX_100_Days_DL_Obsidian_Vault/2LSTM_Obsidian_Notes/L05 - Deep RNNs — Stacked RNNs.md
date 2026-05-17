# L05 — Deep RNNs / Stacked RNNs

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Prev**: [[L04 - GRU — Gated Recurrent Unit]]  
**Next**: [[L06 - Bidirectional RNN and BiLSTM]]  
**Tags**: #DeepRNN #StackedRNN #StackedLSTM #architecture

---

## What is a Deep RNN?

Just as stacking hidden layers (horizontally and increasing nodes vertically in each layer) in an ANN increases representational power, **stacking RNN layers vertically** creates a Deep (Stacked) RNN.

```
Single-layer RNN:
  Input → [RNN Layer] → Output

Deep RNN (2 layers):
  Input → [RNN Layer 1] → [RNN Layer 2] → Output
```
#note_stackedRNNs 
==Each layer processes the **output sequence** of the layer below it — not the raw input.==

---

## Architecture
![[Stacked RNN Architecture.webp]]
For a 2-layer Deep RNN on a 3-word sentence:

```
                t=1           t=2           t=3
               ┌─────┐       ┌─────┐       ┌─────┐
Layer 2:       │RNN 2│──────►│RNN 2│──────►│RNN 2│──► ŷ
               └──▲──┘       └──▲──┘       └──▲──┘   return_sequences= False
                  │             │             │
               ┌──┴──┐       ┌──┴──┐       ┌──┴──┐
Layer 1:       │RNN 1│──────►│RNN 1│──────►│RNN 1│   return_sequences= True
               └──▲──┘       └──▲──┘       └──▲──┘
                  │             │             │
                 x1             x2            x3
```

## Notations and Terminologies
![[Stacked RNN Notations and Terminologies.webp]]
![[Notation of each cell state in stacked RNN.webp]]
![[equation for cell at (t,l).webp]]
- **Time axis** → horizontal (same as standard RNN)
- **Depth axis** → vertical (new in Deep RNN)
- Each cell identified as `h(t, l)` — time step t, layer l

**Equation for cell at (t, l)**:
```
h(t,l) = tanh( W(l) · h(t-1, l)  +  U(l) · h(t, l-1)  +  b(l) )
used tanh because tanh is the default activation funciton inside an RNN cell
```
- `W(l)` — recurrent weight within this layer (previous time step)
- `U(l)` — weight from layer below (same time step) 
- ==Each layer has its **own W and U** — not shared across layers==

---

## Why Stacking Helps — Hierarchical Representation

Deep RNNs learn a hierarchy of features, mirroring how text naturally has structure:

```
Layer 1 (early)  →  word-level features
                     "love", "hate", "amazing", "terrible"

Layer 2 (middle) →  phrase/clause-level features
                     "audio is bad", "display is great"

Layer 3 (later)  →  sentence/document-level understanding
                     "Audio bad but display great → overall positive"
```

> ==Just like CNNs go from edges → textures → objects across layers, RNNs go from words → phrases → sentiment across layers.==

---

## Keras Code

```python
from tensorflow.keras.layers import Embedding, SimpleRNN, LSTM, GRU, Dense

# Deep SimpleRNN (for learning)
model = Sequential([
    Embedding(10000, 32),
    SimpleRNN(5, return_sequences=True),   # ← must be True for intermediate layers
    SimpleRNN(5, return_sequences=False),  # ← False on last hidden layer
    Dense(1, activation='sigmoid')
])

# Deep LSTM (recommended in practice)
model = Sequential([
    Embedding(10000, 32),
    LSTM(64, return_sequences=True),
    LSTM(64, return_sequences=False),
    Dense(1, activation='sigmoid')
])

# Deep GRU
model = Sequential([
    Embedding(10000, 32),
    GRU(64, return_sequences=True),
    GRU(64, return_sequences=False),
    Dense(1, activation='sigmoid')
])
```

---

## `return_sequences` Rule — Critical

| Layer | `return_sequences` | Why |
|-------|--------------------|-----|
| All intermediate RNN layers | **True** | Next RNN layer needs a sequence input at every time step |
| Last RNN layer | **False** (default) | Dense layer only needs the final output |

**What breaks if you forget?**  
If `return_sequences=False` on an intermediate layer, it passes only the last time step to the next layer. The second RNN then receives a single vector, not a sequence — it processes only 1 time step and loses all temporal structure.

---

## Parameter Count Example (IMDB, 2-layer SimpleRNN)

```python
Embedding(10000, 32, input_length=100)# 10000 × 32       = 320,000
SimpleRNN(5, return_sequences= True)  # 32×5 + 5×5 + 5   = 160+25+5 = 190
SimpleRNN(5)                          # 5×5  + 5×5 + 5   = 25+25+5  = 55
Dense(1, activation='sigmoid')        # 5×1  + 1         = 6
─────────────────────────────────────────────────────────────────
Total                                             = 320,251
```

Note: Layer 2's `input_size = 5` (= Layer 1's output), not 32.

---

## When to Use Deep RNNs

| Use | Why |
|-----|-----|
| ✅ Complex task (translation, speech) | Simple RNN baseline performs poorly |
| ✅ Large dataset available | More params need more data to generalize |
| ✅ Sufficient compute (GPU) | More layers = much longer training |
| ❌ Small dataset | Overfitting risk |
| ❌ Limited compute | Training time too high |
| ❌ Simple task | Single-layer is sufficient |

---

## Disadvantages

**1. Overfitting risk**  
More parameters → higher chance of memorizing training data.  
Fix: add `Dropout` between layers.

```python
from tensorflow.keras.layers import Dropout

model = Sequential([
    Embedding(10000, 32),
    LSTM(64, return_sequences=True),
    Dropout(0.3),
    LSTM(64),
    Dense(1, activation='sigmoid')
])
```

**2. Longer training time**  
Gradients must flow through both time and depth axes → more computation.  
GPU strongly recommended.

---

## Practical Recommendation

```
SimpleRNN stacking  → learning purposes only
Deep LSTM           → use in practice
Deep GRU            → use in practice (faster than LSTM)
```

==SimpleRNN still suffers from vanishing gradients even when stacked== — the problem doesn't go away just because you added layers. LSTM and GRU solve it at the cell level, so stacking them is stable and useful.

---

## Experiment Template

```python
# Run all 6 variants, compare val_accuracy:
models = {
    "Single SimpleRNN": [SimpleRNN(32)],
    "Deep SimpleRNN":   [SimpleRNN(32, return_sequences=True), SimpleRNN(32)],
    "Single LSTM":      [LSTM(32)],
    "Deep LSTM":        [LSTM(32, return_sequences=True), LSTM(32)],
    "Single GRU":       [GRU(32)],
    "Deep GRU":         [GRU(32, return_sequences=True), GRU(32)],
}
# Document results — this is how you build intuition
```
