# L02 — LSTM: The How (Architecture & Gates)

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Prev**: [[L01 - LSTM The What]]  
**Next**: [[L03 - LSTM Practical — Next Word Predictor]]  
**Tags**: #LSTM #gates #architecture #equations

---

## Building Blocks

Before the gates, understand what every symbol is.

![[01 LSTM High Level Architecture.png]]


### The Vectors![[02 Notations.png|544]]

| Symbol   | Name                              | Range   | Notes                                     |
| -------- | --------------------------------- | ------- | ----------------------------------------- |
| `x(t)`   | Current input                     | any     | Current word as vector; can differ in dim |
| `h(t-1)` | Previous hidden state             | (-1, 1) | Short-term memory                         |
| `c(t-1)` | Previous cell state               | any     | Long-term memory                          |
| `f(t)`   | Forget gate output                | (0, 1)  | Gate — how much of c(t-1) to keep         |
| `i(t)`   | Input gate output                 | (0, 1)  | Gate — filter for new info                |
| `C̃(t)`  | Input gate (Candidate cell state) | (-1, 1) | Proposed new long-term content            |
| `o(t)`   | Output gate output                | (0, 1)  | Gate — filter for h(t) from c(t)          |
| `c(t)`   | Current cell state                | any     | Updated long-term memory                  |
| `h(t)`   | Current hidden state              | (-1, 1) | Updated short-term memory / output        |

==**Iron rule**: All vectors except `x(t)` have the **exact same dimension** = number of hidden units of Yellow Boxes NN layers.==

---

### Pointwise Operations

```
⊗  = element-wise multiplication
⊕  = element-wise addition
tanh = element-wise tanh (applied to each element independently)

Example (dim=3):
  [4, 5, 6] ⊗ [1, 0, 1] = [4, 0, 6]   ← gate zeroing out middle value
  [4, 5, 6] ⊕ [1, 2, 3] = [5, 7, 9]
  tanh([0.5, -1.0, 2.0]) = [0.46, -0.76, 0.96] ← squishes each value to (-1, 1)
```

### Yellow Boxes (Neural Network Layers)

Each gate is a **fully connected layer** with:
- Input = concatenation of `[h(t-1), x(t)]`
- Activation = sigmoid (gates) or tanh (candidates)
- All gate layers have the **same number of nodes** = ==hidden units = dimension of all vectors except x(t) == 
- hidden units > is a ***hyperparameter***

---


![[02 LSTM Arch ip op.png|645]]
## Gate 1 — Forget Gate

**Job**: Decide what to erase from long-term memory `c(t-1)`.

#### [Stage-1] Calculate `f(t)`

![[02 Forget Gate.png|484]]


```
f(t) = σ( Wf · [h(t-1), x(t)] + bf )
```
where `[h(t-1), x(t)]` is concatenation. 
for e.g->
![[02 Forget Gate ft example.png|502]]
#### [Stage-2]   `f(t) ⊗ c(t-1)`

Then apply to cell state:
```
result = f(t) ⊗ c(t-1) 
f(t) and c(t-1) also has same dimension
```

**How it works:**
- `f(t) = 1` for a dimension → 100% of that info kept
- `f(t) = 0` for a dimension → 100% erased ("forgotten")
- Values in between → partial retention

**Story example**: When the king dies, the forget gate outputs values close to 0 for the "hero" dimension → that info is erased from `c(t)`.

---

## Gate 2 — Input Gate

**Job**: Decide what new information to write into `c(t)`.

#### Stage-1 

![[02 Input Gate Stage 1.png]]

Two parallel computations:

```
[Step-1] C̃(t) = tanh( Wc · [h(t-1), x(t)] + bc )  ← candidate: proposed new content (-1 to 1)
[Step-2] i(t) = σ( Wi · [h(t-1), x(t)] + bi )     ← filter: what's worth writing (0 to 1)
```

#### Stage-2

Combine them:
```
new content = i(t) ⊗ C̃(t)
```

**Why two steps?**  
`C̃(t)` proposes *everything* the current input suggests.  
`i(t)` filters *which parts* are actually worth adding.

**Story example**: New king arrives → `C̃(t)` captures "new powerful hero", `i(t)` is high for the "hero" dimension → that info gets written into `c(t)`.

---

## Cell State Update

![[02 update Cell state.png]]

Now combine forget and input gates to get the new cell state:

$$c(t) = \underbrace{f(t) \otimes c(t-1)}_{\text{what we kept}} + \underbrace{i(t) \otimes \tilde{C}(t)}_{\text{what we added}}$$

This is the **heart of LSTM**. It updates long-term memory by:
1. Erasing what's no longer needed (forget)
2. Writing what's new and relevant (input)

> The addition operation here is what prevents vanishing gradients — gradients flow back through addition, not multiplication chains.

---

## Gate 3 — Output Gate

**Job**: Decide what part of `c(t)` to expose as the hidden state `h(t)`.

![[02 Output Gate.png]]

```
o(t) = σ( Wo · [h(t-1), x(t)] + bo )
h(t) = o(t) ⊗ tanh( c(t) )
```

- `tanh(c(t))` squishes the cell state to (-1, 1).  
- `o(t)` then filters which dimensions to expose.

`h(t)` serves two roles:
- **Short-term memory** passed to the next time step
- ==**Output** for the current time step (used for prediction)==

---

## All 6 Equations Together

```
Given: x(t), h(t-1), c(t-1)

1. f(t)  = σ( Wf · [h(t-1), x(t)] + bf )      ← forget gate
2. i(t)  = σ( Wi · [h(t-1), x(t)] + bi )       ← input gate
3. C̃(t) = tanh( Wc · [h(t-1), x(t)] + bc )    ← candidate cell state
4. c(t)  = f(t) ⊗ c(t-1) + i(t) ⊗ C̃(t)       ← update cell state
5. o(t)  = σ( Wo · [h(t-1), x(t)] + bo )       ← output gate
6. h(t)  = o(t) ⊗ tanh(c(t))                   ← hidden state / output

Output: c(t), h(t)
```

---

## Parameter Count

**Setup**: hidden units = 3, input size = 4  
Concatenated input = `[h(t-1), x(t)]` → dimension = 3 + 4 = 7  
Each weight matrix W is shape `3 × 7` → 21 weights + 3 biases = **24 params per gate**

| Component | Params |
|-----------|--------|
| Forget gate (Wf, bf) | 24 |
| Input gate (Wi, bi) | 24 |
| Candidate (Wc, bc) | 24 |
| Output gate (Wo, bo) | 24 |
| **Total (LSTM cell)** | **96** |

**General formula**:
```
LSTM params = 4 × (input_dim × hidden_units + hidden_units² + hidden_units)
            = 4 × (d·h + h² + h)
```

Compare to SimpleRNN: `d·h + h² + h` (1× not 4×) — LSTM has **4× more parameters**.

---

## Data Flow Diagram

```
x(t) ─────────────────────────────────────┐
h(t-1) ────────────────────────────────── │
       │                                   │
       ├─► [σ] ──► f(t) ──► ⊗ ─────────► ⊕ ──► c(t) ──► tanh ──► ⊗ ──► h(t)
       │            forget    ↑             ↑                         ↑
       │                    c(t-1)          │                        o(t)
       │                                   │
       ├─► [σ] ──► i(t) ──► ⊗ ────────────┘
       │            input     ↑
       └─► [tanh]─► C̃(t) ───┘
       │
       └─► [σ] ──► o(t)
            output
```

---

## Keras Usage

```python
from tensorflow.keras.layers import LSTM

# Basic LSTM layer
LSTM(units=128, return_sequences=False)

# return_sequences=True  → output h(t) at every time step (for stacking)
# return_sequences=False → output only h(T) at the last time step

# LSTM automatically maintains both c(t) and h(t) internally
# You don't pass cell state manually — Keras handles it
```

> **Added Context**: Keras also has `return_state=True` which returns `[output, h_T, c_T]` separately. This is needed in Encoder-Decoder architectures where the encoder's final `c_T` and `h_T` must be passed explicitly to the decoder's initial state.
