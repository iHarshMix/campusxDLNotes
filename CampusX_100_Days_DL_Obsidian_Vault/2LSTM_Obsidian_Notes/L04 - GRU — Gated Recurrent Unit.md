# L04 — GRU: Gated Recurrent Unit

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Prev**: [[L03 - LSTM Practical — Next Word Predictor]]  
**Next**: [[L05 - Deep RNNs — Stacked RNNs]]  
**Tags**: #GRU #architecture #gates #LSTM-vs-GRU

---

## Why GRU Exists

**LSTM** (1997) solved vanishing gradients but brought complexity: 3 gates, 2 memory states, 4× the parameters of SimpleRNN.

**GRU** (2014) asked: *can we get the same performance with a simpler design?*

| | SimpleRNN | LSTM | GRU |
|-|-----------|------|-----|
| Memory states | 1 (h only) | 2 (h + c) | 1 (h only) |
| Gates | 0 | 3 | 2 |
| Parameters | 1× | 4× | 3× |
| Training speed | Fast | Slow | Medium |
| Long-term memory | ❌ | ✅ | ✅ |

**Key claim**: ==GRU achieves *comparable* performance to LSTM with fewer parameters and faster training. On some datasets GRU even outperforms LSTM.==

> **Rule of thumb**: Try GRU first (faster). If results are unsatisfactory, try LSTM.

---

## The Big Idea

LSTM separates long-term and short-term memory into `c(t)` and `h(t)`.

GRU says: **one well-managed hidden state `h(t)` can carry both(long term context as well as short term context)** — if you design the gates carefully.

GRU has **2 gates**:
- **Reset Gate** `r(t)` — how much of the past to use when creating new content
- **Update Gate** `z(t)` — how much to update memory vs preserve it

---

## Vectors & Notation
![[04 GRU Arch.png]]

| Symbol   | Name                   | Range   | Dim |
| -------- | ---------------------- | ------- | --- |
| `x(t)`   | Current input          | any     | d   |
| `h(t-1)` | Previous hidden state  | any     | h   |
| `r(t)`   | ==Reset gate==         | (0, 1)  | h   |
| `h̃(t)`  | Candidate hidden state | (-1, 1) | h   |
| `z(t)`   | ==Update gate==        | (0, 1)  | h   |
| `h(t)`   | Current hidden state   | any     | h   |

**Rule**: All vectors except `x(t)` always have the same dimension = number of hidden units.

---

## Hidden State Intuition

The hidden state is the ==**memory of the system**==. Imagine tracking 4 aspects of a story:

*Our Story-* 
- *There was a king Vikram very strong and powerful*
- *There was an enemy king kaali*
- *Both had a war and kaali killed Vikram*
- *Vikram had a son Vikram Jr who grew up he to become very strong just like his father*
- *He also attacked Kaali But got killed*
- *Vikram Jr too had a son called Vikram super Jr and when he grew up he also fought kaali*
- *•And he killed kaali and took revenge of his father and grand father*

Imagine tracking **4 aspects of a story**- & we are doing *==Sentiment Analysis on the Story==*(i.e the output - is story good?)

```
h(t) = [Power, Conflict, Tragedy, Revenge]

After "Vikram introduced as powerful king":
  h ≈ [0.5, 0.0, 0.0, 0.0]

After "Kali attacks, Vikram dies":
  h ≈ [0.3, 0.9, 0.9, 0.1]

After "Vikram Super Junior kills Kali":
  h ≈ [0.7, 0.2, 0.4, 1.0]

Final answer → "Happy ending" ✅
```

Deep learning doesn't tell us what each dimension means — this is for intuition only. The gates learn which dimensions to preserve, update, or reset.

#### Calculating h(t) is a 2 Stage Process. 

![[04 ht 2 stage intution example.png|528]]
![[04 ht is 2 stage process.png|526]]

---

## Architecture — 4 Steps

![[04 Architecture Steps.png|299]]
![[04 GRU Architecture with formula.png]]

### Step 1 — Reset Gate `r(t)`

![[04 ht is 2 stage process.png|457]]
**Purpose**: Decide which parts of `h(t-1)` to suppress when building new candidate content.

$$r(t) = \sigma(W_r \cdot [h(t-1),\, x(t)] + b_r)$$

- `r(t) = 1` for a dim → keep 100% of past memory for that dimension
- `r(t) = 0` for a dim → fully reset that dimension
- `r(t) range is (0,1)` → is a GATE. 

**Story example** (new king arrives):
```
h(t-1) = [0.6, 0.6, 0.7, 0.1]  (Power, Conflict, Tragedy, Revenge)
x(t) incoming-> "Vikram had a son Vikram Jr who grew up he to become very strong just like his father"

r(t)   = [0.8, 0.2, 0.1, 0.9]  → reset conflict & tragedy (old news), keep power & revenge
```

---

### Step 2 — Candidate Hidden State `h̃(t)`

![[04 ht is 2 stage process.png|526]]
**Purpose**: Propose what the new memory *could* be, using reset-filtered past + current input.

$$\tilde{h}(t) = \tanh(W_c \cdot [r(t) \otimes h(t-1),\; x(t)] + b_c)$$

Two sub-steps:
```
modulated_h = r(t) ⊗ h(t-1)     ← apply reset gate (suppress irrelevant past)
h̃(t) = tanh( Wc · [modulated_h, x(t)] + bc )
```

**Example**:
```
modulated_h = [0.8, 0.2, 0.1, 0.9] ⊗ [0.6, 0.6, 0.7, 0.1]
            = [0.48, 0.12, 0.07, 0.09]

h̃(t) ≈ [0.65, 0.2, 0.1, 0.2]   (new king → power up, tragedy/conflict reduced)
```

#note #interpolation -> campusx calling #balancing. 
> [!remember] **Why not use `h̃(t)` directly as `h(t)`?**  
> `h̃(t)` is built from `r(t) ⊗ h(t-1)` + current input — it is **biased toward what's happening right now**.  
> Using it directly would discard old memory entirely at every step.  
> The update gate `z(t)` fixes this by **interpolating** — deciding how much of old `h(t-1)` to carry forward vs how much of new `h̃(t)` to adopt.  
> This is what gives GRU its long-term memory despite having only one hidden state.


```
h(t) = (1 - z(t)) ⊗ h(t-1)  +  z(t) ⊗ h̃(t)
         ───────────────────     ───────────────
         old memory share         new candidate share
```

`z(t)` and `(1-z(t))` are **complementary** — they always sum to 1, so they act like a slider:

|`z(t)` value|Result|
|---|---|
|→ 0|`h(t) ≈ h(t-1)` — purely old memory preserved|
|→ 0.5|`h(t)` = 50% old + 50% new candidate|
|→ 1|`h(t) ≈ h̃(t)` — purely new candidate adopted|

---
### Step 3 — Update Gate `z(t)`

![[04 ht is 2 stage process.png|526]]

**Purpose**: Decide how much to trust the candidate vs preserve the old memory.

$$z(t) = \sigma(W_z \cdot [h(t-1),\, x(t)] + b_z)$$

- High `z(t)` → current input is very important → use more of `h̃(t)`
- Low `z(t)` → current input is minor → preserve more of `h(t-1)`

**Story example**:
```
z(t) = [0.3, 0.1, 0.2, 0.8]
→ Mostly preserve Power, Conflict, Tragedy from past
→ Strongly update Revenge dimension (new king = revenge incoming)
```

---

### Step 4 — Final Hidden State `h(t)`
#interpolation 
**Purpose**: ==Interpolate== between old memory and candidate using the update gate.

$$h(t) = (1 - z(t)) \otimes h(t-1) + z(t) \otimes \tilde{h}(t)$$

```
(1 - z) ⊗ h(t-1)  →  contribution from OLD memory
z ⊗ h̃(t)          →  contribution from NEW candidate
─────────────────────────────────────────
Sum                →  balanced final memory h(t)
```

**Worked example**:
```
h(t-1) = [0.6, 0.6, 0.7, 0.1]
h̃(t)   = [0.65, 0.2, 0.1, 0.2]
z(t)   = [0.3, 0.1, 0.2, 0.8]
1-z    = [0.7, 0.9, 0.8, 0.2]

(1-z)⊗h(t-1) = [0.42, 0.54, 0.56, 0.02]
z⊗h̃(t)       = [0.20, 0.02, 0.02, 0.16]

h(t)  ≈ [0.62, 0.56, 0.58, 0.18]
```

---

## All 4 Equations Together

```
Given: x(t), h(t-1)

r(t)  = σ( Wr · [h(t-1), x(t)] + br )              ← Reset gate
h̃(t) = tanh( Wc · [r(t)⊗h(t-1), x(t)] + bc )     ← Candidate
z(t)  = σ( Wz · [h(t-1), x(t)] + bz )              ← Update gate
h(t)  = (1 - z(t)) ⊗ h(t-1) + z(t) ⊗ h̃(t)        ← Final hidden state

Output: h(t)
```

---

## Parameter Count

**Setup**: input_dim = d, hidden_units = h  
Each weight matrix W: shape `h × (d+h)`, bias: shape `h`

| Gate | Params |
|------|--------|
| Reset gate (Wr, br) | h(d+h) + h |
| Candidate (Wc, bc) | h(d+h) + h |
| Update gate (Wz, bz) | h(d+h) + h |
| **Total** | **3 × (h(d+h) + h)** |

Compare: LSTM = **4 ×** (h(d+h) + h) → GRU saves 25% parameters.

---

## Keras Code

```python
from tensorflow.keras.layers import GRU

model = Sequential([
    Embedding(vocab_size, embed_dim, input_length=maxlen),
    GRU(128, return_sequences=False),
    Dense(1, activation='sigmoid')
])
```

Drop-in replacement for LSTM — same API, same `return_sequences` behavior.

---

## LSTM vs GRU — Full Comparison

| Aspect | LSTM | GRU |
|--------|------|-----|
| Year | 1997 | 2014 |
| Memory states | 2 — cell state + hidden state | 1 — hidden state only |
| Gates | 3 (Forget, Input, Output) | 2 (Reset, Update) |
| Parameters | 4 × (h(d+h)+h) | 3 × (h(d+h)+h) |
| Training speed | Slower | Faster |
| Long-term memory | Excellent | Good |
| Performance | Better on complex long sequences | Comparable, sometimes better |
| When to prefer | Long sequences, complex tasks | Limited data/compute, simpler tasks |

**Practical advice**: Benchmark both. No universal winner — it depends on your dataset and task.
