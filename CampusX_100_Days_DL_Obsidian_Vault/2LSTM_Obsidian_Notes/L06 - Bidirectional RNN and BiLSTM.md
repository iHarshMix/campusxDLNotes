# L06 — Bidirectional RNN & BiLSTM

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Prev**: [[L05 - Deep RNNs — Stacked RNNs]]  
**Next**: [[L07 - LSTM-GRU Revision Summary]]  
**Tags**: #BiRNN #BiLSTM #BiGRU #NER #architecture

---

## The Problem with Unidirectional RNNs

Standard RNNs process input **left → right**. At any time step t, the model only has access to:
- `x(1), x(2), ... x(t)` — past inputs ✅
- `x(t+1), x(t+2), ...` — future inputs ❌

But sometimes the **meaning of a word depends on what comes after it**.

**Example — Named Entity Recognition (NER)**:
```
Sentence 1: "I love Amazon. It's a great website."
Sentence 2: "I love Amazon. It's a beautiful river."
```

When the unidirectional RNN processes "Amazon", it hasn't seen "website" or "river" yet.  
It cannot distinguish: **Amazon = ORGANIZATION** vs **Amazon = LOCATION**.

==Only future context resolves this ambiguity.==

---

## The Solution — Bidirectional RNN

Use **two separate RNNs** running in parallel:

| RNN | Direction | Reads |
|-----|-----------|-------|
| Forward RNN `→` | Left → Right | Past context |
| Backward RNN `←` | Right → Left | Future context |
![[06 bidirectional RNN architecture.png]]
At each time step, **concatenate** both hidden states as the final output.

```
Forward:   x1 → x2 → x3 → x4
Backward:  x4 → x3 → x2 → x1

Output at t:  ŷ(t) = concat[ h→(t),  h←(t) ]
```

**For "Amazon" (position t=3)**:
- Forward RNN sees: "I", "love" → knows what came *before*
- Backward RNN sees: "website" (or "river") → knows what comes *after*
- Concatenated output has full context → correct NER label ✅

---

## The Mathematics

Three equations — simple extension of standard RNN:

**Forward hidden state** (same as normal RNN): for [Blue] RNN
$$\vec{h}(t) = \tanh(W_f \cdot \vec{h}(t-1) + U \cdot x(t) + b_f)$$

**Backward hidden state** (uses next time step's state): for [Green] RNN
$$\overleftarrow{h}(t) = \tanh(W_b \cdot \overleftarrow{h}(t+1) + U \cdot x(t) + b_b)$$

> Key difference: backward uses `h(t+1)` instead of `h(t-1)` — it runs in reverse.

**Final output at each time step**:
$$\hat{y}(t) = \sigma(V \cdot [\vec{h}(t);\; \overleftarrow{h}(t)] + b)$$

Where `[;]` denotes concatenation.

---

## Output Shape After Concatenation

If each RNN has `n` hidden units:
- Forward hidden state: `(n,)`
- Backward hidden state: `(n,)`
- Concatenated output: `(2n,)`

```python
# Example: Bidirectional(LSTM(5)) with return_sequences=True
# Forward LSTM:   output shape per step = (5,)
# Backward LSTM:  output shape per step = (5,)
# Concatenated:   output shape per step = (10,)
# Full sequence:  (batch, time_steps, 10)
```

---

## Keras Code

```python
from tensorflow.keras.layers import Bidirectional, LSTM, GRU, SimpleRNN

# Bidirectional SimpleRNN (rarely used in practice)
model.add(Bidirectional(SimpleRNN(5)))

# BiLSTM — most common in practice
model.add(Bidirectional(LSTM(64, return_sequences=False)))

# BiGRU
model.add(Bidirectional(GRU(64, return_sequences=False)))
```

**That's it** — `Bidirectional()` is a wrapper. Keras automatically creates both RNNs, runs them, and concatenates outputs. No extra configuration needed.

### Parameter Doubling

```python
# Unidirectional SimpleRNN(5) on input=32:
# 32×5 + 5×5 + 5 = 190 params

# Bidirectional(SimpleRNN(5)) on input=32:
# 190 × 2 = 380 params  ← two separate RNNs
```

Two full, separate RNNs → parameters exactly double.

---

## Applications (Where Bidirectionality Helps)

| Task                              | Why future context matters                                                         |
| --------------------------------- | ---------------------------------------------------------------------------------- |
| **NER**(Named Entity Recognition) | Word type (org/location) revealed by later words                                   |
| **POS(Parts of speech) Tagging**  | Part-of-speech of current word depends on sentence structure ahead                 |
| **Machine Translation**           | Full sentence meaning needed before translating any word                           |
| **Sentiment Analysis**            | Negations ("not bad", "would never buy again") often resolved by surrounding words |
| **Time Series**                   | Looking at data from both directions can improve forecasting                       |

---

## Drawbacks

### 1. More Parameters → Risk of Overfitting
Parameters double → more training data and regularization needed.

```python
# Add dropout to manage overfitting
model.add(Bidirectional(LSTM(64)))
model.add(Dropout(0.3))
```

### 2. Cannot Be Used for Real-Time / Streaming Applications

The backward RNN **needs the complete sequence** before it can start processing (it reads from the end).

**Problem**:
```
Real-time speech: "Hi, my name is Nitish..."
→ Backward RNN must wait until you finish speaking
→ System introduces latency before responding
```

This makes BiRNNs **unsuitable** for:
- Real-time speech recognition
- Live translation
- Any streaming scenario where you cannot wait for the full input

Use **unidirectional** RNNs for those cases.

---

## Which Variant to Use?

| Use Case | Recommended |
|----------|-------------|
| Offline NLP (NER, POS, classification) | **BiLSTM** or **BiGRU** |
| Real-time/streaming | Unidirectional LSTM/GRU |
| Small dataset | BiGRU (fewer params than BiLSTM) |
| Best accuracy needed, dataset large | BiLSTM |
| BiRNN + Deep | Stack `Bidirectional(LSTM(..., return_sequences=True))` |

---

## Deep + Bidirectional Combined

```python
model = Sequential([
    Embedding(10000, 32),
    Bidirectional(LSTM(64, return_sequences=True)),  # BiLSTM layer 1
    Bidirectional(LSTM(32, return_sequences=False)),  # BiLSTM layer 2
    Dense(1, activation='sigmoid')
])
```

> **Added Context**: In the original **BERT** model, the encoder is essentially a stack of bidirectional attention layers — conceptually similar to stacked BiLSTMs but using Transformer attention instead of RNN cells. This is why BERT is called "Bidirectional Encoder Representations from Transformers."

---

## Summary

```
Unidirectional RNN:  x1 → x2 → x3 → ŷ
                     Only sees past at each step

Bidirectional RNN:   →  x1  x2  x3  ←
                     Sees past AND future at each step

Output:  ŷ(t) = concat[ h→(t), h←(t) ]

In Keras:  model.add(Bidirectional(LSTM(n)))
           Parameters = 2× unidirectional equivalent
```
