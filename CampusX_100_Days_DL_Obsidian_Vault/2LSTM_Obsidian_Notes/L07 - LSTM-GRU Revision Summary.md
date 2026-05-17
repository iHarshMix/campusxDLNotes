# L07 — LSTM, GRU & Advanced RNNs: Revision Summary

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Tags**: #revision #summary #LSTM #GRU #BiRNN #DeepRNN

---

## 1. The Problem LSTM Solves

Simple RNN: single `h(t)` must carry everything → vanishing gradient → forgets over long sequences.  
LSTM fix: two memory lanes — **cell state** `c(t)` (long-term) + **hidden state** `h(t)` (short-term).  
Cell state uses **addition** to update → gradients don't vanish.

---

## 2. LSTM — All 6 Equations

```
f(t)  = σ( Wf·[h(t-1), x(t)] + bf )        Forget gate — erase from c
i(t)  = σ( Wi·[h(t-1), x(t)] + bi )         Input gate — filter new content
C̃(t) = tanh( Wc·[h(t-1), x(t)] + bc )      Candidate — proposed new content
c(t)  = f(t)⊗c(t-1) + i(t)⊗C̃(t)           Update cell state
o(t)  = σ( Wo·[h(t-1), x(t)] + bo )         Output gate — filter h from c
h(t)  = o(t) ⊗ tanh(c(t))                   Hidden state / output
```

**Parameters**: `4 × (d·h + h² + h)` — 4 gates/layers, each with full weight matrix.

---

## 3. GRU — All 4 Equations

```
r(t)  = σ( Wr·[h(t-1), x(t)] + br )            Reset gate — how much past to use
h̃(t) = tanh( Wc·[r(t)⊗h(t-1), x(t)] + bc )   Candidate hidden state
z(t)  = σ( Wz·[h(t-1), x(t)] + bz )            Update gate — balance old vs new
h(t)  = (1-z(t))⊗h(t-1) + z(t)⊗h̃(t)          Final hidden state
```

**Parameters**: `3 × (d·h + h² + h)` — 25% fewer than LSTM.

---

## 4. Gate Cheat Sheet

| Gate | Arch | Activation | Output range | Job |
|------|------|-----------|-------------|-----|
| Forget | LSTM | Sigmoid | (0,1) | Erase from `c(t)` |
| Input filter | LSTM | Sigmoid | (0,1) | Filter new content |
| Candidate | LSTM | Tanh | (-1,1) | Propose new content |
| Output | LSTM | Sigmoid | (0,1) | Filter `c → h` |
| Reset | GRU | Sigmoid | (0,1) | Suppress past for candidate |
| Candidate | GRU | Tanh | (-1,1) | Propose new `h` |
| Update | GRU | Sigmoid | (0,1) | Balance old vs new |

---

## 5. Architecture Comparison

| Feature | SimpleRNN | LSTM | GRU |
|---------|-----------|------|-----|
| Memory states | 1 | 2 | 1 |
| Gates | 0 | 3 | 2 |
| Param multiplier | 1× | 4× | 3× |
| Long-term memory | ❌ | ✅ | ✅ |
| Speed | Fast | Slow | Medium |
| Performance | Poor on long seqs | Best | Comparable |

---

## 6. Deep / Stacked RNNs

```python
# Correct pattern — return_sequences=True on ALL but last
model.add(LSTM(64, return_sequences=True))   # layer 1
model.add(LSTM(64, return_sequences=False))  # layer 2 — last
model.add(Dense(1, activation='sigmoid'))

# Use case: complex tasks, large datasets
# Risk: overfitting → add Dropout between layers
```

**Why stack?** Hierarchical features — words → phrases → semantics.

---

## 7. Bidirectional RNNs

```python
model.add(Bidirectional(LSTM(64)))  # wraps any RNN cell

# Parameters = 2× unidirectional equivalent
# Output shape = 2× hidden units (concatenated)
```

**Key equations**:
```
h→(t) = tanh( Wf·h→(t-1) + U·x(t) + bf )   forward
h←(t) = tanh( Wb·h←(t+1) + U·x(t) + bb )   backward (note: t+1 not t-1)
ŷ(t)  = σ( V·[h→(t); h←(t)] + b )           concat both
```

**Use**: NER, POS tagging, translation, sentiment analysis.  
**Avoid**: Real-time / streaming (backward RNN needs full sequence first).

---

## 8. Keras Quick Reference

```python
# LSTM
LSTM(units, return_sequences=False)

# GRU
GRU(units, return_sequences=False)

# Bidirectional
Bidirectional(LSTM(units))

# Stacked — set return_sequences=True on intermediate layers
LSTM(64, return_sequences=True)
LSTM(32)                            # last layer: False (default)

# Gradient clipping (for exploding gradients)
Adam(clipvalue=1.0)

# Dropout between layers
Dropout(0.3)
```

---

## 9. Next Word Predictor — Key Steps

```python
# 1. Tokenize → 2. N-gram sequences → 3. Pre-pad
# 4. X = padded[:,:-1], y = to_categorical(padded[:,-1], num_classes)
# 5. Embedding → LSTM → Dense(softmax)
# 6. Loss = categorical_crossentropy
# 7. Predict: tokenize → pad → model.predict → argmax → word
```

---

## 10. Decision Tree — Which Architecture?

```
Short sequences (<20 steps)?
  └── Yes → SimpleRNN might work
  └── No  → LSTM or GRU

Need long-term dependencies?
  └── Yes → LSTM or GRU
        ├── Limited compute / data? → GRU
        └── Complex task, large data? → LSTM

Single pass is underperforming?
  └── Try stacking 2 layers (Deep LSTM/GRU)

Need future context (NER, translation)?
  └── Bidirectional (BiLSTM or BiGRU)

Real-time / streaming application?
  └── Unidirectional only — BiRNN introduces latency
```
