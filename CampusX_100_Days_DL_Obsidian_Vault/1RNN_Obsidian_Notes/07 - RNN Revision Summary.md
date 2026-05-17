# 07 — RNN Revision Summary

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #revision #summary #RNN  

---

## 1. The Big Picture

```
Sequential data exists everywhere (text, audio, time series, DNA)
         ↓
ANNs fail: fixed input size, no memory, ignores order
         ↓
RNN: processes one time step at a time, maintains hidden state H_t
         ↓
BPTT: gradients summed across all time steps
         ↓
Problems: vanishing gradient (forgets) / exploding gradient (unstable)
         ↓
Solution: LSTM / GRU
```

---

## 2. Core RNN Math

**Hidden state update** (the heart of every RNN cell):

$$H_t = \tanh(X_t \cdot W_x + H_{t-1} \cdot W_h + b_h)$$

**Output** (at final time step T):

$$\hat{y} = \sigma(H_T \cdot W_y + b_y)$$

**Three weight matrices** — all shared across time steps:
- `Wx`: input → hidden
- `Wh`: hidden(t-1) → hidden(t)  ← this is the recurrent weight
- `Wy`: hidden → output

---

## 3. Parameter Count Formula

```
params = (input_size × hidden_units)   # Wx
       + (hidden_units × hidden_units) # Wh
       + hidden_units                  # bias_h
       + (hidden_units × output_size)  # Wy
       + output_size                   # bias_y
```

Example (input=5, hidden=3, output=1):  
`15 + 9 + 3 + 3 + 1 = 31`

---

## 4. RNN Types — One-Line Summaries

| Type | Input→Output | Application |
|------|-------------|-------------|
| Many-to-One | seq → single | Sentiment analysis, classification |
| One-to-Many | single → seq | Image captioning, music generation |
| Many-to-Many (equal) | seq → seq (same len) | POS tagging, NER |
| Many-to-Many (variable) | seq → seq (any len) | Machine translation → Encoder-Decoder |

---

## 5. Text Preprocessing Pipeline

```
Raw text
  → Tokenizer (fit_on_texts)
  → texts_to_sequences (integer encoding)
  → pad_sequences (uniform length, add zeros)
  → [Optional] Embedding layer (sparse → dense, learns semantic meaning)
  → RNN
```

---

## 6. BPTT — Key Idea

- Same weights used at every time step → gradients must be **summed** across all time steps
- Early time steps have **longer gradient chains** (more chain rule multiplications)
- This is what causes vanishing / exploding gradients in long sequences

---

## 7. Gradient Problems — Quick Reference

| Problem | Cause | Effect | Fix |
|---------|-------|--------|-----|
| Vanishing gradient | `(f'·Wh)^T → 0` | Forgets distant context | LSTM, GRU |
| Exploding gradient | `(f'·Wh)^T → ∞` | Training diverges | Gradient clipping |

**Gradient clipping**: cap gradients at a threshold → prevents weight updates from blowing up.

---

## 8. Keras Cheatsheet

```python
# Basic SimpleRNN model
model = Sequential([
    Embedding(vocab_size, embed_dim, input_length=maxlen),
    SimpleRNN(units=32, return_sequences=False),
    Dense(1, activation='sigmoid')
])
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])

# return_sequences:
#   False → returns only last H_T (use for classification)
#   True  → returns H_1, H_2, ..., H_T (use for tagging or stacking layers)

# Gradient clipping:
optimizer = tf.keras.optimizers.Adam(clipvalue=1.0)
```

---

## 9. When to Use What

| Scenario | Architecture |
|----------|-------------|
| Text classification | Many-to-One RNN / LSTM |
| Named Entity Recognition | Many-to-Many (equal-length) |
| Machine Translation | Encoder-Decoder (Many-to-Many variable) |
| Long sequences (100+ steps) | LSTM or GRU (not SimpleRNN) |
| Short sequences | SimpleRNN may work |
| Very long documents | Transformers (Attention-based) |
