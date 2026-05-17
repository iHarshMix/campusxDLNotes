
```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential()
model.add(Embedding(283, 100, input_length=56))   # vocab=283, embed_dim=100
model.add(LSTM(150))                               # ← BUG: missing return_sequences=True
model.add(LSTM(150))                               # ← second LSTM layer
model.add(Dense(283, activation='softmax'))
```

```
Input X:            (batch, 56)          — 56 padded integers
Embedding:          (batch, 56, 100)     — each int → 100-dim vector
LSTM 1:             (batch, 56, 150)     — needs return_sequences=True ← MISSING
LSTM 2:             (batch, 150)         — final hidden state
Dense + softmax:    (batch, 283)         — prob over all 283 words
```

---

## ⚠️ The Bug — `return_sequences` Missing

```python
model.fit(X, y, epochs=100)
```

```
ValueError: Input 0 of layer "lstm_1" is incompatible with the layer:
expected ndim=3, found ndim=2. Full shape received: (None, 150)
```

**What happened?**  
The first `LSTM(150)` used `return_sequences=False` (default) → output shape `(batch, 150)` — a single vector, not a sequence.  
The second `LSTM(150)` expects a 3D input `(batch, time_steps, features)` but got 2D `(batch, 150)` → crash.

**The fix:**

```python
model.add(LSTM(150, return_sequences=True))   # ← must add this
model.add(LSTM(150))                           # last LSTM: False (default) ✅
```

| Layer | `return_sequences` | Output shape | Reason |
|-------|--------------------|-------------|--------|
| LSTM 1 | **True** | `(batch, 56, 150)` | Next LSTM needs full sequence |
| LSTM 2 | False (default) | `(batch, 150)` | Dense only needs last state |

> This bug is the most common mistake when building stacked RNNs. The error message is clear: `expected ndim=3, found ndim=2` — always means the previous layer output a single vector when the next RNN expected a sequence.