# 02 — RNN Architecture and Forward Propagation

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #RNN #architecture #forward-propagation #weight-sharing  
**Prev**: [[01 - Sequential Data and Why RNNs]]  
**Next**: [[03 - Text Preprocessing for RNNs]]

---

## Two Key Differences from a Normal ANN

| Feature | ANN | RNN |
|---------|-----|-----|
| Input feeding | All at once | One time step at a time |
| Information flow | Feedforward only | Has recurrent (feedback) connection |
| Memory | None | Hidden state acts as memory |

---

## Input Data Format

![[02 Data for RNN.png|536]]

RNN expects data in the shape:

```
(batch_size, time_steps, input_features)
```

**Example — Sentiment Analysis:**
- Vocabulary size = 5 (movie, was, good, bad, not)
- Review: "movie was good" → 3 words → 3 time steps
- Each word is one-hot encoded → 5-dimensional vector
- Shape of this one review: `(3, 5)`
- With a batch: `(batch_size, 3, 5) ->in keras of simpleRNN input is like this(MULTIPLE reviews at a time).`

---

## RNN Architecture

![[RNN Architecture unfolded.jpg]]

![[02 RNN Architecture.png|645]]
'here the calculated weights are wrong in image- below are right'

```
          ┌─────────────────────────────────────────┐
          │                                         │
 X_t ────►│  [ Wx ]──► + ──► tanh ──► H_t ────────►│──► output
          │               ▲                         │
          │  H_(t-1) ─[Wh]┘                         │
          │                                         │
          └────────────────── feedback ─────────────┘
```

### Weight Matrices (3 types)

| Weight          | Connects                | Shape (example)                |
| --------------- | ----------------------- | ------------------------------ |
| `Wx` (W_input)  | Input → Hidden(t)       | `(input_size, hidden_units)`   |
| `Wh` (W_hidden) | Hidden(t-1) → Hidden(t) | `(hidden_units, hidden_units)` |
| `Wy` (W_output) | Hidden → Output         | `(hidden_units, output_size)`  |

**Example parameter count** (input=5, hidden=3, output=1):
```
Wx:  5 × 3 = 15
Wh:  3 × 3 =  9
Wy:  3 × 1 =  3
Bias_h:    =  3
Bias_y:    =  1
Total      = 31 parameters
```
> This matches exactly what Keras reports in `model.summary()`.



---

## Forward Propagation Equations

![[02 RNN Forward Prop.png]]

At each time step `t`:

$$H_t = \tanh(X_t \cdot W_x + H_{t-1} \cdot W_h + b_h)$$

Final output (at last time step T):

$$\hat{y} = \sigma(H_T \cdot W_y + b_y)$$

Where:
- `tanh` is the default hidden activation in SimpleRNN
- `σ` (sigmoid) is for binary classification output; use `softmax` for multi-class

## Unfolding Through Time

The RNN "unrolls" for as many time steps as the input has:

```
X_11 ──► [RNN] ──► H1
                    │
X_12 ──► [RNN] ──► H2
                    │
X_13 ──► [RNN] ──► H3 ──► Dense ──► ŷ
```

Key observations:
- **Same weights** (`Wx`, `Wh`, `Wy`) are reused at every time step → **weight sharing**
- At t=1, `H_0` is initialized to a **zero vector**
- The hidden state `Ht` carries a compressed memory of everything seen so far

![[02 RNN Simplified Representaion.png]]





## b_h solution
### Where Does the Bias Live in an RNN? -Short Answer

There is **one bias vector `b_h`** for the hidden layer — added to the combined result of both the input and recurrent transformations.

$$H_t = \tanh(X_t \cdot W_x + H_{t-1} \cdot W_h + \mathbf{b_h})$$

The output layer has its own separate bias `b_y`:

$$\hat{y} = \sigma(H_T \cdot W_y + \mathbf{b_y})$$

### Why Not a Separate Bias for Wx and Wh?

You could write:

$$H_t = \tanh(X_t \cdot W_x + \mathbf{b_x} + H_{t-1} \cdot W_h + \mathbf{b_h})$$

But `b_x + b_h` is just another vector — mathematically identical to a single `b`. So by convention, one combined bias is used. **Keras does this internally.**




## ---
---

## return_sequences in Keras

`return_sequences` decides:  
  
- `False` → return only last hidden state  H_T-1
- `True` → return hidden states of all timesteps

```python
SimpleRNN(units=32, return_sequences=False)  # returns only H_T-1 (last step)
SimpleRNN(units=32, return_sequences=True)   # returns H_1, H_2, ..., H_T-1
```

| Use Case | return_sequences |
|----------|-----------------|
| Sentiment analysis (one output) | `False` |
| NER, POS tagging (one output per word) | `True` |
| Stacked RNN layers | `True` (all but last layer) |

---

## Minimal Keras Code

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import SimpleRNN, Dense

model=Sequential()

model = Sequential([
    SimpleRNN(32, input_shape=(50, 1), return_sequences=False),
    Dense(1, activation='sigmoid')
])
model.summary()
```

---

## Key Intuition

> Every time step, the RNN asks: *"What do I know from the past (H_t-1) and what is the current input (X_t)? Combine them to form my new understanding (H_t)."*

This is the essence of recurrence. The same network re-processes itself with updated context at every step.

---

> **Added Context**: The hidden state `H_t` is sometimes called the **context vector** because it encodes everything the network has "read" up to time step t. In later architectures (LSTM, GRU), this state is managed more carefully to handle longer sequences.
