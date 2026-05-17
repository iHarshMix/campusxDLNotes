# 05 — Backpropagation Through Time (BPTT)

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #RNN #backpropagation #BPTT #gradients  
**Prev**: [[04 - Types of RNN Architectures]]  
**Next**: [[06 - Problems with RNN]]

---

## What is BPTT?

In standard neural networks, backpropagation flows from output → input through layers.  
In RNNs, backpropagation must flow **backward through time steps** — because the computation graph is unrolled across time.

This is called **Backpropagation Through Time (BPTT)**.

---

## Setup: Many-to-One (Sentiment Analysis Example)

**Dataset** (toy):
```
Review 1: "cat cat mat"  → Positive (1)
Review 2: "rat rat mat"  → Negative (0)
Review 3: "cat rat mat"  → Negative (0)
```

**Vocabulary** (3 unique words):
```
cat = [1, 0, 0]
mat = [0, 1, 0]
rat = [0, 0, 1]
```

**RNN Design**:
- Input size: 3 (one-hot encoding) vector of each time step.
- Hidden units: 3
- Output units: 1 (binary classification)

**Weight matrices**:
- `W_input` → shape `(3, 3)` — input to hidden
- `W_hidden` → shape `(3, 3)` — hidden to hidden (recurrent)
-  b_h → 3
- `W_output` → shape `(3, 1)` — hidden to output
-  b_y → 1

---

## Forward Pass (==Review 1: "cat cat mat"==)

![[05 forward equations.png|245]]

```
Time step 1:
  O1 = tanh(X11 · W_input + 0 · W_hidden)
       (H_0 = zero vector for first step)

Time step 2:
  O2 = tanh(X12 · W_input + O1 · W_hidden)

Time step 3:
  O3 = tanh(X13 · W_input + O2 · W_hidden)

Output:
  ŷ = σ(O3 · W_output)

Loss:
  L = -[y·log(ŷ) + (1-y)·log(1-ŷ)]   (binary cross-entropy)
```

---

## Goal of Backpropagation

Find gradients to update all three weight matrices:

$$W_{input} = W_{input} - \alpha \cdot \frac{\partial L}{\partial W_{input}}$$

$$W_{hidden} = W_{hidden} - \alpha \cdot \frac{\partial L}{\partial W_{hidden}}$$

$$W_{output} = W_{output} - \alpha \cdot \frac{\partial L}{\partial W_{output}}$$

---

## Computing the Three Gradients

### 1. `dL/dW_output` — Simplest

`W_output` is only at the final step. The dependency chain is short:

$$\frac{\partial L}{\partial W_{output}} = \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial W_{output}}$$

This is identical to a standard ANN output layer — no time complexity.

---

### 2. `dL/dW_input` — Multi-path gradient

![[05 grad of wi 1.png|427]]

![[05 grad of wi nice format.png|497]]

`W_input` is **reused at every time step** (weight sharing!).  
So the loss is connected to `W_input` through **three separate paths**:

```
Path 3 (direct):
  L → ŷ → O3 → W_input

Path 2 (through O2):
  L → ŷ → O3 → O2 → W_input

Path 1 (through O1):
  L → ŷ → O3 → O2 → O1 → W_input
```

The total gradient is the ==**sum of contributions from *all time steps***==:

$$\frac{\partial L}{\partial W_{input}} = \sum_{t=1}^{T} \frac{\partial L}{\partial \hat{y}} \cdot \frac{\partial \hat{y}}{\partial O_T} \cdot \left(\prod_{k=t+1}^{T} \frac{\partial O_k}{\partial O_{k-1}}\right) \cdot \frac{\partial O_t}{\partial W_{input}}$$

For 3 time steps, explicitly:

```
Term for t=3: dL/dŷ · dŷ/dO3 · dO3/dW_input
Term for t=2: dL/dŷ · dŷ/dO3 · dO3/dO2 · dO2/dW_input
Term for t=1: dL/dŷ · dŷ/dO3 · dO3/dO2 · dO2/dO1 · dO1/dW_input

Total = sum of all three terms
```

If the review has 100 words → 100 terms in the sum.

---

### 3. `dL/dW_hidden` — Same structure as W_input

![[05 path.png]]
![[05 grad of wh.png]]

`W_hidden` is also reused at every time step (controls the recurrent connection).  
By the same chain-rule logic:

$$\frac{\partial L}{\partial W_{hidden}} = \sum_{t=1}^{T} \text{gradient contribution at time step } t$$

At each time step, the contribution traces backward through all intermediate hidden states.

---

## #Key_Insight: Why It's Called "Through Time"

```
Forward pass:  t=1 → t=2 → t=3 → output
Backward pass: output → t=3 → t=2 → t=1
```

The computation graph is the unrolled RNN. Gradients must travel back through every unrolled time step — this is "through time."

**Important consequence**: When sequences are long, the chain rule produces very long products of terms. These products can become very small or very large → leads to the problems discussed in [[06 - Problems with RNN]].

---

## Training Loop (Conceptual Pseudocode)

```python
initialize W_input, W_hidden, W_output randomly

for each epoch:
    for each review in dataset:
        # Forward pass
        H = zero_vector
        for each word X_t in review:
            H = tanh(X_t @ W_input + H @ W_hidden + b_h)
        y_hat = sigmoid(H @ W_output + b_y)
        
        # Compute loss
        L = binary_cross_entropy(y, y_hat)
        
        # Backward pass (BPTT)
        dL/dW_output = ...
        dL/dW_hidden = sum over time steps
        dL/dW_input  = sum over time steps
        
        # Update weights
        W_output -= lr * dL/dW_output
        W_hidden -= lr * dL/dW_hidden
        W_input  -= lr * dL/dW_input
```

---

## Summary

| Aspect | Detail |
|--------|--------|
| Why BPTT? | Weights are reused at every time step |
| Gradient for W_output | Single-path chain rule (simple) |
| Gradient for W_input / W_hidden | Sum of contributions from every time step |
| Complexity grows with | Sequence length T |
| Main risk | Long chains → vanishing or exploding gradients |

> **The single most important idea**: In RNNs, the same weight appears at every time step. So its gradient = sum of how it contributed at each time step. This is backpropagation "through time."
