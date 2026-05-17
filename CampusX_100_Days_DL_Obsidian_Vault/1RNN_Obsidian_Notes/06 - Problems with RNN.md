# 06 — Problems with RNN

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #RNN #vanishing-gradient #exploding-gradient #LSTM  
**Prev**: [[05 - Backpropagation Through Time (BPTT)]]  
**Next**: [[07 - RNN Revision Summary]]

---

## Why Simple RNNs Are Rarely Used in Practice

Two fundamental problems make simple RNNs unreliable for real-world tasks:

| Problem                  | Root Cause         | Symptom                       |
| ------------------------ | ------------------ | ----------------------------- |
| [1] Long-term dependency | Vanishing gradient | Forgets early inputs          |
| [2] Unstable training    | Exploding gradient | Loss diverges, training fails |

These problems explain why **LSTM** and **GRU** architectures were invented.

---

## Problem 1 — Long-Term Dependency

*Arises due to stagnated training.*
### The Intuition

RNNs should be able to use context from many time steps ago. But in practice, simple RNNs only use **recent** context effectively.

**Short dependency** (easy for RNN):
> "The sky is ___" → "blue" (only needs 3 prior words)

**Long dependency** (hard for RNN):
> "I visited Maharashtra. It was beautiful. I could not enjoy it because I don't understand ___"  
> Answer: "Marathi" — but this depends on "Maharashtra" from many words ago.

An RNN-based keyboard would struggle with this second case.

### Why Does This Happen?

From [[05 - Backpropagation Through Time (BPTT)]], the gradient for ==early time steps involves a long product==:
![[06.png|437]]
(*used in to calculate the gradients of Wi and Wh out of 3 Gradients of BPTT*)
![[06 grad wi depedent on chain of Ot.png]]

$$\frac{\partial O_t}{\partial O_1} = \frac{\partial O_t}{\partial O_{t-1}} \cdot \frac{\partial O_{t-1}}{\partial O_{t-2}} \cdots \frac{\partial O_2}{\partial O_1}$$

Each factor is:

$$\frac{\partial O_k}{\partial O_{k-1}} = f'(\cdot) \cdot W_h$$

So across 100 time steps:

$$\text{gradient} \propto (f'(\cdot) \cdot W_h)^{100}$$

### The Vanishing Gradient Problem

If ==each== factor `f'(·) · W_h` is **between 0 and 1**:  (i.e both are between 0 to 1)

```
0.9 × 0.9 × 0.9 × ... (100 times) = 0.9^100 ≈ 0.0000266
```

The gradient for distant time steps → **essentially zero**.

**==Effect==**: The model's weights are barely updated based on early inputs. The model acts as if early inputs never existed.

> Analogy: Like the character Ghajini — the RNN has short-term memory loss. It remembers what just happened but forgets events from long ago.

---

## Problem 2 — Exploding Gradient / Unstable Training

### The Opposite Problem

If ==each== factor `f'(·) · W_h` is **greater than 1**:  (i.e both are greater than 1)

```
1.1 × 1.1 × 1.1 × ... (100 times) = 1.1^100 ≈ 13,780
```

The gradient grows **exponentially large** → weight updates are enormous → model parameters "explode" → training becomes chaotic.

**Symptoms**:
- Loss function spikes wildly or becomes NaN
- Weights become very large or infinite
- Model accuracy never improves

**When does this happen?**
- Using ReLU activation (derivative = 1 for positive inputs, so `W_h > 1` → explosion)
- High learning rate
- Large recurrent weights

---

## Mathematical Summary

Let each gradient factor be `λ = f'(·) · W_h`:

| Value of λ | Effect after T steps | Problem |
|------------|---------------------|---------|
| `0 < λ < 1` | `λ^T → 0` | **Vanishing gradient** |
| `λ = 1` | `λ^T = 1` | Stable (rare in practice) |
| `λ > 1` | `λ^T → ∞` | **Exploding gradient** |

---

## Solutions

### For Vanishing Gradient

| Solution                             | How it Helps                             | Practical?                            |
| ------------------------------------ | ---------------------------------------- | ------------------------------------- |
| Different activation function (ReLU) | Derivative doesn't saturate to near-zero | Partial — can cause exploding instead |
| Identity weight initialization       | `W_h = I` preserves gradient flow        | Helps somewhat                        |
| Skip connections (Skip RNNs)         | Shorter gradient paths                   | Moderate                              |
| **LSTM**                             | Gated memory cells control gradient flow | ✅ Best solution                       |
| **GRU**                              | Simpler gated architecture               | ✅ Best solution                       |

### For Exploding Gradient

| Solution | How it Helps | Practical? |
|----------|-------------|------------|
| **Gradient clipping** | Cap gradients at a max value | ✅ Standard practice |
| Lower learning rate | Smaller update steps | ✅ Common |
| Better weight initialization | Avoids starting in unstable regime | ✅ Common |
| **LSTM / GRU** | Better architecture | ✅ Best long-term fix |

### Gradient Clipping (Key Technique)

```python
# In Keras, add gradient clipping to optimizer:
optimizer = tf.keras.optimizers.Adam(clipvalue=1.0)
# OR
optimizer = tf.keras.optimizers.Adam(clipnorm=1.0)
```

> Set a threshold. If any gradient exceeds it, scale it down proportionally. This prevents weight updates from becoming catastrophically large.

---

## Why LSTM Was Invented

Both problems stem from the same root: long chains of repeated multiplication during BPTT.

LSTM introduces **gates** — mechanisms that control:
- What to remember (input gate)
- What to forget (forget gate)
- What to output (output gate)

These gates create **paths for gradients to flow directly**, bypassing the long multiplication chains. This allows gradients to remain stable across hundreds of time steps.

> **Added Context**: The key innovation in LSTM is the **cell state** — a separate memory lane that information can flow through with minimal transformation (mostly addition, not multiplication). Gradient flow through addition does not suffer exponential decay or growth.

---

## Summary

```
Simple RNN
  │
  ├── Long sequences → gradient chain grows long
  │       │
  │       ├── Each factor < 1 → Vanishing gradient
  │       │     └── Forgets early inputs (long-term dependency fails)
  │       │
  │       └── Each factor > 1 → Exploding gradient
  │             └── Training becomes unstable / diverges
  │
  └── Solutions
        ├── Gradient clipping (for exploding)
        ├── Better weight init / activation functions (partial)
        └── LSTM / GRU (best, used in practice)
```
