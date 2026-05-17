# 08 — RNN Interview Questions

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #interview #revision #RNN

---

## Conceptual Questions

**Q1. Why can't we use a standard ANN for sequential data?**

ANNs require fixed-size input, but sequences have variable length. More importantly, ANNs process all inputs simultaneously with no concept of order — they have no memory of what came earlier in the sequence. Padding can fix size issues but introduces massive, wasteful computation and still doesn't solve the memory problem.

---

**Q2. What is the hidden state in an RNN? What role does it play?**

The hidden state `H_t` is a vector that acts as the network's memory. At each time step, it is computed from the current input and the previous hidden state: `H_t = tanh(X_t·Wx + H_{t-1}·Wh + b)`. It carries compressed information about everything the RNN has seen up to time step t, and is used to compute the output and the next hidden state.

---

**Q3. What is weight sharing in RNNs? Why is it important?**

The same weight matrices (`Wx`, `Wh`, `Wy`) are reused at every time step. This means:
- The model can handle variable-length sequences with a fixed number of parameters
- Learning generalizes across positions (what the model learns at position 1 applies at position 10)
- It dramatically reduces parameter count compared to unshared weights

---

**Q4. What is Backpropagation Through Time (BPTT)?**

BPTT is the algorithm for computing gradients in an RNN. Because the computation graph is unrolled across time steps, gradients must flow backward through all time steps. For weights like `Wh` that appear at every time step, the total gradient is the **sum** of gradient contributions from each time step. This summing involves chain-rule products that grow longer for earlier time steps.

---

**Q5. Explain the vanishing gradient problem in RNNs.**

During BPTT, the gradient for an early time step involves a long product: `(f'(·)·Wh)^T`. If each factor is less than 1 (which happens with tanh — its derivative is at most 1), multiplying many together drives the product toward zero exponentially fast. Early inputs then contribute almost nothing to weight updates, so the model effectively ignores them. This is why RNNs fail on long-term dependencies.

---

**Q6. What is the difference between vanishing and exploding gradients?**

| | Vanishing | Exploding |
|-|-----------|-----------|
| When | Each gradient factor < 1 | Each gradient factor > 1 |
| Effect | Gradients → 0 | Gradients → ∞ |
| Training behavior | Model ignores distant context | Loss spikes, training diverges |
| Fix | LSTM / GRU | Gradient clipping |

---

**Q7. What is gradient clipping and why is it used?**

Gradient clipping sets a maximum threshold on gradient values. If any gradient exceeds the threshold during backpropagation, it is scaled down to the threshold. This prevents weight updates from becoming catastrophically large when exploding gradients occur. It is a standard practice when training RNNs.

---

**Q8. What are the four types of RNN architectures?**

- **Many-to-One**: Sequence in, single value out. E.g., sentiment analysis.
- **One-to-Many**: Single input, sequence out. E.g., image captioning.
- **Many-to-Many (equal length)**: Sequence in, same-length sequence out. E.g., POS tagging, NER.
- **Many-to-Many (variable length)**: Sequence in, different-length sequence out. E.g., machine translation — uses Encoder-Decoder architecture.

---

**Q9. What does `return_sequences=True` do in Keras?**

By default (`False`), a SimpleRNN layer returns only the hidden state from the **last** time step. With `return_sequences=True`, it returns the hidden state from **every** time step as a sequence. This is needed when: (a) you need output at every step (NER, POS tagging), or (b) you are stacking multiple RNN layers.

---

**Q10. What is the difference between integer encoding and embedding for text?**

Integer encoding replaces words with indices and is sparse (most dimensions are zero). The Embedding layer converts these integers into dense, lower-dimensional vectors that are learned during training. Embeddings are preferred because they are compact and can capture semantic relationships — similar words end up with similar vectors.

---

**Q11. Why is machine translation a variable-length Many-to-Many problem?**

The number of words needed to express the same meaning differs across languages. English may say "I am happy" (3 words) while another language might express it in 2 or 4 words. The Encoder reads the full input sentence, encodes it into a context vector, and then the Decoder generates the output sentence word-by-word. Processing can only begin after the full input is read, since meaning depends on the whole sentence.

---

**Q12. Why are LSTM and GRU better than Simple RNNs?**

Both LSTM and GRU use gating mechanisms that control what information to remember, forget, and output. Crucially, they provide a path for gradients to flow across many time steps with minimal degradation — solving the vanishing gradient problem. LSTM has three gates (input, forget, output) and a cell state. GRU simplifies this to two gates (update, reset) and tends to be faster to train.

---

## Quick-Fire

| Question | Answer |
|----------|--------|
| Default activation in Keras SimpleRNN? | `tanh` |
| Default initial hidden state? | Zero vector |
| What shape does RNN expect? | `(batch, time_steps, features)` |
| What does the recurrent weight `Wh` connect? | `H_{t-1}` → `H_t` |
| What architecture is used for translation? | Encoder-Decoder (variable Many-to-Many) |
| Main gradient problem in long sequences? | Vanishing gradient |
| Quick fix for exploding gradient? | Gradient clipping |
| Best long-term fix for both problems? | LSTM or GRU |
