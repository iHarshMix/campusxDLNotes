# L08 — LSTM, GRU & Advanced RNNs: Interview Questions

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Tags**: #interview #revision #LSTM #GRU #BiRNN

---

## LSTM

**Q1. Why was LSTM invented? What problem does it solve?**  
SimpleRNN uses a single hidden state `h(t)` to carry all context. Over long sequences, repeated multiplication during BPTT causes gradients to vanish — the network forgets early inputs. LSTM introduces a second memory lane, the **cell state** `c(t)`, that updates via addition rather than multiplication. This allows information from early time steps to survive without degrading, solving the long-term dependency problem.

---

**Q2. What are the two memory states in LSTM and what does each represent?**  
- **Cell state** `c(t)`: long-term memory — carries important information across many time steps with minimal transformation.  
- **Hidden state** `h(t)`: short-term memory — the working context for the current step, also used as the output.  
They interact through the three gates.

---

**Q3. What are the three gates in LSTM? What does each do?**  
- **Forget gate** `f(t)`: sigmoid output (0–1). Controls how much of `c(t-1)` to erase. `f=0` → erase all; `f=1` → keep all.  
- **Input gate** `i(t)`: sigmoid output. Acts as a filter deciding which parts of the candidate `C̃(t)` to actually write into `c(t)`.  
- **Output gate** `o(t)`: sigmoid output. Controls which parts of `c(t)` to expose as the hidden state `h(t)`.

---

**Q4. Why does LSTM use tanh for the candidate and sigmoid for gates?**  
Sigmoid produces values in (0,1), making it suitable for **gates** — binary-like switches that decide "how much" of something to pass (0 = block, 1 = allow).  
Tanh produces values in (-1,1), making it suitable for **content** — it can represent both increases and decreases in the memory values.

---

**Q5. How does LSTM solve the vanishing gradient problem mathematically?**  
Cell state update: `c(t) = f(t)⊗c(t-1) + i(t)⊗C̃(t)`. The **addition** operation means gradients flow directly back through `c(t)` without being multiplied repeatedly. If the gates keep `f(t)=1` and `i(t)=0`, then `c(t) = c(t-1)` — information is perfectly preserved and gradients pass unchanged. Contrast with RNN where gradients travel through a long chain of multiplications.

---

**Q6. Write the 6 LSTM equations from memory.**
```
f(t)  = σ( Wf·[h(t-1), x(t)] + bf )
i(t)  = σ( Wi·[h(t-1), x(t)] + bi )
C̃(t) = tanh( Wc·[h(t-1), x(t)] + bc )
c(t)  = f(t)⊗c(t-1) + i(t)⊗C̃(t)
o(t)  = σ( Wo·[h(t-1), x(t)] + bo )
h(t)  = o(t) ⊗ tanh(c(t))
```

---

**Q7. How many parameters does an LSTM cell have?**  
`4 × (d·h + h² + h)` where d = input dimension, h = hidden units.  
Factor of 4 comes from 4 weight matrices: Wf, Wi, Wc, Wo.  
Each matrix shape: `h × (d+h)`, each bias: `h`.

---

## GRU

**Q8. Why was GRU introduced if LSTM already solved the problem?**  
LSTM has 3 gates, 2 memory states, and 4× the parameters of a SimpleRNN. On large datasets, this makes training slow. GRU (2014) simplifies this to 2 gates and 1 memory state, achieving comparable performance with fewer parameters and faster training.

---

**Q9. What are the two GRU gates? What does each do?**  
- **Reset gate** `r(t)`: decides how much of `h(t-1)` to use when building the candidate `h̃(t)`. Low reset = ignore most of past memory; high reset = use most of past.  
- **Update gate** `z(t)`: decides the balance between old memory `h(t-1)` and new candidate `h̃(t)`. High z = trust new candidate; low z = preserve old memory.

---

**Q10. Write the 4 GRU equations.**
```
r(t)  = σ( Wr·[h(t-1), x(t)] + br )
h̃(t) = tanh( Wc·[r(t)⊗h(t-1), x(t)] + bc )
z(t)  = σ( Wz·[h(t-1), x(t)] + bz )
h(t)  = (1-z(t))⊗h(t-1) + z(t)⊗h̃(t)
```

---

**Q11. What does `(1-z)⊗h(t-1) + z⊗h̃(t)` achieve?**  
It linearly interpolates between old and new memory. `z` and `(1-z)` are complementary, so they always sum to 1 — the update gate allocates 100% of the "budget" between preserving old and adopting new. High z = mostly new; low z = mostly old.

---

**Q12. When would you choose GRU over LSTM?**  
GRU is preferable when: compute/memory is limited, the dataset is small-to-medium, or training speed matters. LSTM may be better for very long sequences with complex dependencies. In practice, benchmark both — there's no universal answer.

---

## Deep RNNs

**Q13. What is a Deep (Stacked) RNN and why is it useful?**  
Stacking multiple RNN layers vertically, where each layer receives the output sequence of the layer below. This allows learning **hierarchical features** — lower layers capture word-level patterns, higher layers capture phrase/sentence-level semantics. Use when a single-layer model underperforms on a complex task.

---

**Q14. Why must `return_sequences=True` be set on intermediate RNN layers?**  
The next RNN layer expects a sequence input — one vector per time step. If `return_sequences=False`, only the last time step is passed, giving the next layer a single vector instead of a sequence. It would then process just 1 time step and lose all temporal structure.

---

**Q15. What are the risks of Deep RNNs?**  
(1) **Overfitting** — more parameters with limited data. Fix: Dropout between layers.  
(2) **Longer training time** — gradients flow along both time and depth axes, requiring more computation. GPU recommended.

---

## Bidirectional RNNs

**Q16. What is a Bidirectional RNN and why is it needed?**  
A BiRNN runs two separate RNNs in parallel: one reads left→right, one reads right→left. At each time step the outputs are concatenated. This gives the model access to both past and **future** context at every step. Needed when the meaning of a word depends on what follows it — e.g., "Amazon" is a company or a river depending on later words like "website" or "river".

---

**Q17. What are the backward RNN equations vs forward RNN equations?**  
Forward: `h→(t) = tanh(Wf·h→(t-1) + U·x(t) + bf)` — uses previous time step `t-1`.  
Backward: `h←(t) = tanh(Wb·h←(t+1) + U·x(t) + bb)` — uses **next** time step `t+1`.

---

**Q18. How does `Bidirectional()` affect parameter count and output shape?**  
Parameters **double** — two full, separate RNNs. Output shape **doubles** in the last dimension — both hidden states are concatenated: `Bidirectional(LSTM(n))` → output dim = `2n`.

---

**Q19. Why can't Bidirectional RNNs be used for real-time speech recognition?**  
The backward RNN must process the sequence from end to start, so it cannot begin until the full input is received. In real-time streaming, input arrives incrementally — waiting for the complete sequence introduces unacceptable latency. Unidirectional RNNs can process each token as it arrives.

---

**Q20. List good use cases for BiLSTM vs cases where it should be avoided.**  
Use BiLSTM for: NER, POS tagging, machine translation, sentiment analysis, offline time-series forecasting — tasks where the full input is available.  
Avoid BiLSTM for: real-time speech recognition, live translation, any streaming task where input arrives sequentially and low latency is required.

---

## Quick-Fire

| Question | Answer |
|----------|--------|
| How many gates in LSTM? | 3 — Forget, Input, Output |
| How many gates in GRU? | 2 — Reset, Update |
| LSTM param multiplier vs RNN | 4× |
| GRU param multiplier vs RNN | 3× |
| Cell state activation at output | tanh (squishes to -1,1) |
| Which gate uses tanh in LSTM? | Candidate only (all others use sigmoid) |
| Which gate uses tanh in GRU? | Candidate only (r and z use sigmoid) |
| BiRNN output dim if LSTM(n)? | 2n |
| return_sequences for stacking? | True on all but last layer |
| Best for real-time streaming? | Unidirectional LSTM or GRU |
| Loss for multi-class word prediction? | categorical_crossentropy |
| Loss for binary sentiment? | binary_crossentropy |
