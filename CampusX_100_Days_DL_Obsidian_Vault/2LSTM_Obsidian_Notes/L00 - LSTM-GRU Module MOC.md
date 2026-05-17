# 🧠 LSTM, GRU & Advanced RNNs — Map of Content

**Source**: CampusX — 100 Days of Deep Learning (LSTM–BiRNN block)  
**Prerequisite**: [[00 - RNN Module MOC]] — complete RNN module first  
**Tags**: #deep-learning #LSTM #GRU #BiRNN #DeepRNN

---

## 📌 Learning Flow (follow in order)

| #   | Note                                           | Core Idea                                                 |
| --- | ---------------------------------------------- | --------------------------------------------------------- |
| 1   | [[L01 - LSTM The What]]                        | Why LSTM exists; long-term vs short-term memory intuition |
| 2   | [[L02 - LSTM The How — Architecture & Gates]]  | All 3 gates, 6 equations, cell state mechanics            |
| 3   | [[L03 - LSTM Practical — Next Word Predictor]] | Dataset prep, architecture, text generation pipeline      |
| 4   | [[L04 - GRU — Gated Recurrent Unit]]           | Simpler 2-gate alternative to LSTM; full derivation       |
| 5   | [[L05 - Deep RNNs — Stacked RNNs]]             | Stacking layers vertically for hierarchical learning      |
| 6   | [[L06 - Bidirectional RNN and BiLSTM]]         | Processing sequences in both directions                   |

---

## 🗂️ Reference Notes

- [[L07 - LSTM-GRU Revision Summary]] — One-page cheat sheet
- [[L08 - LSTM-GRU Interview Questions]] — Common Q&A

---

## 🗺️ Concept Map

```
Problem: Simple RNN forgets over long sequences (vanishing gradient)
         └── See [[06 - Problems with RNN]]
                │
                ▼
         LSTM (1997) — Two memory lanes
           ├── Cell State  c(t) = long-term memory
           ├── Hidden State h(t) = short-term memory
           └── 3 Gates:
               ├── Forget Gate   f(t) = what to erase from c(t)
               ├── Input Gate    i(t) = what to write to c(t)
               └── Output Gate   o(t) = what to expose as h(t)
                │
                ▼
         GRU (2014) — Simpler, single memory lane
           ├── Hidden State h(t) only (no cell state)
           └── 2 Gates:
               ├── Reset Gate  r(t) = how much past to forget when writing
               └── Update Gate z(t) = balance old vs new memory
                │
                ▼
         Advanced Architectures
           ├── Deep/Stacked RNN — layers stacked vertically
           │     └── return_sequences=True on all but last layer
           └── Bidirectional RNN — two RNNs reading ← and →
                 └── Concatenate outputs at each time step
```

---

## ⚡ Key Equations at a Glance

**LSTM** (6 equations):
```
f(t) = σ(Wf·[h(t-1), x(t)] + bf)          ← forget gate
i(t) = σ(Wi·[h(t-1), x(t)] + bi)           ← input gate
C̃(t) = tanh(Wc·[h(t-1), x(t)] + bc)       ← candidate
c(t) = f(t)⊗c(t-1) + i(t)⊗C̃(t)           ← cell state update
o(t) = σ(Wo·[h(t-1), x(t)] + bo)           ← output gate
h(t) = o(t) ⊗ tanh(c(t))                   ← hidden state
```

**GRU** (4 equations):
```
r(t) = σ(Wr·[h(t-1), x(t)] + br)           ← reset gate
h̃(t) = tanh(Wc·[r(t)⊗h(t-1), x(t)] + bc) ← candidate
z(t) = σ(Wz·[h(t-1), x(t)] + bz)           ← update gate
h(t) = (1-z(t))⊗h(t-1) + z(t)⊗h̃(t)       ← final hidden state
```

---

## 🔭 What Comes Next (Beyond this module)

- Encoder-Decoder / Seq2Seq models
- Attention Mechanism
- Transformers → BERT, GPT
