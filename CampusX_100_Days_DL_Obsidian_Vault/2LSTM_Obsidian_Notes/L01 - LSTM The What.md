# L01 — LSTM: The What (Motivation & Core Idea)

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Prereq**: [[06 - Problems with RNN]] — vanishing gradient problem  
**Tags**: #LSTM #motivation #long-term-memory #cell-state  
**Next**: [[L02 - LSTM The How — Architecture & Gates]]

---
# Resource- 
https://colah.github.io/posts/2015-08-Understanding-LSTMs/ Blog recommended by Campusx (taken photos from here)
## Why LSTM Was Needed

Simple RNN carries all context in a **single hidden state** `h(t)`. Over long sequences this fails:

```
"Maharashtra is a beautiful state 
...
...
The language spoken there is ___"
```

By the time the RNN reaches the blank, it has mathematically diluted the word "Maharashtra" due to repeated multiplication — the **vanishing gradient problem**.

> LSTM's answer: instead of one memory lane, use **two** — one for what matters long-term, one for what's happening right now.

---

## Core Idea (The Story Intuition)

Imagine listening to a story and tracking two things in your brain:

**Short-term context** — what's happening right now (who's fighting, who just died)  
**Long-term context** — the ==overarching facts== you'll need for final judgement (who is the hero, what era is this set in)

As the story progresses your brain:
- **Adds** new important facts to long-term memory (new king appears → add to memory)
- **Removes** stale facts from long-term memory (old king dies → remove from memory)
- Uses both memories at the end to answer: *"Was this a good story?"*

RNN could only do one of these at a time. LSTM does both simultaneously.

>"Overarching" describes - *something that is all-encompassing, comprehensive, or dominant, acting as a broad, unifying theme or principle that includes or affects every part of a situation*

---

## Difference between RNN and LSTM Architecture
![[01 RNN High level Architecture.png|665]]
![[01 LSTM High Level Architecture.png|674]]
## The Two Memory Lanes

| Memory     | Technical Name          | Analogy                                        |
| ---------- | ----------------------- | ---------------------------------------------- |
| Long-term  | **Cell state** `c(t)`   | The "notes page" — facts stored carefully      |
| Short-term | **Hidden state** `h(t)` | Working memory — what you're actively thinking |

**RNN** had only `h(t)`.  
**LSTM** has both `c(t)` and `h(t)`, ***==and they interact through gates.==***

---
## The Three Gates — One-Line Summary

![[01 forget, input, output gate.png|291]]
![[01 the gates.png]]

Gates are sigmoid-activated neural network layers that produce values **between 0 and 1**, acting as switches.

| Gate            | Job                                                                                       |
| --------------- | ----------------------------------------------------------------------------------------- |
| **Forget Gate** | Decide what to *erase* from long-term memory `c(t-1)`                                     |
| **Input Gate**  | Decide what *new information* to write into `c(t)`                                        |
| **Output Gate** | Decides what part of the LSTM’s memory c(t) becomes the current output/hidden state h(t). |

**Story mapping:**
- King dies → **Forget Gate** removes him from long-term memory
- New king arrives → **Input Gate** writes him into long-term memory
- "Was the story good?" → **Output Gate** reads long-term memory and produces the answer.


---

## LSTM as a Black Box

```
Inputs at each time step t:
  ┌──────────────┐
  │  c(t-1)      │  ← long-term memory from previous step
  │  h(t-1)      │  ← short-term memory from previous step
  │  x(t)        │  ← current word/input
  └──────────────┘
         │
      [LSTM cell]
         │
  ┌──────────────┐
  │  c(t)        │  → updated long-term memory
  │  h(t)        │  → updated short-term memory / output
  └──────────────┘
```

Inside the cell, two jobs happen every time step:
1. **Update** `c(t-1)` → `c(t)` (forget old + write new)
2. **Compute** `h(t)` from `c(t)` (output gate filters the cell state)

![[01 input to output.png|469]]

---

## Why This Solves Vanishing Gradient

In RNN: information flows through repeated **multiplication** → small values decay to zero over many steps.

In LSTM: the cell state `c(t)` is updated via **addition**:
```
c(t) = f(t) ⊗ c(t-1)  +  i(t) ⊗ C̃(t)
```

If LSTM decides nothing should change:
- `f(t) = 1` → `c(t-1)` passes through unchanged
- `i(t) = 0` → nothing new added
- Result: `c(t) = c(t-1)` — **perfect preservation**

Information from 100 time steps ago can survive intact if the gates allow it. That's the core mathematical trick.

> **Added Context**: This property is sometimes called the **"constant error carousel"** — the name the original LSTM paper (Hochreiter & Schmidhuber, 1997) used to describe how the cell state allows gradients to flow without decay.

---

## LSTM vs RNN — Summary Table

| Feature | RNN | LSTM |
|---------|-----|------|
| Memory states | 1 (`h`) | 2 (`h` + `c`) |
| Long-term capability | ❌ Poor | ✅ Strong |
| Vanishing gradient | ❌ Severe | ✅ Largely solved |
| Parameters | Few | ~4× more than RNN |
| Complexity | Simple | Complex |
| When to use | Short sequences | Long sequences, NLP |
