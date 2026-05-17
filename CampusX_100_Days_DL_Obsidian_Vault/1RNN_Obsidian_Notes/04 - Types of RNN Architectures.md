# 04 — Types of RNN Architectures

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #RNN #architecture #seq2seq #encoder-decoder  
**Prev**: [[03 - Text Preprocessing for RNNs]]  
**Next**: [[05 - Backpropagation Through Time (BPTT)]]

---

## Overview

RNNs are flexible: the number of inputs and outputs can be varied independently.

```
Type              Input        Output       Example
─────────────────────────────────────────────────────────
Many-to-One       Sequence     Single       Sentiment Analysis
One-to-Many       Single       Sequence     Image Captioning
Many-to-Many      Sequence     Sequence     Translation, NER
One-to-One        Single       Single       (Normal ANN — not really RNN)
```

---

## 1. Many-to-One

**Input**: Sequence of N items  
**Output**: Single value

![[04 many to one architecture 1.png|370]]
```
X1 ──► [RNN] ──►H1
X2,H1 ──► [RNN] ──►H2
X3,H2 ──► [RNN] ──► H3  ──► y
```

The RNN processes all inputs, and only after the final time step does it produce an output.

**Use Cases**:
- **Sentiment Analysis** — read full review → positive / negative
- **Star Rating Prediction** — read review → 1–5 star rating
- **Text Classification** — read document → category label

---

## 2. One-to-Many
![[04 one to many.png|226]]

**Input**: Single data point (non-sequential)  e.g- image
**Output**: Sequence of items eg. sentences, time series

```
X ──► [RNN] ──► Y1
              ──► Y2
              ──► Y3
              ──► ...
```

The single input is given once, then the RNN generates outputs step by step. Each output is fed back as input to the next step.

**Use Cases**:
- **Image Captioning** — image (CNN features) → generated sentence
  - Great assistive tool: a blind person's phone camera captures scenes → RNN generates text → text-to-speech reads it aloud
- **Music Generation** — seed input → sequence of musical notes

---

## 3. Many-to-Many

**Input**: Sequence  
**Output**: Sequence

Two subtypes:

### 3a. Same Length (Synchronized)

Output at **every** time step — input and output have the same length.
![[04 many to many same length.png|277]]

```
X1 ──► [RNN] ──► Y1
X2 ──► [RNN] ──► Y2
X3 ──► [RNN] ──► Y3
```

**Use Cases**:
- **POS(Parts of speech) Tagging** — every word → its part-of-speech tag
- **Named Entity Recognition (NER)** — every word → entity type (person, place, time, etc.)

Example:
```
Input:   Let's  meet  at  7PM  at  the  airport
Tags:    O      O     O   TIME  O   O    LOCATION
```

### 3b. Variable Length (Encoder-Decoder)

Output starts **only after all inputs are processed**. Input and output lengths can differ.

![[04 many to many asynchronized also called encoder-decoder.png|356]]

```
Encoder phase:         Decoder phase:
X1 ──► [RNN] ──►      
X2 ──► [RNN] ──►      
X3 ──► [RNN] ──►  
X4 ──► [RNN] ──► [C] ──► Y1
       [RNN] ──► Y2
       [RNN] ──► Y3
```
Where `[C]` is the context vector — the final hidden state from the encoder.

**Why wait for all input before generating output?**  
Translation is not word-by-word. You read the full sentence first, grasp its grammar and meaning, then translate. Word-by-word translation loses context and grammatical structure.

**Use Cases**:
- **Machine Translation** — "Hey my name is Nitish" → "Mera naam Nitish hai"
- **Summarization** — long document → short summary
- **Chatbot responses** — question → answer

> **Added Context**: This Encoder-Decoder pattern is the foundation of the **Seq2Seq** architecture. In later modules, an **Attention Mechanism** is added on top to help the decoder "look back" at specific encoder time steps, rather than relying on just the final context vector. This led directly to the **Transformer** architecture.

---

## 4. One-to-One

**Input**: Single  
**Output**: Single  

This is effectively a normal feedforward neural network (ANN/CNN) — no recurrence, no time steps.

**Example**: Image Classification — image → cat/dog label

> This category is included only for perspective. Technically, it is **not** an RNN.

---

## Summary Table

| Type | Input | Output | Real RNN? | Example |
|------|-------|--------|-----------|---------|
| Many-to-One | Sequence | Single | ✅ | Sentiment analysis |
| One-to-Many | Single | Sequence | ✅ | Image captioning |
| Many-to-Many (same) | Sequence | Sequence (equal len) | ✅ | POS tagging, NER |
| Many-to-Many (variable) | Sequence | Sequence (any len) | ✅ | Machine translation |
| One-to-One | Single | Single | ❌ | Image classification |
