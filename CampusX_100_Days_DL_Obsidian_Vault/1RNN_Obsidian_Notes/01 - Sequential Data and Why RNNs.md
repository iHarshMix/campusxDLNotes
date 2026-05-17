# 01 — Sequential Data and Why RNNs are Needed

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #RNN #sequential-data #ANN-limitations  
**Next**: [[02 - RNN Architecture and Forward Propagation]]

---

## What is Sequential Data?

Data where **order matters** — future values depend on past values.

| Data Type   | Example                                            |
| ----------- | -------------------------------------------------- |
| Text        | "Hey my name is Nitish" — words must stay in order |
| Time Series | Stock prices, weather readings over time           |
| Audio       | Sound waveform — sequence of amplitude values      |
| DNA         | Nucleotide sequence                                |
| Video       | Sequence of frames                                 |

**Non-sequential (tabular) data**: features like IQ, marks, gender — order doesn't matter. ANNs handle this fine.

---

## Why ANNs Cannot Handle Sequential Data

### Problem 1 — Variable Input Size
Sentences have different lengths. An ANN requires a **fixed input size**, but text has no guaranteed fixed length.

**Workaround tried**: Zero-padding (add zeros to reach max length).  
**Why it fails**:
- Vocabulary of 10,000 words × max sentence length of 100 = **1,000,000-dimensional input**
- Enormous, wasteful computation
- During inference, a 200-word input breaks a model trained on 100-word max



{for Vocabulary words to vectors- One hot encoding - i.e 10000 dimension of each word}



### Problem 2 — ANNs Have No Memory
When you dump all words into an ANN simultaneously, it treats them as an **unordered bag**. It has no concept of which word came first.

> "The cat sat on the mat" and "The mat sat on the cat" would be identical to an ANN if words are shuffled — but they are semantically very different.

**Sequence carries meaning.** ANNs cannot capture this because they have no internal memory of past inputs.

---

## The RNN Solution

> An RNN processes input **one step at a time** and maintains a **hidden state** — a memory of what it has seen so far.

This allows it to:
1. Handle variable-length sequences naturally
2. Retain context from earlier time steps when processing the current step

---

## Applications of RNNs

| Application                 | Description                                           |
| --------------------------- | ----------------------------------------------------- |
| **Sentiment Analysis**      | Text → Positive/Negative label                        |
| **Sentence Completion**     | Gmail/keyboard next-word prediction                   |
| **Image Captioning**        | Image → textual description (helps visually impaired) |
| **Machine Translation**     | Hindi → English (Google Translate)                    |
| **Question Answering**      | Paragraph + Question → Answer  --> #Use_this_in_OA    |
| **Time Series Forecasting** | Past values → future values                           |
| **Text Generation**         | Generate coherent text sequences                      |
| **Speech Recognition**      | Audio waveform → text                                 |

---

## Key Takeaway

```
ANN → tabular/fixed-size data
CNN → grid data (images, video)
RNN → sequential data (text, time series, audio)
```

> Just as CNNs revolutionized computer vision, RNNs became the foundational architecture for NLP tasks.

---

## Roadmap Ahead

```
Simple RNN architecture
    → BPTT (Backpropagation Through Time)
        → Problems: Vanishing / Exploding Gradients
            → LSTM
                → GRU
                    → Bidirectional RNN → Deep RNN
    → Types of RNN
    
    → Seq-Seq models
```
