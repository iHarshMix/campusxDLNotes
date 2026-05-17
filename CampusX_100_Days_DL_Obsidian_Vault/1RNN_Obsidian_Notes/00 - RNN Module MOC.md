# 🧠 Recurrent Neural Networks — Map of Content

**Source**: CampusX Deep Learning Playlist (Videos 1–6 on RNNs)  
**Status**: Complete module  
**Tags**: #deep-learning #RNN #NLP #sequential-data

---

## 📌 Learning Flow (follow in order)

| #   | Note                                                                                          | Core Idea                                                        |
| --- | --------------------------------------------------------------------------------------------- | ---------------------------------------------------------------- |
| 1   | [[01 - Sequential Data and Why RNNs]]                                                         | Why ANNs fail on sequences; motivation for RNNs                  |
| 2   | [[02 - RNN Architecture and Forward Propagation]]                                             | How an RNN cell works; weight structure; forward pass math       |
| 3   | [[03 - Text Preprocessing for RNNs]] | Converting text → numbers; integer encoding, padding, embeddings |
| 4   | [[04 - Types of RNN Architectures]]                                                           | Many-to-One, One-to-Many, Many-to-Many, encoder-decoder          |
| 5   | [[05 - Backpropagation Through Time (BPTT)]]                                                  | How gradients flow backward through time steps                   |
| 6   | [[06 - Problems with RNN]]                                                                    | Long-term dependency, vanishing & exploding gradients            |

---

## 🗂️ Reference Notes

- [[07 - RNN Revision Summary]] — Quick-revision one-pager
- [[08 - RNN Interview Questions]] — Common interview Q&A

---

## 🗺️ Concept Map

```
Sequential Data
      │
      ▼
Why ANNs fail? ──► Variable length, no memory, ignores order
      │
      ▼
RNN Architecture
  ├── RNN Cell: Ht = tanh(Xt·Wx + Ht-1·Wh + b)
  ├── Weight sharing across time steps
  └── Forward propagation = unfolding through time
      │
      ├── Text Preprocessing
      │     ├── Integer Encoding + Padding
      │     └── Embedding Layer (dense, semantic)
      │
      ├── RNN Types
      │     ├── Many-to-One  (Sentiment Analysis)
      │     ├── One-to-Many  (Image Captioning)
      │     └── Many-to-Many (Translation, NER, POS tagging)
      │
      ├── BPTT (Backpropagation Through Time)
      │     └── Gradients summed across all time steps
      │
      └── Problems
            ├── Long-term dependency (forgetting distant inputs)
            ├── Vanishing gradient → use LSTM / GRU
            └── Exploding gradient → use gradient clipping
```

---

## 🔭 What Comes Next (Beyond this module)

- [[LSTM]] — Solves long-term dependency problem
- [[GRU]] — Lighter alternative to LSTM
- Bidirectional RNNs
- Stacked / Deep RNNs
- Encoder-Decoder / Seq2Seq models
- Attention Mechanism → Transformers
