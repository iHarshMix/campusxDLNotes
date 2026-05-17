# 03c — Practical: Embedding Layer + SimpleRNN on IMDB

**Module**: [[00 - RNN Module MOC]]  
**Related Theory**: [[03 - Text Preprocessing for RNNs]]  
**Previous Practical**: [[03b - Practical Integer Encoding + SimpleRNN]]  
**Notebook**: `sentiment_analysis_simplernn_approach2.ipynb`  
**Tags**: #RNN #practical #keras #embedding #sentiment-analysis #IMDB

---

## Connection to Theory Note

> This notebook is the **practical proof** of [[03 - Text Preprocessing for RNNs]] — specifically **Approach 2: Embedding Layer**, which fixes every disadvantage of Approach 1.

| Theory (Note 03)       | Note 03b (Approach 1)    | This Notebook (Approach 2)             |
| ---------------------- | ------------------------ | -------------------------------------- |
| Sparse representation  | ✅ Proven — raw integers  | ✅ Fixed — dense vectors                |
| No semantic meaning    | ✅ Proven — ~50% accuracy | ✅ Fixed — words get meaningful vectors |
| Embedding is learnable | —                        | ✅ Trained jointly with RNN #imp        |
| Result                 | ❌ ~50% (random)          | ✅ ~80% validation accuracy             |

**The single change**: insert `Embedding()` between the padded integers and the `SimpleRNN` layer.

---

## Part 1 — Embedding Demo on Small Custom Dataset

### Setup: Same corpus, no OOV token this time

```python
docs = ['go india',
        'india india',
        'hip hip hurray',
        'jeetega bhai jeetega india jeetega',
        'bharat mata ki jai',
        'kohli kohli',
        'sachin sachin',
        'dhoni dhoni',
        'modi ji ki jai',
        'inquilab zindabad']

from keras.preprocessing.text import Tokenizer
tokenizer = Tokenizer()          # No oov_token here (unlike Approach 1)
tokenizer.fit_on_texts(docs)
```
> [!remember] `fit_on_texts` always expects a **list of documents**.
> - Here `docs` is already a list of strings → passed directly as `fit_on_texts(docs)`.
> - In [[L03b - Practical Stacked LSTM Next Word Predictor]], `faqs` is a single string → must be wrapped as `fit_on_texts([faqs])` to make it a list of one document.
> - If you pass a raw string without `[ ]`, the tokenizer treats each **character** as a separate document — vocabulary becomes single letters, not words.

> Notice: No `oov_token` → vocabulary size = **17** (not 18).  
> Approach 1 had 18 because `<nothing>` occupied index 1.

```python
len(tokenizer.word_index)   # → 17
```

---

### Integer encoding + padding (same as before)

```python
sequences = tokenizer.texts_to_sequences(docs)
```

```
[[9, 1], [1, 1], [3, 3, 10], [2, 11, 2, 1, 2],
 [12, 13, 4, 5], [6, 6], [7, 7], [8, 8],
 [14, 15, 4, 5], [16, 17]]
```

```python
from keras.utils import pad_sequences
sequences = pad_sequences(sequences, padding='post')
```

```
array([[ 9,  1,  0,  0,  0],
       [ 1,  1,  0,  0,  0],
       [ 3,  3, 10,  0,  0],
       [ 2, 11,  2,  1,  2],
       [12, 13,  4,  5,  0],
       [ 6,  6,  0,  0,  0],
       [ 7,  7,  0,  0,  0],
       [ 8,  8,  0,  0,  0],
       [14, 15,  4,  5,  0],
       [16, 17,  0,  0,  0]])
```

> This is the **same padded integer array** as Approach 1. The difference starts at the model layer.

---

### Embedding Layer — Standalone Demo

```python
model = Sequential()
model.add(Embedding(17, output_dim=2, input_length=5))
model.summary()
```

```
Layer (type)          Output Shape     Param #
================================================
embedding (Embedding) (None, 5, 2)     34
================================================
Total params: 34
```

#### Why 34 parameters?

```
vocab_size  = 17
output_dim  = 2

Weight matrix = 17 × 2 = 34
```

Each of the 17 words gets a **2-dimensional dense vector**.  
These 34 values are the learnable parameters of the embedding layer.

#### Output shape explained #imp_shape

```
Input:  (batch, 5)        → 5 padded integers per sentence
Output: (batch, 5, 2)     → each integer replaced by a 2D vector
```

==So for every sentence of 5 words, the Embedding layer outputs a `5 × 2` matrix — one 2D vector per word.==

![[03 embedding layer input to output for one sentence input, each word in 17 dim num encoded.png]]
---

### Seeing the Embedding Output (Before Training)

```python
model.compile('adam', 'accuracy')
pred = model.predict(sequences)
print(pred)
```

```
[[[-0.03378457 -0.0223366 ]    ← vector for 'go'
  [-0.01869411  0.0397962 ]    ← vector for 'india'
  [ 0.04738592  0.03497881]    ← vector for padding (0)
  [ 0.04738592  0.03497881]    ← vector for padding (0)
  [ 0.04738592  0.03497881]]   ← vector for padding (0)
 ...
```

**Key observations:**
- Every word has its own 2D vector (initially random — not yet trained)
- All padding zeros (`0`) map to the **same vector** `[0.04738592, 0.03497881]` — they share index 0 in the weight matrix
- After training on the actual task, similar words will move closer together in this 2D space
- This is what "learning semantic meaning" looks like at its most minimal (2D)

---

## Part 2 — IMDB Sentiment Analysis with Embedding + SimpleRNN

### Load and Pad Data

```python
from keras.datasets import imdb
from keras.utils import pad_sequences

(X_train, y_train), (X_test, y_test) = imdb.load_data()

X_train = pad_sequences(X_train, padding='post', maxlen=50)
X_test  = pad_sequences(X_test,  padding='post', maxlen=50)

X_train.shape   # → (25000, 50)
```

> Same data loading as Approach 1 — difference is only in the model.

---

### Build the Model

```python
model = Sequential()
model.add(Embedding(10000, 2, 50))          # vocab=10000, embed_dim=2, input_len=50
model.add(SimpleRNN(32, return_sequences=False))
model.add(Dense(1, activation='sigmoid'))

model.summary()
```

```
Layer (type)          Output Shape     Param #
================================================
embedding (Embedding) (None, None, 2)  20,000    <- 100000x2
simple_rnn (SimpleRNN)(None, 32)        1,120    <- 2x32 + 32x32 + 32
dense (Dense)         (None, 1)            33
================================================
Total params: 21,153
```

#### Parameter breakdown

**Embedding layer — 20,000**
```
vocab_size × embed_dim = 10,000 × 2 = 20,000
```

**SimpleRNN layer — 1,120**
```
input to hidden:    2  × 32 =   64   (input is now 2D from Embedding)
hidden to hidden:   32 × 32 = 1024
bias:                      =   32
Total = 64 + 1024 + 32    = 1,120
```

> Compare with Approach 1's SimpleRNN: **1,088 params** (input_size=1).  
> Here it's **1,120** because input_size=2 (embedding dimension).  
> The 32-param difference = `(2-1) × 32 = 32`.

**Dense layer — 33**
```
32 × 1 + 1 = 33
```

---

### Train the Model

```python
model.compile(optimizer='adam',
              loss='binary_crossentropy',
              metrics=['acc'])

history = model.fit(X_train, y_train,
                    epochs=5,
                    validation_data=(X_test, y_test))
```

#### Training Results

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|-----------|-----------|---------|---------|
| 1 | 0.5801 | 67.3% | 0.4433 | **79.8%** |
| 2 | 0.3524 | 85.1% | 0.4430 | **80.5%** |
| 3 | 0.2040 | 92.2% | 0.5460 | 78.3% |
| 4 | 0.0823 | 97.4% | 0.6990 | 78.2% |
| 5 | 0.0352 | 98.9% | 0.8774 | 76.7% |

---

### Reading the Results #imp_result_app1VSapp2

**Approach 2 vs Approach 1 (~50% accuracy):**

| | Approach 1 | Approach 2 |
|-|-----------|-----------|
| Best val accuracy | ~50% | **80.5%** |
| Model learned anything? | ❌ No | ✅ Yes |
| Why? | Raw integers = meaningless magnitudes | Embeddings = meaningful dense vectors |

**Overfitting is visible from Epoch 3:**

```
Train acc keeps rising  →  98.9% by Epoch 5
Val acc starts falling  →  76.7% by Epoch 5
```

This gap = **overfitting** — the model memorizes training data but loses generalization.

**Why does overfitting happen here?**
- `embed_dim=2` is very small — the model has limited capacity to represent word meaning
- Only first 50 words used — truncates most review content
- No regularization (dropout, L2, etc.)

---

### How to Improve (Next Steps)

| Problem | Fix |
|---------|-----|
| Overfitting | Add `Dropout` layer after RNN |
| Low embed_dim | Increase `output_dim` to 32, 64, or 128 |
| Truncation at 50 words | Increase `maxlen` (trade-off: more compute) |
| SimpleRNN limitations | Switch to `LSTM` or `GRU` |
| Small embedding data | Use pretrained embeddings (GloVe, Word2Vec) |

---

## Side-by-Side: Approach 1 vs Approach 2

```
Approach 1 (03b)                    Approach 2 (03c)
─────────────────────────────────────────────────────
integers → SimpleRNN                integers → Embedding → SimpleRNN
input_shape=(50, 1)                 Embedding(10000, 2, 50) + RNN
SimpleRNN params: 1,088             SimpleRNN params: 1,120
Total params: 1,121                 Total params: 21,153
Val accuracy: ~50%  ❌              Val accuracy: ~80%  ✅
No semantic info                    Dense vectors with learned meaning
```

---

## Key API Notes

```python
# Embedding layer
Embedding(input_dim, output_dim, input_length)
# input_dim   = vocabulary size (number of unique words)
# output_dim  = size of dense vector per word (embedding dimension)
# input_length= length of input sequences after padding

# Output shape: (batch_size, input_length, output_dim)
# e.g. Embedding(10000, 2, 50) → output (batch, 50, 2)

# The Embedding layer feeds directly into SimpleRNN
# RNN sees a sequence of dense vectors instead of raw integers
```

> **Added Context**: `embed_dim=2` is used here only to keep things interpretable (you could even plot words in 2D space). In real projects, `embed_dim=32`, `64`, or `128` are common choices depending on vocabulary size and task complexity.
