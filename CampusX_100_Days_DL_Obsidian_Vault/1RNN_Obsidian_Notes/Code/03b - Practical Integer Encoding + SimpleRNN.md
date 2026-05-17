# 03b — Practical: Integer Encoding + SimpleRNN on IMDB

**Module**: [[00 - RNN Module MOC]]  
**Related Theory**: [[03 - Text Preprocessing for RNNs]]  
**Notebook**: `integer_encoding_simplernn.ipynb`  
**Tags**: #RNN #practical #keras #integer-encoding #sentiment-analysis #IMDB

---

## Connection to Theory Note

> This notebook is the **practical proof** of [[03 - Text Preprocessing for RNNs]] — specifically **Approach 1: Integer Encoding + Padding**.

| Theory (Note 03) | This Notebook |
|-----------------|---------------|
| Approach 1 — Integer Encoding | ✅ Implemented with `Tokenizer` + `texts_to_sequences` |
| Padding to fix variable length | ✅ `pad_sequences(maxlen=50)` |
| Disadvantage: sparse, no meaning | ✅ **Proven** — model stuck at ~50% accuracy |
| Approach 2 — Embedding (fix) | ⏭ Next notebook |

**The disadvantages stated in Note 03, confirmed here:**
- Raw integers carry no semantic meaning (`india=2` is not "less than" `go=10`)
- No information about word similarity or context
- Result: model cannot learn anything → ~50% accuracy (random guessing)

---

## What This Notebook Covers

This notebook implements **Approach 1** from [[03 - Text Preprocessing for RNNs]] end-to-end:

```
Raw text
  → Tokenizer (build vocab + assign indices)
  → texts_to_sequences (words → integers)
  → pad_sequences (uniform length)
  → SimpleRNN model
  → Train & evaluate → ❌ ~50% accuracy (shows why Embedding is needed)
```

---

## Part 1 — Tokenizer on a Small Custom Dataset

### Step 1: Define the corpus

```python
import numpy as np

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
```

10 sentences, mixed word frequencies.

---

### Step 2: Create and fit Tokenizer

> [!remember] `fit_on_texts` always expects a **list of documents**.
> - Here `docs` is already a list of strings → passed directly as `fit_on_texts(docs)`.
> - In [[L03b - Practical Stacked LSTM Next Word Predictor]], `faqs` is a single string → must be wrapped as `fit_on_texts([faqs])` to make it a list of one document.
> - If you pass a raw string without `[ ]`, the tokenizer treats each **character** as a separate document — vocabulary becomes single letters, not words.

```python
from keras.preprocessing.text import Tokenizer

tokenizer = Tokenizer(oov_token='<nothing>')
tokenizer.fit_on_texts(docs)
```

> `oov_token='<nothing>'` → any unknown word seen during prediction gets replaced with this token instead of being dropped silently. It always gets **index 1**.

---

### Step 3: Inspect the Tokenizer

#### `word_index` — vocabulary with assigned indices

```python
tokenizer.word_index
```

```
{'<nothing>': 1,
 'india': 2,       # most frequent → lowest index
 'jeetega': 3,
 'hip': 4,
 'ki': 5,
 'jai': 6,
 'kohli': 7,
 'sachin': 8,
 'dhoni': 9,
 'go': 10,
 'hurray': 11,
 'bhai': 12,
 'bharat': 13,
 'mata': 14,
 'modi': 15,
 'ji': 16,
 'inquilab': 17,
 'zindabad': 18}
```

> 💡 Keras assigns **lower indices to more frequent words** — `india` appears 4 times so it gets index 2 (after the OOV token).

---

#### `word_counts` — how many times each word appears

```python
tokenizer.word_counts
```

```
OrderedDict([('go', 1), ('india', 4), ('hip', 2), ('hurray', 1),
             ('jeetega', 3), ('bhai', 1), ('bharat', 1), ('mata', 1),
             ('ki', 2), ('jai', 2), ('kohli', 2), ('sachin', 2),
             ('dhoni', 2), ('modi', 1), ('ji', 1),
             ('inquilab', 1), ('zindabad', 1)])
```

---

#### `document_count` — total number of sentences fitted

```python
tokenizer.document_count   # → 10
```

---

### Step 4: Convert text → integer sequences

```python
sequences = tokenizer.texts_to_sequences(docs)
sequences
```

```
[[10, 2],          # 'go india'
 [2, 2],           # 'india india'
 [4, 4, 11],       # 'hip hip hurray'
 [3, 12, 3, 2, 3], # 'jeetega bhai jeetega india jeetega'
 [13, 14, 5, 6],   # 'bharat mata ki jai'
 [7, 7],           # 'kohli kohli'
 [8, 8],           # 'sachin sachin'
 [9, 9],           # 'dhoni dhoni'
 [15, 16, 5, 6],   # 'modi ji ki jai'
 [17, 18]]         # 'inquilab zindabad'
```

> Note: Sequences have **different lengths** (2 to 5). This is why padding is needed next.

---

### Step 5: Pad sequences

```python
from keras.utils import pad_sequences

sequences = pad_sequences(sequences, padding='post')
```

```
array([[10,  2,  0,  0,  0],
       [ 2,  2,  0,  0,  0],
       [ 4,  4, 11,  0,  0],
       [ 3, 12,  3,  2,  3],   # longest sentence — no padding needed
       [13, 14,  5,  6,  0],
       [ 7,  7,  0,  0,  0],
       [ 8,  8,  0,  0,  0],
       [ 9,  9,  0,  0,  0],
       [15, 16,  5,  6,  0],
       [17, 18,  0,  0,  0]], dtype=int32)
```

> `padding='post'` → zeros added **after** the sequence.  
> `padding='pre'` → zeros added **before** the sequence (also valid).  
> Max length is automatically set to the longest sequence (5 here).

---

## Part 2 — IMDB Sentiment Analysis with SimpleRNN

### Load IMDB Dataset

```python
from keras.datasets import imdb
from keras import Sequential
from keras.layers import Dense, SimpleRNN, Embedding, Flatten
from keras.utils import pad_sequences

(X_train, y_train), (X_test, y_test) = imdb.load_data()
```

| Property | Value |
|----------|-------|
| Training samples | 25,000 |
| Test samples | 25,000 |
| Labels | 1 = Positive, 0 = Negative |
| Format | Already integer-encoded |

> The IMDB dataset is pre-tokenized — words are already replaced with integers. No need to run `Tokenizer` again.

---

### Pad to Fixed Length

```python
# Review lengths vary — e.g. X_train[2] has 141 words
len(X_train[2])   # → 141

X_train = pad_sequences(X_train, padding='post', maxlen=50)
X_test  = pad_sequences(X_test,  padding='post', maxlen=50)
```

> `maxlen=50` → keep only the **first 50 words** of each review.  
> Reviews shorter than 50 → padded with zeros.  
> Reviews longer than 50 → **truncated** from the end.  --> trimming 
> This reduces training time but loses information from longer reviews.

After padding:
```
X_train shape: (25000, 50)
X_test shape:  (25000, 50)
```

---

### Build the Model

```python
model = Sequential()
model.add(SimpleRNN(32, input_shape=(50, 1), return_sequences=False))
model.add(Dense(1, activation='sigmoid'))

model.summary()
```

```
Model: "sequential"
_________________________________________________________________
 Layer (type)         Output Shape          Param #
=================================================================
 simple_rnn (SimpleRNN)   (None, 32)         1088
 dense (Dense)            (None, 1)            33
=================================================================
Total params: 1,121
```

#### Why 1088 parameters in SimpleRNN?

![[03 approach 1 architecture.png]]

==Imp-> input_size= 1== 
```
input_size  = 1   (each time step = one integer)
hidden_size = 32

Wx  (input→hidden):    1  × 32  =  32
Wh  (hidden→hidden):   32 × 32  = 1024
b_h (bias):                  32
Total = 32 + 1024 + 32 = 1088 ✅
```

#### Why 33 parameters in Dense?

```
Wy  (hidden→output):  32 × 1 = 32
b_y (bias):                     1
Total = 33 ✅
```

---

### Train the Model

```python
model.compile(loss='binary_crossentropy',
              optimizer='adam',
              metrics=['accuracy'])

model.fit(X_train, y_train, epochs=5, validation_data=(X_test, y_test))
```

#### Training Results

| Epoch | Train Loss | Train Acc | Val Loss | Val Acc |
|-------|-----------|-----------|---------|---------|
| 1 | 0.6929 | 50.6% | 0.6955 | 50.5% |
| 2 | 0.6931 | 50.3% | 0.6945 | 50.2% |
| 3 | 0.6927 | 50.9% | 0.6967 | 50.1% |
| 4 | 0.6927 | 50.9% | 0.6942 | 50.4% |
| 5 | 0.6928 | 50.6% | 0.6957 | 50.5% |

> Accuracy stuck at ~50% — essentially **random guessing**.

---

## Why Did the Model Fail?

This is the key learning from this notebook:

| Reason                           | Explanation                                                                                                                                   |
| -------------------------------- | --------------------------------------------------------------------------------------------------------------------------------------------- |
| **Raw integers have no meaning** | Feeding `[10, 2, 0, 0, 0]` directly to RNN treats each number as a magnitude — `india=2` appears "smaller" than `go=10`, which is meaningless |
| **No semantic relationship**     | Integer encoding carries zero information about word similarity or meaning                                                                    |
| **Truncation to 50 words**       | Long reviews lose most of their content                                                                                                       |
| **No embedding layer**           | The fix — embedding converts integers into dense, meaningful vectors before the RNN sees them -> [[03c - Practical Embedding + SimpleRNN]]    |

> 💡 **This poor result is intentional** — it demonstrates *why* the Embedding layer is necessary. See the next notebook where Embedding is added and accuracy jumps to ~80%.

---

## Key API Reference

```python
# Tokenizer
Tokenizer(oov_token='<OOV>')       # create tokenizer with unknown-word token
tokenizer.fit_on_texts(docs)        # build vocabulary from corpus
tokenizer.word_index                # dict: word → index
tokenizer.word_counts               # dict: word → frequency
tokenizer.document_count            # total number of documents fitted
tokenizer.texts_to_sequences(docs)  # convert text → integer sequences

# Padding
pad_sequences(sequences, padding='post', maxlen=50)
# padding: 'post' (zeros at end) or 'pre' (zeros at start)
# maxlen: truncates longer / pads shorter sequences to this length

# Model
SimpleRNN(units, input_shape=(time_steps, features), return_sequences=False)
Dense(1, activation='sigmoid')      # binary classification output
model.compile(loss='binary_crossentropy', optimizer='adam', metrics=['accuracy'])
```

---

## What to Do Next

The fix for the ~50% accuracy: add an **Embedding layer** before the SimpleRNN.

```python
# Replace the raw integer input with:
model.add(Embedding(input_dim=vocab_size, output_dim=32, input_length=50))
model.add(SimpleRNN(32, return_sequences=False))
model.add(Dense(1, activation='sigmoid'))
```

This converts each integer into a dense 32-dimensional vector before the RNN processes it — accuracy rises to ~80%.  
See [[03 - Text Preprocessing for RNNs]] for the theory behind embeddings.
