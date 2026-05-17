# 03 — Text Preprocessing for RNNs

**Module**: [[00 - RNN Module MOC]]  
**Tags**: #NLP #preprocessing #embedding #tokenization  
**Prev**: [[02 - RNN Architecture and Forward Propagation]]  
**Next**: [[04 - Types of RNN Architectures]]

---

## The Core Problem

RNNs cannot read raw text. Text must be converted into **numbers/vectors** before feeding into the network.

Two main approaches:
1. **Integer Encoding + Padding** (simpler, sparse)
2. **Embedding Layer** (dense, semantic — preferred)

---

## Approach 1 — Integer Encoding + Padding

### Step-by-step

```
Step 1: Build vocabulary
  → Collect all unique words across the entire dataset
  → Assign an integer index to each word

Step 2: Tokenize
  → Replace each word with its integer index

Step 3: Pad sequences
  → All reviews must be the same length
  → Shorter ones get zeros appended (pre or post)
```

### Keras Code

```python
from tensorflow.keras.preprocessing.text import Tokenizer
from tensorflow.keras.preprocessing.sequence import pad_sequences

# Step 1: Build vocab
tokenizer = Tokenizer(oov_token="<OOV>")   # OOV = out-of-vocabulary token
tokenizer.fit_on_texts(documents)

# Step 2: Convert text → integer sequences
sequences = tokenizer.texts_to_sequences(documents)

# Step 3: Pad
padded = pad_sequences(sequences, padding='post')  # or 'pre'
```

**`oov_token`**: Any word not seen during training is replaced with this token instead of crashing.

### Example

```
Vocabulary: {hi:1, there:2, how:3, are:4, you:5}

"hi there"   → [1, 2]    → padded: [1, 2, 0]
"how are you" → [3, 4, 5] → padded: [3, 4, 5]
```

### Limitation — Sparse Representation

If vocabulary = 10,000 words and max sentence = 100 words:  
Input size = 100 × 10,000 = **1,000,000** — huge and mostly zeros.
### Practical of limitation
- ![[03b - Practical Integer Encoding + SimpleRNN]]








### ---


## Approach 2 — Embedding Layer (Recommended)
#embedding 

### What is an Embedding?

***campusx** def- In Natural language Processing, word embedding is a term used for the representation of words for text analysis, typically in the form of  a real-valued vector that encodes the meaning of the word such that the words that are closer in the vector space are expected to be similar in meaning.*

An embedding maps each word to a **dense, low-dimensional vector** of real numbers.

| Property       | Integer Encoding      | Embedding                                   |
| -------------- | --------------------- | ------------------------------------------- |
| Representation | Sparse (mostly zeros) | Dense (all values meaningful)               |
| Dimensions     | vocab_size            | embedding_dim (e.g., 32, 128)               |
| Semantic info  | None                  | Similar words → similar vectors             |
| Learnable      | No                    | Yes (trained with the model) #imp_embedding |
| Used in        |                       | in nlp- Word2Vec, Glove                     |

### How Keras Embedding Layer Works

```python
Embedding(input_dim, output_dim, input_length)
```

| Param | Meaning |
|-------|---------|
| `input_dim` | Vocabulary size |
| `output_dim` | Dimension of dense vector per word |
| `input_length` | Length of input sequences (after padding) |

Internally it stores a **weight matrix** of shape `(vocab_size, embedding_dim)`:
- Row i = the dense vector for word i
- These weights are **learned during training**

**Example**:
- vocab = 17 words, output_dim = 2
- Weight matrix: `17 × 2 = 34 parameters`
- A 5-word sentence → output shape: `(5, 2)`

### Full Architecture with Embedding

```python
from tensorflow.keras.layers import Embedding, SimpleRNN, Dense

model = Sequential([
    Embedding(input_dim=10000, output_dim=32, input_length=50),
    SimpleRNN(32, return_sequences=False),
    Dense(1, activation='sigmoid')
])
```

**Parameter count example** (vocab=10000, embed_dim=2, rnn=32):
```
Embedding:  10,000 × 2  = 20,000
SimpleRNN:  (2+32)×32+32 = 1,120
Dense:      32+1         =    33
Total       =            21,153
```

### Practical of Approach 2
![[03c - Practical Embedding + SimpleRNN]]

---


### ---
## IMDB Dataset — Quick Reference

```python
from tensorflow.keras.datasets import imdb
from tensorflow.keras.preprocessing.sequence import pad_sequences

(X_train, y_train), (X_test, y_test) = imdb.load_data(num_words=10000)
X_train = pad_sequences(X_train, maxlen=50)  # trim/pad to 50 words
```

- 25,000 train reviews, 25,000 test reviews
- Already integer-encoded
- y = 1 (positive), y = 0 (negative)

---

## Pretrained vs. Trained Embeddings

| | Pretrained (Word2Vec, GloVe) | Trained with model |
|-|------------------------------|-------------------|
| Data needed | General corpus (Wikipedia, etc.) | Your own dataset |
| Benefit | Rich general knowledge | Task-specific meaning |
| When to use | Small dataset | Large dataset |

> **Added Context**: GloVe and Word2Vec embeddings are pretrained on billions of tokens. You can load them into the Keras Embedding layer using `weights=[embedding_matrix]` and set `trainable=False` to freeze them, or `trainable=True` to fine-tune.

---

## Summary

```
Raw text
  │
  ▼
Tokenizer → integer sequences
  │
  ▼
pad_sequences → uniform length
  │
  ▼
Option A: feed integers directly → SimpleRNN (sparse, less accurate)
Option B: Embedding layer → dense vectors → SimpleRNN (recommended)
```
