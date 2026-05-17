# L03 — LSTM Practical: Next Word Predictor

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Prev**: [[L02 - LSTM The How — Architecture & Gates]]  
**Next**: [[L04 - GRU — Gated Recurrent Unit]]  
**Tags**: #LSTM #practical #text-generation #next-word-predictor #NLP

---

## What We're Building

A **Next Word Predictor** — give it some text, it predicts the most likely next word. Run it in a loop → text generator.

**Real-world examples**: SwiftKey keyboard (used LSTM as their first model), Gmail Smart Compose, IDE autocomplete.

**Key reframe**: Text generation = **supervised learning** problem.

---

## Strategy — ==Converting Text → Supervised Dataset==

**Raw text** (a document):
```
"Hi my name is Nitish"
"I live in Gurgaon"
```

**Create (input, output) pairs by sliding a window**:

```
Input              → Output
──────────────────────────────
"Hi"               → "my"
"Hi my"            → "name"
"Hi my name"       → "is"
"Hi my name is"    → "Nitish"
"I"                → "live"
"I live"           → "in"
"I live in"        → "Gurgaon"
```

**==Repeat for every sentence==** → large labeled dataset.

---

## Full Pipeline

```
Raw text document
     │
     ▼
1. Tokenize  →  build vocab, assign integer to each word
     │
     ▼
2. Create n-gram sequences  →  sliding window input-output pairs
     │
     ▼
3. Pad sequences  →  uniform length (pre-padding with zeros)
     │
     ▼
4. One-hot encode outputs  →  y becomes shape (samples, vocab_size)
     │
     ▼
5. Build LSTM model  →  Embedding → LSTM → Dense(softmax)
     │
     ▼
6. Train  →  categorical_crossentropy loss
     │
     ▼
7. Predict  →  tokenize input → pad → model.predict → argmax → word
```

---

## Step-by-Step Code

### Code 
![[L03b - Practical Stacked LSTM Next Word Predictor]]

### 1. Tokenize

```python
from tensorflow.keras.preprocessing.text import Tokenizer

tokenizer = Tokenizer()
tokenizer.fit_on_texts(corpus)      # corpus = list of sentences

total_words = len(tokenizer.word_index) + 1
# +1 because index 0 is reserved (padding token)
# Example: 282 unique words → total_words = 283
```

### 2. Create N-gram Sequences

```python
input_sequences = []

for line in corpus:
    token_list = tokenizer.texts_to_sequences([line])[0]
    # e.g. "Hi my name is" → [1, 2, 3, 4]

    for i in range(1, len(token_list)):
        n_gram = token_list[:i+1]
        input_sequences.append(n_gram)
        # Appends: [1,2], [1,2,3], [1,2,3,4] ...
```

### 3. Pad Sequences

```python
from tensorflow.keras.preprocessing.sequence import pad_sequences
import numpy as np

max_seq_len = max(len(s) for s in input_sequences)

padded = pad_sequences(input_sequences,
                       maxlen=max_seq_len,
                       padding='pre')  # zeros at the START
# Shape: (num_sequences, max_seq_len)
# Example: (863, 57)
```

> `padding='pre'` is used here (not 'post') so the actual words are right-aligned. The LSTM reads left to right, so leading zeros are seen first and the real content is at the end — this is standard for language modeling.

### 4. Split X and y + One-Hot Encode Output

```python
X = padded[:, :-1]     # all columns except last  → shape (863, 56)
y_raw = padded[:, -1]  # last column              → shape (863,)

# One-hot encode y
from tensorflow.keras.utils import to_categorical
y = to_categorical(y_raw, num_classes=total_words)
# Shape: (863, 283)
```

**Why `num_classes = total_words` not `total_words - 1`?**  
Tokenizer indices start at 1, but `to_categorical` starts at 0. Using `total_words` (e.g. 283) covers indices 0–282, so no word gets dropped.

---

## Model Architecture

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential([
    Embedding(total_words, 100, input_length=max_seq_len-1),
    # total_words=283, embed_dim=100, input_length=56
    # Output shape: (batch, 56, 100)

    LSTM(150),
    # 150 hidden units, return_sequences=False
    # Output shape: (batch, 150)

    Dense(total_words, activation='softmax')
    # One probability per word in vocab
    # Output shape: (batch, 283)
])

model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)
```

### Shape Flow

```
Input X:        (batch, 56)          — 56 padded integers
Embedding:      (batch, 56, 100)     — each int → 100-dim vector
LSTM:           (batch, 150)         — final hidden state h(T)
Dense+softmax:  (batch, 283)         — probability over 283 words
```

### Parameter Count

```
Embedding:  283 × 100           = 28,300
LSTM:       4 × (100×150 + 150×150 + 150)  = 4 × (15000+22500+150) = 151,200
Dense:      150 × 283 + 283     = 42,633
Total       ≈ 222,133
```

---

## Training

```python
model.fit(X, y, epochs=100)
# Training accuracy after 100 epochs: ~94%
# Note: small dataset → high train acc, poor val acc (overfitting expected)
```

---

## Prediction Pipeline

```python
import numpy as np

def predict_next_word(text, n_words=1):
    for _ in range(n_words):
        # Step 1: tokenize
        token_list = tokenizer.texts_to_sequences([text])[0]
        # Step 2: pad
        padded = pad_sequences([token_list], maxlen=max_seq_len-1, padding='pre')
        # Step 3: predict
        probs = model.predict(padded, verbose=0)
        # Step 4: get index of highest probability
        idx = np.argmax(probs)
        # Step 5: map index → word
        for word, index in tokenizer.word_index.items():
            if index == idx:
                text += " " + word
                break
    return text
```

**Examples**:
```
predict_next_word("mail", 5)
→ "mail once you make the payment"   ✅

predict_next_word("nlp and deep learning", 8)
→ "nlp and deep learning both are not a part of this program"   ✅

predict_next_word("total duration of the course", 2)
→ "total duration of the course seven months"   ✅
```

---

## Multi-Word Generation Loop

```python
text = "what is the fee"
for i in range(6):
    tokens = tokenizer.texts_to_sequences([text])[0]
    padded = pad_sequences([tokens], maxlen=max_seq_len-1, padding='pre')
    idx = np.argmax(model.predict(padded, verbose=0))
    for word, index in tokenizer.word_index.items():
        if index == idx:
            text += " " + word
            break
print(text)
# → "what is the fee of the course for data science"
```

---

## Why Overfitting Happens Here

- Dataset: ~283 unique words (3–4 pages of text) — very small
- Model: 222K parameters for such tiny data
- Result: model memorizes training sequences, doesn't generalize

---

## How to Improve

| Issue | Fix |
|-------|-----|
| Small dataset | Use Kaggle: jokes, quotes, screenplays |
| Overfitting | Add `Dropout` after LSTM |
| Limited LSTM capacity | Try `LSTM(256)` or stack two LSTM layers |
| Better representations | Pretrained embeddings (GloVe, Word2Vec) |
| Architecture | BiLSTM, Stacked LSTM — see [[L05 - Deep RNNs — Stacked RNNs]], [[L06 - Bidirectional RNN and BiLSTM]] |
| State of the art | GPT-style Transformers (future module) |

---

## Connection to Theory

| Concept | Where used in this notebook |
|---------|----------------------------|
| Tokenizer + integer encoding | Step 1 — texts_to_sequences |
| Padding | Step 3 — pre-padding |
| Embedding layer | First model layer |
| LSTM cell state + hidden state | Automatically managed inside `LSTM(150)` |
| Softmax output | Multi-class classification over vocab |
| Categorical cross-entropy | Loss for one-hot encoded outputs |
