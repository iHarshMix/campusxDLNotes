# L03b — Practical: Stacked LSTM Next Word Predictor (Code Notebook)

**Module**: [[L00 - LSTM-GRU Module MOC]]  
**Theory**: [[L03 - LSTM Practical — Next Word Predictor]]  
**Notebook**: `03b_code.ipynb`  
**Tags**: #LSTM #practical #stacked-LSTM #next-word-predictor #return-sequences #bug

---

## Connection to Theory

| Theory (L03) | This Notebook |
|--------------|---------------|
| n-gram sliding window strategy | ✅ Implemented sentence by sentence |
| `padding='pre'` for language modeling | ✅ Zeros prepended, not appended |
| `num_classes = total_words` gotcha | ✅ `to_categorical(y, num_classes=283)` |
| Stacked LSTM needs `return_sequences=True` | ✅ **Bug demonstrated live — error shown** |
| Text generation loop | ✅ Word-by-word prediction with `time.sleep` |

> **Key difference from theory note**: This notebook uses a real **CampusX FAQ** document as the corpus — not a toy example — and uses **Stacked LSTM** (two layers), not a single LSTM.

---

## Dataset — CampusX DSMP FAQ

```python
faqs = """About the Program
What is the course fee for Data Science Mentorship Program (DSMP 2023)
The course follows a monthly subscription model where you have to make 
monthly payments of Rs 799/month.
...
"""
```

Real FAQ text covering: course fee, syllabus, schedule, payments, refund policy, certificates, placement assistance.

---

## Step 1 — Tokenize

> [!remember] `fit_on_texts` always expects a **list of documents**.
> - Here `faqs` is a single string → wrap it in `[faqs]` to make it a list of one document.
> - In [[03b - Practical Integer Encoding + SimpleRNN]], `docs` was already a list of sentences → passed directly as `fit_on_texts(docs)`.
> - If you pass the raw string without `[ ]`, the tokenizer treats each **character** as a separate document — vocabulary becomes single letters, not words.

```python
from keras.preprocessing.text import Tokenizer

tokenizer = Tokenizer()          # No oov_token — unknown words silently dropped
tokenizer.fit_on_texts([faqs])   # Fit on entire document as one string

len(tokenizer.word_index)        # → 282 unique words 
```

> `total_words = 282 + 1 = 283` — the `+1` ==reserves index 0 for padding.==

**Most frequent words** (get lowest indices):

```python
tokenizer.word_index      # returns dictionary 
```
```
{'the':1, 'you':2, 'i':3, 'to':4, 'a':5, 'of':6, 'is':7, 'have':8,
'will':9, 'can':10, 'what':11, 'course':12, 'program':13 ...
'stratagies': 282}
```

---

## Step 2 — Create N-gram Sequences

```python
input_sequences = []

for sentence in faqs.split('\n'):                          # line by line
    tokenized_sentence = tokenizer.texts_to_sequences([sentence])[0]

    for i in range(1, len(tokenized_sentence)):
        input_sequences.append(tokenized_sentence[:i+1])  # growing window
```

``` python
input_sequences
```
```
[[93, 1],
[93, 1, 13],
[11, 7],
[11, 7, 1],
[11, 7, 1, 12],
[11, 7, 1, 12, 42],
[11, 7, 1, 12, 42, 15],
[11, 7, 1, 12, 42, 15, 43],
[11, 7, 1, 12, 42, 15, 43, 53],
[11, 7, 1, 12, 42, 15, 43, 53, 68],
[11, 7, 1, 12, 42, 15, 43, 53, 68, 13],
[11, 7, 1, 12, 42, 15, 43, 53, 68, 13, 147],
...
]]
```

> [!remember] **Why `[sentence]` and `[0]`?**
>
> `texts_to_sequences` always expects a **list of documents** and always returns a **list of lists** — one inner list per document.
>
> ```python
> tokenizer.texts_to_sequences(["what is the fee"])
> # → [[11, 7, 1, 42]]      ← outer list = batch, inner list = tokens
>
> tokenizer.texts_to_sequences(["what is the fee", "how to pay"])
> # → [[11, 7, 1, 42], [111, 4, 24]]   ← two inner lists
> ```
>
> Here `sentence` is a plain string, so:
> - **`[sentence]`** wraps it into a list of one document — required by the API.
> - **`[0]`** unwraps the result — extracts the first (and only) inner list, giving you a flat list of integers instead of a list-of-list.
>
> Without `[0]`:
> ```python
> tokenizer.texts_to_sequences(["what is the fee"])
> # → [[11, 7, 1, 42]]   ← still nested, can't iterate tokens directly
> ```
> With `[0]`:
> ```python
> tokenizer.texts_to_sequences(["what is the fee"])[0]
> # → [11, 7, 1, 42]     ← flat list, ready to slice into n-grams
> ```

**Example** — sentence: `"what is the total duration"`
```
tokens:  [11, 7, 1, 71, 72]

n-grams created:
  [11, 7]
  [11, 7, 1]
  [11, 7, 1, 71]
  [11, 7, 1, 71, 72]
```

Every n-gram = one training sample. The last token is the **label (y)**, everything before is **input (X)**.

Total sequences created: **863**

---

## Step 3 — Pad Sequences

```python
max_len = max([len(x) for x in input_sequences])   # → 57
# (longest sentence in the FAQ has 57 tokens)

from tensorflow.keras.preprocessing.sequence import pad_sequences

padded_input_sequences = pad_sequences(
    input_sequences,
    maxlen=max_len,
    padding='pre'     # zeros at the START
)
```

**Result shape**: `(863, 57)`

```
Example (padded to length 57):
array([[  0,   0,   0, ...,   0,  93,   1]   → "about the"   (55 zeros + 2 tokens)
[  0,   0,   0, ...,  93,   1,  13]   → "about the program"
...,
[  0,   0,   0, ...,  280,   281,  282]], dtype= int32)
```

> **Why `padding='pre'`?** The actual words are right-aligned. The LSTM reads left to right, so it sees leading zeros first (ignored) and the real tokens arrive at the end — ==this is standard for language models.== #note_LLMs

---

## Step 4 — Split X and y

```python
X = padded_input_sequences[:, :-1]   # all columns except last → shape (863, 56)
y = padded_input_sequences[:, -1]    # last column only        → shape (863,)
```

```
X.shape → (863, 56)   ← input: 56 tokens (padded sequence without last word)
y.shape → (863,)      ← label: 1 integer (the next word index)
```

---

## Step 5 — One-Hot Encode y

```python
from tensorflow.keras.utils import to_categorical

y = to_categorical(y, num_classes=283)
# Shape: (863, 283)
```

**Why `num_classes=283`?**  
`word_index` has indices 1–282. `to_categorical` creates columns 0–282 (283 total). ***Otherwise Using 0-282 would drop column 282***, causing a mismatch. The `+1` ensures all word indices fit.

> [!remember] **Why one-hot encode y? — It's the loss function that decides this.**
>
> | Loss function | y format required | y shape |
> |---------------|-------------------|---------|
> | `categorical_crossentropy` | One-hot encoded | `(863, 283)` |
> | `sparse_categorical_crossentropy` | Raw integers | `(863,)` |
>
> We used `categorical_crossentropy` → y **must** be one-hot → `to_categorical()` required.
>
> If we switched to `sparse_categorical_crossentropy`, we skip `to_categorical()` entirely and pass `y` as raw integers directly:
> ```python
> # No to_categorical needed
> y = padded_input_sequences[:, -1]   # shape (863,) — just integers
>
> model.compile(
>     loss='sparse_categorical_crossentropy',   # handles integers natively
>     optimizer='adam',
>     metrics=['accuracy']
> )
> ```
>
> Both produce **identical results** — it's purely a formatting choice. `sparse_categorical_crossentropy` is more memory efficient (no need to expand y into a huge matrix of mostly zeros).  
`word_index` has indices 1–282. `to_categorical` creates columns 0–282 (283 total). Using 282 would drop column 282, causing a mismatch. The `+1` ensures all word indices fit. #note_cce_scce


---

## Step 6 — Build the Model (Stacked LSTM)

```python
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import Embedding, LSTM, Dense

model = Sequential()
model.add(Embedding(283, 100, input_length=56))   # vocab=283, embed_dim=100
model.add(LSTM(150))                 # ← bydefault return_sequences=False

model.add(Dense(283, activation='softmax'))
```

### Shape Flow (intended)

```
Input X:            (batch, 56)          — 56 padded integers
Embedding:          (batch, 56, 100)     — each int → 100-dim vector

LSTM 1:             (batch, 150)         — final hidden state
Dense + softmax:    (batch, 283)         — prob over all 283 words
```

### 2 Layer LSTM Model (Stacked LSTM)
![[L03bStep 6 — Build the Model (Stacked LSTM)]]

---

## ---

## Step 7 — Train

```python
model.compile(
    loss='categorical_crossentropy',
    optimizer='adam',
    metrics=['accuracy']
)

model.fit(X, y, epochs=100)
# Training accuracy after 100 epochs: ~94%
```

---

## Step 8 — Text Generation

```python
import numpy as np, time

text = "what is the fee"

for i in range(10):
    token_text = tokenizer.texts_to_sequences([text])[0]
    padded_token_text = pad_sequences([token_text], maxlen=56, padding='pre')
    pos = np.argmax(model.predict(padded_token_text))

    for word, index in tokenizer.word_index.items():
        if index == pos:
            text = text + " " + word
            print(text)
            time.sleep(2)   # visual effect — prints one word at a time
```

**Output (word by word):**
```
what is the fee of
what is the fee of the
what is the fee of the course
what is the fee of the course fee
what is the fee of the course fee for
what is the fee of the course fee for data
what is the fee of the course fee for data science
what is the fee of the course fee for data science mentorship
what is the fee of the course fee for data science mentorship program
what is the fee of the course fee for data science mentorship program dsmp
```

Model correctly continues the FAQ context. It repeats "fee" once (overfitting artifact — small dataset), but the domain knowledge is clearly captured.

---

## Numbers Summary

| Property | Value |
|----------|-------|
| Corpus | CampusX DSMP FAQ (~3-4 pages) |
| Unique words (vocab) | 282 |
| `total_words` | 283 |
| Total n-gram sequences | 863 |
| Max sequence length | 57 |
| X shape | (863, 56) |
| y shape after one-hot | (863, 283) |
| Embedding dim | 100 |
| LSTM units (each layer) | 150 |
| Padding direction | `pre` (zeros at start) |
| Epochs | 100 |

---

## Parameter Count (corrected model)

```
Embedding:    283 × 100            = 28,300
LSTM 1:   4 × (100×150 + 150×150 + 150)        <- with 2 Layer Stacked LSTM 
          4 × (15000 + 22500 + 150) = 151,200
LSTM 2:   4 × (150×150 + 150×150 + 150)      
          4 × (22500 + 22500 + 150) = 181,200
Dense:        150 × 283 + 283      = 42,633
─────────────────────────────────────────────
Total                              ≈ 403,333
```

---

## Common Mistakes in This Notebook

| Mistake | Effect | Fix |
|---------|--------|-----|
| `return_sequences=True` missing on LSTM 1 | `ValueError: expected ndim=3` | Add `return_sequences=True` to all but last LSTM |
| `num_classes=282` instead of 283 | Shape mismatch at Dense | Always use `len(word_index) + 1` |
| `padding='post'` for language model | Model sees real tokens first, zeros at end — confuses generation loop | Use `padding='pre'` |
| Fitting tokenizer on `[faqs]` vs `faqs` | One wraps in list (correct for multi-doc), one treats string as char sequence | Use `[faqs]` for document-level tokenization |
