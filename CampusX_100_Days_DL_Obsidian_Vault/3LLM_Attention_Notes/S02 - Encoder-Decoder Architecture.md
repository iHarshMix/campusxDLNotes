# S02 — Encoder-Decoder Architecture (Seq2Seq)

**Module**: [[S00 - Seq2Seq & Attention MOC]]  
**Prev**: [[S01 - History — LSTM to LLMs]]  
**Next**: [[S03 - Attention Mechanism]]  
**Tags**: #encoder-decoder #seq2seq #teacher-forcing #LSTM

---

## The Problem It Solves

RNN/LSTM handled variable-length **input**. But Seq2Seq tasks need variable-length **output** too — and input/output lengths don't have to match.

```
"Nice to meet you"  (4 words English)
→ "आपसे मिलकर अच्छा लगा"  (4 words Hindi — happens to match, but doesn't have to)

"Come in"  (2 words)
→ "अंदर आ जाओ"  (3 words)
```

---

## High-Level Architecture

![[02 encoder-decoder high level architecture.png]]
```
Input sentence
  word by word
      ↓
  [ENCODER LSTM]
      ↓
  Context Vector (h_T, c_T)
      ↓
  [DECODER LSTM]
      ↓
  Output word by word
  until <END> token
```

**Encoder**: Reads input one word at a time. Final hidden state `h(T)` + cell state `c(T)` = **Context Vector** — a compressed summary of the entire input.

**Decoder**: Separate LSTM. Initialized with encoder's `h(T)` and `c(T)`. ==Generates output one word at a time until it produces `<END>`==.

---

## What's Inside

### Encoder LSTM (unfolded)

![[02 Encoder LSTM.png]]

```
"Nice" → [LSTM] → h1, c1
"to"   → [LSTM] → h2, c2
"meet" → [LSTM] → h3, c3
"you"  → [LSTM] → h4, c4  ← Context Vector passed to decoder
```

Same LSTM cell reused at each step — weight sharing across time.

### Decoder LSTM (unfolded)

![[02 Decoder LSTM.png]]

```
<START> + (h4,c4 from encoder) → [LSTM] → Softmax → "आपसे"
"आपसे"  + updated states       → [LSTM] → Softmax → "मिलकर"
"मिलकर" + updated states       → [LSTM] → Softmax → "अच्छा"
"अच्छा" + updated states       → [LSTM] → Softmax → "लगा"
"लगा"   + updated states       → [LSTM] → Softmax → <END> → STOP
```

---


---
## Training with backPropagation

IMPORTANT: Always keep BOTH the encoder and decoder diagrams in front of you during training.
Training is a JOINT process — both are trained together.

### Step 1: DATASET

For machine translation, we use PARALLEL DATASETS: https://www.kaggle.com/datasets/preetviradiya/english-hindi-dataset/data
  - Column 1: Source language sentences (English)
  - Column 2: Target language sentences (already translated — Hindi)

Example mini-dataset (2 rows):
  English              Hindi
  "Think about it"  →  "सोच लो"
  "Come in"         →  "अंदर आ जाओ"

==This is supervised learning: we have inputs and correct outputs.==

### Step 2: Text Preprocessing

Neural networks need numbers, not words.

```
Step 1: Build vocabulary (all unique words across dataset)
Step 2: One-hot encode each word
        OR use Embedding layer (recommended — see Improvement 1)
Step 3: Add special tokens to ==target vocabulary==: in the Decoder Vocab
        <START> — tells decoder to begin generating
        <END>   — signals decoder to stop
```

**Example** (5-word English vocab):
```
"think" → [1,0,0,0,0]
"about" → [0,1,0,0,0]
"it"    → [0,0,1,0,0]
```


### Step 3: Training — Step by Step

**Loss function**: Categorical Cross-Entropy (multi-class classification at each time step) on Decoder LSTM cell 

$$L = -\sum_t \sum_k y_{true}^{(t,k)} \cdot \log(\hat{y}^{(t,k)})$$

### Teacher Forcing

> [!remember] **Teacher Forcing** — During training, always feed the **correct** previous word as input to the decoder, regardless of what the decoder actually predicted at that time step.

```
Without teacher forcing:
  Decoder predicts wrong word → feeds it back → compounds errors → very slow training

With teacher forcing:
  Always feed ground truth → stable, fast convergence
```

**Key difference: training vs inference**

| Phase | Decoder input at each step | Backprop? |
|-------|-----------------------------|-----------|
| Training | Correct word (teacher forcing) | ✅ Yes |
| Inference | Model's own prediction | ❌ No |

### Full Training Loop

```
For each training example:
  1. Forward pass through encoder → get context vector
  2. Forward pass through decoder (with teacher forcing)
     → at each step: LSTM output → Softmax → probability over vocab
  3. Compute categorical cross-entropy loss at each decoder step → sum
  4. Backpropagate through decoder AND encoder jointly
  5. Update all weights (optimizer: Adam / SGD) using learning rate
  6. Repeate the step 1 with new training example.
```

---

## Inference (Prediction)

![[02 prediction in encoder and decoder.png]]

```
1. Encode input sentence → context vector
2. Feed <START> + context vector to decoder
3. Take argmax of Softmax output → first predicted word
4. Feed predicted word back as next input (no teacher forcing)
5. Repeat until <END> is predicted
```

---

## Three Improvements (from original paper)

### Improvement 1 — Embeddings Instead of One-Hot

![[02 Improvement 1 using Embedding layer on both side.png]]

**Problem**: Vocab of 100K words → 100K-dim sparse vector. Massive, no semantic meaning.

**Fix**: Embedding layer — converts each word to a dense, low-dimensional vector.

```
One-hot: vocab_size dimensions (e.g., 100,000) — sparse
Embedding: embed_dim dimensions (e.g., 300) — dense, learned

"king"  → [0.21, -0.45, 0.87, ...]  (300 numbers)
"queen" → [0.19, -0.41, 0.85, ...]  (==similar! captures semantic relationship==)
```

Apply embedding to ==**both**== encoder input and decoder input.  
#Note -Train embeddings alongside the model (domain-specific) or use pretrained GloVe/Word2Vec.

---

### Improvement 2 — Deep (Stacked) LSTMs

**Problem**: A single LSTM compressing a long sentence loses detail.

**Fix**: Stack multiple LSTM layers vertically — more capacity, hierarchical representation.

```
Input → [LSTM Layer 1] → [LSTM Layer 2] → [LSTM Layer 3] → Context Vector
```

![[02 Improvement 2.png|608]]

3 Benefits:
- **More capacity**: more numbers to encode the sentence summary
- **Hierarchical features**: Layer 1 → words, Layer 2 → phrases, Layer 3 → overall meaning
- **Original paper used 4-layer deep LSTM** — proved better than single-layer

> See [[L05 - Deep RNNs — Stacked RNNs]] for the stacking mechanics.

---

### Improvement 3 — Reversing the Input Sequence

**Trick**: Feed input tokens in **reverse order** to the encoder. ==Target sequence stays unchanged==.

```
Normal:   "think" → "about" → "it"   (encoder order)
Reversed: "it"    → "about" → "think" (encoder order)

Target:   "सोच" → "लो" (unchanged)
```
![[Pasted image 20260515190227.png|565]]

**Why it helps**: In many language pairs, the first input words align closely with the first output words. Reversing the input brings "think" closer (in time) to the decoder start → shorter gradient path → better gradient flow for the aligned pairs.
![[02 Improvement 3 close - far.png]]
**Trade-off**: Last input words(which are being put in first timestep bcoz of reversing input in encoder) now get farther from the output → mixed benefit. ==Works best when initial words carry the most context (e.g., English).==

---

## Original Paper Details

**Paper**: *"Sequence to Sequence Learning with Neural Networks"* — Ilya Sutskever, Oriol Vinyals, Quoc V. Le (Google, 2014)

| Property       | Value                        |
| -------------- | ---------------------------- |
| Task           | English → French translation |
| Dataset        | 12M sentence pairs           |
| Vocabulary     | 160K English / 80K French    |
| OOV handling   | `<UNK>` token                |
| Embedding size | 1000-dim                     |
| LSTM depth     | 4 layers                     |
| LSTM units     | 1000 per layer               |
| Input reversal | ✅ Yes                        |
| BLEU score     | 34.8 (beat SOTA at the time) |
#note_BLEU-  translation task efficiency check metrics is BLEU score.'
 
---

## ==Architecture Limitation==

Even with all three improvements, the **single context vector** remains the bottleneck:
- For sentences > ~30 words, BLEU scores degrade
- The encoder cannot compress everything into one fixed-length vector without loss
- This is exactly what [[S03 - Attention Mechanism]] fixes
