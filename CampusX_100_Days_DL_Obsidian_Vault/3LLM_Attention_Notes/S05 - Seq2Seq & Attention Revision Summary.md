# S05 — Seq2Seq & Attention: Revision Summary

**Module**: [[S00 - Seq2Seq & Attention MOC]]  
**Tags**: #revision #summary #seq2seq #attention

---

## 1. The 5-Stage History

```
2014  Encoder-Decoder   LSTM Encoder → Context Vector → LSTM Decoder
                        ❌ Single vector fails for >30 word sentences

2015  Attention          Keep ALL encoder states; dynamic c(i) = Σ α·h
                        ❌ O(N×M) complexity; LSTM still sequential

2017  Transformers       Remove LSTM; Self-Attention; parallel processing
                        → Massive speed + performance gains

2018  Transfer Learning  Pre-train on Language Modeling (unsupervised)
                         Fine-tune on small task-specific data
                        → ULMFiT → BERT (encoder) + GPT (decoder)

2018+ LLMs → ChatGPT    GPT-3 + RLHF + Safety + Context + Dialogue training
```

---

## 2. Encoder-Decoder — Key Points

```
Encoder: LSTM reads input word by word → final (h_T, c_T) = Context Vector
Decoder: Separate LSTM, initialized from encoder's (h_T, c_T)
         generates output until <END> token

Training:  Teacher Forcing — always feed correct word as next decoder input
Inference: No teacher forcing — feed model's own prediction back

Loss: Categorical Cross-Entropy at each decoder time step → summed
```

**3 Improvements from original paper**:
1. Embedding layer (not one-hot) — dense, semantic, trainable
2. Deep LSTM (4 layers in paper) — hierarchical representation
3. Reverse input sequence — shorter gradient path for aligned word pairs

---

## 3. Attention — Key Points

**Problem solved**: Static context vector → decoder can focus on relevant input at each step.

**Core equation**:
```
c(i) = Σⱼ α(i,j)·h(j)          ← dynamic context vector

α(i,j) = softmax( e(i,j) )      ← attention weights (sum to 1)

e(i,j) = f( h(j), s(i-1) )      ← alignment score
```

**Decoder input changes**:
```
Standard:  { s(i-1), y(i-1) }
Attention: { s(i-1), y(i-1), c(i) }   ← third input added
```

**Total α values** = input_length × output_length

**Alignment model**: Small ANN trained jointly via backpropagation.

**Empirical result**: BLEU score stays stable for long sentences (>40 words). Standard Encoder-Decoder collapses.

---

## 4. Bahdanau vs Luong — Quick Reference

| | Bahdanau | Luong |
|-|----------|-------|
| Scoring | `V·tanh(W·[s(i-1);h(j)]+b)` — ANN | `s(i)·h(j)` — dot product |
| Decoder state | Previous `s(i-1)` | Current `s(i)` |
| Context usage | Input to LSTM | Concatenated with LSTM output |
| Params | More (W, V learned) | Fewer (no extra params) |
| Speed | Slower | Faster |
| Performance | Good | Better empirically |

---

## 5. Transfer Learning in NLP

```
Pre-training task: Language Modeling (predict next word)
Why LM?
  ✓ Unsupervised — no labeled data needed (all internet text usable)
  ✓ Forces learning of grammar, semantics, common sense
  ✓ Transfers to any NLP downstream task

Fine-tuning:
  Replace last layers → train on small labeled dataset
  100 labeled rows + fine-tuned model > 10,000 rows from scratch
```

---

## 6. ChatGPT Construction

```
GPT-3 (base LLM)
  + RLHF (human feedback ranking)         ← most important
  + Safety/ethical guidelines
  + Contextual memory across turns
  + Dialogue-specific fine-tuning
  + Continuous feedback loop (thumbs up/down)
= ChatGPT
```

---

## 7. Transformer Connection

```
Luong dot-product attention:  e(i,j) = s(i) · h(j)
                                        ↓
Self-Attention (Transformers): e = Q · Kᵀ / √d
                               output = softmax(QKᵀ/√d) · V

Bahdanau alignment ANN → replaced by learned linear projections (Q, K, V matrices)
```

---

## 8. Decision Guide

| Scenario | Use |
|----------|-----|
| Short sentences, simple translation | Basic Encoder-Decoder |
| Long sentences, translation quality matters | Encoder-Decoder + Attention |
| Need parallelism, large scale | Transformers |
| Limited labeled data | Transfer Learning (fine-tune BERT/GPT) |
| Conversational AI | GPT-style model + RLHF |
| Real-time streaming | Unidirectional (no BiRNN, no full-sequence attention) |
