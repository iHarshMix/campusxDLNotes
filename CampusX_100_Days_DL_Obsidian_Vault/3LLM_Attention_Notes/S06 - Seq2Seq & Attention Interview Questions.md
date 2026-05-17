# S06 — Seq2Seq & Attention: Interview Questions

**Module**: [[S00 - Seq2Seq & Attention MOC]]  
**Tags**: #interview #revision #seq2seq #attention #LLM

---

## Encoder-Decoder

**Q1. What problem does the Encoder-Decoder architecture solve?**  
Standard RNN/LSTM handles variable-length *input* but produces a fixed-length output. Seq2Seq tasks like translation require both variable-length input AND variable-length output of different lengths. Encoder-Decoder solves this by having the encoder compress the input into a context vector, and the decoder generate output of any length until it produces `<END>`.

---

**Q2. What is the context vector in an Encoder-Decoder? What are its limitations?**  
The context vector is the final hidden state `(h_T, c_T)` of the encoder LSTM — a compressed numerical representation of the entire input sentence. Limitation: it is a **fixed-length** vector regardless of input length. For sentences longer than ~30 words, the encoder cannot fit all information into this single vector — early words get diluted (recency bias), causing translation quality to drop.

---

**Q3. What is Teacher Forcing? Why is it used during training but not inference?**  
Teacher Forcing means feeding the **correct** previous word as input to the decoder at each step, rather than feeding back the decoder's own prediction. It prevents error compounding — if the decoder predicts a wrong word and feeds it back, subsequent predictions are built on wrong context, making training very slow and unstable. During inference, no ground truth is available, so the decoder must use its own predictions.

---

**Q4. Why are `<START>` and `<END>` tokens needed?**  
`<START>` is the first input to the decoder — it signals "begin generating." `<END>` is what the decoder outputs when the translation is complete — without it, the decoder wouldn't know when to stop. Both must be part of the target vocabulary.

---

**Q5. What are the three improvements made in the original Seq2Seq paper?**  
1. **Embeddings**: Replace one-hot vectors (sparse, no semantics) with dense, trainable embedding vectors — more compact and captures word similarity.  
2. **Deep LSTM**: Stack multiple LSTM layers (original paper used 4) for hierarchical representation and more capacity.  
3. **Input reversal**: Feed input tokens in reverse order. Brings the first input words (which tend to align with first output words) closer to the decoder start → shorter gradient path → better training for aligned pairs.

---

## Attention Mechanism

**Q6. What is the Attention Mechanism and why was it needed?**  
Attention solves the single context vector bottleneck. Instead of one fixed vector, the encoder retains ALL hidden states `{h1, h2, ..., hT}`. At each decoder step i, a dynamic context vector `c(i)` is computed as a weighted sum of all encoder states: `c(i) = Σ α(i,j)·h(j)`. The weights α tell the decoder which encoder states to focus on — allowing it to attend to any part of the input at any step.

---

**Q7. What does the attention weight α(i,j) represent?**  
`α(i,j)` is the alignment score — how much encoder hidden state `h(j)` (representing input word j) should contribute when the decoder is generating output word i. High α means the decoder is "attending to" input word j at that moment. The α values for a fixed i sum to 1 (softmax normalization), acting like probabilities.

---

**Q8. What is the alignment model? How is it trained?**  
The alignment model is a small feedforward neural network that computes the raw alignment score `e(i,j)` from the encoder hidden state `h(j)` and the previous decoder state `s(i-1)`. It has its own weight matrices (W and V in Bahdanau). It trains **automatically via backpropagation** alongside the encoder and decoder — no separate training step is needed. Gradients flow through the entire architecture jointly.

---

**Q9. How many total attention weights are computed for a sentence of N input words and M output words?**  
N × M attention weights. For each of the M decoder steps, you compute one α value for each of the N encoder hidden states.

---

**Q10. What empirical evidence shows that Attention works?**  
The BLEU score (translation quality metric) plotted against sentence length shows that standard Encoder-Decoder quality collapses beyond ~30 words, while the Attention-based model maintains stable BLEU scores even for long sentences (40+ words). Additionally, the α weight heatmap can be visualized — it shows that the model learned correct word-level alignments (e.g., "European" → "européenne") confirming the mechanism is working as designed.

---

## Bahdanau vs Luong

**Q11. What is the fundamental difference between Bahdanau and Luong Attention?**  
Two differences: (1) The alignment score computation — Bahdanau uses a small ANN (`V·tanh(W·[s(i-1);h(j)]+b)`), while Luong uses a simple dot product (`s(i)·h(j)`). (2) Which decoder state is used — Bahdanau uses the **previous** state `s(i-1)`; Luong uses the **current** state `s(i)`, computed first by running the LSTM, then using it for attention.

---

**Q12. Why does Luong use the current decoder state s(i) instead of the previous s(i-1)?**  
Using the current state gives more up-to-date information about what has been translated so far — the LSTM has already processed the current input token. This makes attention scores more accurate and contextually relevant, which empirically leads to better translation results.

---

**Q13. How does c(i) integrate into the decoder in Bahdanau vs Luong?**  
Bahdanau: `c(i)` is fed as a **third input to the decoder LSTM** along with `s(i-1)` and `y(i-1)`.  
Luong: The decoder LSTM runs first without `c(i)`. Afterward, `c(i)` is **concatenated** with the LSTM output `s(i)` → passed through a feedforward layer → Softmax → output word.

---

**Q14. Why does the dot product work as a similarity score?**  
Dot product measures the alignment of two vectors. If `s(i)` and `h(j)` point in similar directions (high cosine similarity), their dot product is high — indicating the encoder state is relevant for the current decoder step. It's a natural, parameter-free measure of compatibility, making it computationally efficient.

---

## Transfer Learning & LLMs

**Q15. Why is Language Modeling the ideal pre-training task for NLP?**  
Two reasons: (1) It forces the model to learn grammar, semantics, and common sense just to predict the next word — this knowledge transfers to virtually any NLP task. (2) It is unsupervised — the "label" is the next word in the existing text, so all internet text becomes training data without any manual labeling.

---

**Q16. What is RLHF and why was it important for ChatGPT?**  
Reinforcement Learning from Human Feedback. ChatGPT generates multiple responses to a prompt, human reviewers rank them by quality, and the model is trained to prefer highly-ranked responses. This teaches the model what humans actually want from a conversational AI — naturalness, helpfulness, safety — which cannot easily be captured by pure language modeling loss.

---

**Q17. What is the connection between Luong Attention and Transformer Self-Attention?**  
Transformer Self-Attention is a generalization of Luong's dot-product attention. The dot product `s(i)·h(j)` becomes `Q·Kᵀ/√d` where Q (Query) corresponds to the decoder state, K (Key) corresponds to encoder hidden states, and V (Value) is what's aggregated. The `√d` scaling factor was added to prevent dot products from growing too large in high dimensions. In Self-Attention, every token attends to every other token in the same sequence — removing the encoder/decoder separation entirely.

---

## Quick-Fire

| Question | Answer |
|----------|--------|
| What token starts decoder generation? | `<START>` |
| What stops decoder generation? | `<END>` token predicted |
| Loss function for Seq2Seq? | Categorical Cross-Entropy per time step |
| Training input to decoder? | Correct previous word (teacher forcing) |
| Inference input to decoder? | Model's own previous prediction |
| Bahdanau = ? attention | Additive |
| Luong = ? attention | Multiplicative / Dot-product |
| Total α values for N inputs, M outputs? | N × M |
| What do α values sum to (for fixed i)? | 1 (softmax over j) |
| Deep LSTM layers in original paper? | 4 layers |
| Embedding size in original paper? | 1000-dim |
| BLEU score of original Seq2Seq paper? | 34.8 (beat SOTA) |
| GPT architecture type | Decoder-only Transformer |
| BERT architecture type | Encoder-only Transformer |
| What does RLHF stand for? | Reinforcement Learning from Human Feedback |
