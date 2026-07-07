# Mini-GPT: Autoregressive Character-Level Transformer from Scratch

A deep, multi-layer generative Transformer model built entirely from scratch using **PyTorch**, trained on a curated corpus of Shakespearean sonnets and dramatic monologues. This project traces the engineering evolution from a simple statistical baseline to a fully realized self-attention architecture based on the seminal paper *"Attention Is All You Need"*.

---

## 🚀 Project Evolution & Milestones

Instead of jumping straight into a complex network, this repository documents three distinct evolutionary phases of building a language model:

### Phase 1: The Bigram Baseline (No Context Memory)
* **Architecture:** A direct character-to-character lookup table (`nn.Embedding`) mapping current tokens directly to next-token logits.
* **Mechanism:** Zero context tracking. Predictions are based *only* on the identity of the immediate last character.
* **Result:** Pronounceable syllable patterns, but mostly phonetic gibberish (`SrgN:B!f-eea...`).

### Phase 2: Single-Head Self-Attention
* **Architecture:** Implemented core Transformer mathematics by calculating relationships between tokens across a temporal sequence (`block_size = 64`).
* **Mechanism:** Modeled relationships utilizing **Queries ($Q$)**, **Keys ($K$)**, and **Values ($V$)**. Used a strict causal mask lower-triangular matrix (`tril`) to prevent tokens from cheating by looking into future states.
* **Result:** Manifestation of short-term memory, generating rudimentary, English-like words (`arin`, `and`, `heat`).

### Phase 3: Deep Multi-Head Transformer (Current State)
* **Architecture:** Scaled to 4 parallel attention heads across 4 stacked Transformer blocks, interconnected with **Residual Connections**, **Layer Normalization** (Pre-LN variant), and **Feed-Forward Networks**.
* **Result:** Structural understanding of Shakespearean prose, generating legitimate rhythmic structures, capitalization, and thematic text punctuation.

---

## 📈 Performance & Overfitting Analysis

During live optimization on a compact training corpus (~4KB dataset snippet), a stark machine learning paradigm emerged:

* **Initial Untrained Loss:** ~4.10 (matches expected mathematical entropy of a 50-character vocabulary size).
* **Final Training Optimization Loss:** `0.30`
* **Final Validation Convergence Loss:** `4.33`



### Engineering Takeaways:
The dramatic divergence between the training loss and validation loss is a textbook demonstration of **Overfitting**. Because the model's capacity (4 deep layers, 64 embedding dimensions) far outpaced the entropy of the small dataset, the network began brute-force memorizing specific text lines rather than discovering generic English grammar patterns. 

**Mitigation strategies implemented/planned:** Lowering model capacity, expanding the training file to a standard 1MB *Tiny Shakespeare* text corpus, and increasing the `dropout` rate to 0.2 to prevent co-adaptation of neurons.

---

## 🛠️ System Architecture