# word2vec from scratch (NumPy)

Implementation of word2vec in pure NumPy (no PyTorch or TensorFlow). I was curious about the difference between Skip-gram and CBOW so I implemented both and compared them.

**References I used:**
- https://jaketae.github.io/study/word2vec/
- https://mccormickml.com/2016/04/19/word2vec-tutorial-the-skip-gram-model/
- https://github.com/formiel/word2vec
- https://medium.com/aimonks/from-words-to-vectors-building-a-skip-gram-model-from-scratch-077ed529dcd3
- Gemini was used to help format the README.md

---

## How to run

```bash
python -m venv venv
source venv/bin/activate
pip install numpy matplotlib datasets
python train.py
```

---

## Workflow

### 1. Data — `data.py`

Loads the [wikitext-2](https://huggingface.co/datasets/Salesforce/wikitext) dataset from HuggingFace, strips blank lines and section headers, then takes the first 10,000 tokens to keep training small.

Each token gets a unique integer id via a `word_to_id` / `id_to_word` mapping (~2600 unique words).

Then training data is generated for both models:

- **Skip-gram**: every (center word, context word) pair within a window of 2. One pair per context word.
- **CBOW**: for each token, collect all context words as the input and the center word as the target. One example per token.

```
skipgram pairs:  39,994
cbow examples:   10,000
```

Skip-gram produces ~4x more training examples because each center word generates multiple pairs (one per context word). CBOW bundles all context words into a single example.

---

### 2. Skip-gram with Negative Sampling — `skip_gram.py`

Given a center word, predict its context words. Uses negative sampling instead of full softmax. Binary cross-entropy over the real context word (label 1) and k sampled noise words (label 0).

Negatives are sampled from a unigram^(3/4) distribution. The center and real context word are excluded from the negative sample pool.

---

### 3. CBOW with Full Softmax — `cbow.py`

Given the context words, predict the center word. Averages the context embeddings, projects to vocab size, applies softmax, cross-entropy loss.

Gradient is split equally across all context word embeddings via the mean.

---

### 4. Training — `train.py`

Both models trained for 50 epochs, learning rate 0.05, embedding size 10.

```
skip-gram  — 125.5s
cbow       —  45.2s
```

Skip-gram is ~3x slower because it processes ~40k pairs vs ~10k examples for CBOW, and does the negative sampling overhead on each one. CBOW is faster but averaging the context loses some information.

---

## Results

![loss comparison](loss_comparison.png)

Both models reduce loss over 50 epochs. The y-axes are on different scales (binary cross-entropy vs full softmax cross-entropy) so the absolute values aren't directly comparable.

**Skip-gram** drops steeply in the first 5 epochs, then flattens out by epoch 50. Converges quickly and largely plateaus.

**CBOW** decreases more gradually, ending at epoch 50. The curve hasn't fully flattened, suggesting it would keep improving with more epochs.
