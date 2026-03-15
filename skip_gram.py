import numpy as np
from data import tokens, word_to_id


def init_network(vocab_size, n_embedding):
    # two embedding matrices - one for center words, one for context words
    return {
        "w_in":  np.random.randn(vocab_size, n_embedding),
        "w_out": np.random.randn(vocab_size, n_embedding),
    }


def sigmoid(x):
    return 1 / (1 + np.exp(-x))


# sample negative words based on word frequency raised to 3/4
# this is from the original word2vec paper - smooths out the distribution
# so very common words don't completely dominate the negative samples
def noise_distribution(tokens, word_to_id):
    counts = np.zeros(len(word_to_id))
    for token in tokens:
        counts[word_to_id[token]] += 1
    counts = counts ** 0.75
    return counts / counts.sum()


noise_dist = noise_distribution(tokens, word_to_id)

# print(f"most likely negative: {id_to_word[noise_dist.argmax()]}")

# forward pass
def forward(model, center_idx, context_idx, neg_indices):
    # look up embeddings directly by index (much faster than one-hot matmul)
    h     = model["w_in"][center_idx]
    v_pos = model["w_out"][context_idx]
    v_neg = model["w_out"][neg_indices]  # [k x D]

    pos_score  = sigmoid(v_pos @ h)      # want this close to 1
    neg_scores = sigmoid(v_neg @ h)      # want these close to 0

    # print(f"pos_score: {pos_score:.4f}, neg_scores mean: {neg_scores.mean():.4f}")

    return h, v_pos, v_neg, pos_score, neg_scores

# loss function (binary cross entropy)
def loss(pos_score, neg_scores):
    return -np.log(pos_score) - np.sum(np.log(1 - neg_scores))

# backward propogation
def backward(model, center_idx, context_idx, neg_indices, h, v_pos, v_neg, pos_score, neg_scores, alpha):
    # gradients derived from the binary cross entropy loss
    grad_h     = (pos_score - 1) * v_pos + neg_scores @ v_neg
    grad_v_pos = (pos_score - 1) * h
    grad_v_neg = np.outer(neg_scores, h)

    model["w_in"][center_idx]   -= alpha * grad_h
    model["w_out"][context_idx] -= alpha * grad_v_pos
    model["w_out"][neg_indices] -= alpha * grad_v_neg

# training step (for training loop)
def train_step(model, center_idx, context_idx, noise_dist, k, alpha):
    # exclude the center word and the real context word from being sampled as negatives
    # otherwise we'd give the model contradictory signals
    probs = noise_dist.copy()
    probs[[center_idx, context_idx]] = 0
    probs /= probs.sum()

    neg_indices = np.random.choice(len(probs), size=k, p=probs)
    h, v_pos, v_neg, pos_score, neg_scores = forward(model, center_idx, context_idx, neg_indices)
    l = loss(pos_score, neg_scores)
    backward(model, center_idx, context_idx, neg_indices, h, v_pos, v_neg, pos_score, neg_scores, alpha)
    return l
