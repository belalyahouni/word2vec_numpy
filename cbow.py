import numpy as np


def init_network(vocab_size, n_embedding):
    return {
        "w_in":  np.random.randn(vocab_size, n_embedding),  # context word embeddings
        "w_out": np.random.randn(n_embedding, vocab_size),  # output weights
    }

# softmax
def softmax(x):
    x = x - x.max()  # subtract max to avoid overflow
    exp = np.exp(x)
    return exp / exp.sum()

# forward pass
def forward(model, context_indices):
    h = model["w_in"][context_indices].mean(axis=0)  # average context embeddings
    z = softmax(h @ model["w_out"])                  # probability over vocab
    return h, z

# loss function (cross entropy)
def loss(z, center_idx):
    return -np.log(z[center_idx])

# back propogation
def backward(model, h, z, context_indices, center_idx, alpha):
    dz = z.copy()
    dz[center_idx] -= 1  # gradient of cross-entropy + softmax combined

    dw_out = np.outer(h, dz)
    dh     = model["w_out"] @ dz

    # gradient gets split equally across all context words (because of the mean)
    dw_in = dh / len(context_indices)

    model["w_out"] -= alpha * dw_out
    for idx in context_indices:
        model["w_in"][idx] -= alpha * dw_in

# training step (for training loop)
def train_step(model, context_indices, center_idx, alpha):
    h, z = forward(model, context_indices)
    # print(f"predicted word prob: {z[center_idx]:.4f}")
    l = loss(z, center_idx)
    backward(model, h, z, context_indices, center_idx, alpha)
    return l
