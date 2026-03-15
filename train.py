import numpy as np
import matplotlib.pyplot as plt
import time

from data import word_to_id, skipgram_data, cbow_data
import skip_gram
import cbow

n_iter        = 50
learning_rate = 0.05
k             = 5  # number of negative samples for skip-gram

center_indices, context_indices = skipgram_data

print("skip-gram training started.")

# skip-gram with negative sampling
sg_model   = skip_gram.init_network(len(word_to_id), n_embedding=10)
history_sg = []
sg_start   = time.time()
for epoch in range(n_iter):
    epoch_loss = 0
    for c, t in zip(center_indices, context_indices):
        epoch_loss += skip_gram.train_step(sg_model, c, t, skip_gram.noise_dist, k, learning_rate)
    history_sg.append(epoch_loss / len(center_indices))
    # print(f"[skip-gram] epoch {epoch+1}/{n_iter}  loss: {history_sg[-1]:.4f}")
sg_time = time.time() - sg_start
print(f"skip-gram: {sg_time:.1f}s")

print("cbow training started.")
# cbow with full softmax
cbow_model   = cbow.init_network(len(word_to_id), n_embedding=10)
history_cbow = []
cbow_start   = time.time()
for epoch in range(n_iter):
    epoch_loss = 0
    for context, center in cbow_data:
        epoch_loss += cbow.train_step(cbow_model, context, center, learning_rate)
    history_cbow.append(epoch_loss / len(cbow_data))
    # print(f"[cbow] epoch {epoch+1}/{n_iter}  loss: {history_cbow[-1]:.4f}")
cbow_time = time.time() - cbow_start
print(f"cbow: {cbow_time:.1f}s")

print("printing plots.")

# plot and compare
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10, 4))

ax1.plot(history_sg, color="skyblue")
ax1.set_title("Skip-gram (negative sampling, k=5)")
ax1.set_xlabel("Epoch")
ax1.set_ylabel("Avg loss per pair")

ax2.plot(history_cbow, color="salmon")
ax2.set_title("CBOW (full softmax)")
ax2.set_xlabel("Epoch")
ax2.set_ylabel("Avg loss per example")

plt.tight_layout()
plt.savefig("loss_comparison.png", dpi=150)
plt.show()

print("saved plots.")