import re
import numpy as np
from datasets import load_dataset

# using wikitext-2 from huggingface - small clean wikipedia dataset
dataset = load_dataset("wikitext", "wikitext-2-raw-v1", split="train")

print("dataset loaded.")

# skip blank lines and section headers like "= Title ="
text = " ".join(line for line in dataset["text"]
                if line.strip() and not line.strip().startswith("="))


def tokenize(text):
    # just grab words, lowercase everything
    pattern = re.compile(r'[A-Za-z]+[\w^\']*|[\w^\']*[A-Za-z]+[\w^\']*')
    return pattern.findall(text.lower())


# only take the first 10k tokens, full dataset is way too slow to train on
tokens = tokenize(text)[:10_000]

print("dataset tokenised.")
# print(f"total tokens: {len(tokens)}")
# print(f"sample: {tokens[:10]}")


def mapping(tokens):
    word_to_id = {}
    id_to_word = {}
    for i, token in enumerate(set(tokens)):
        word_to_id[token] = i
        id_to_word[i] = token
    return word_to_id, id_to_word


word_to_id, id_to_word = mapping(tokens)

print("token mappings defined.")
# print(f"vocab size: {len(word_to_id)}")

np.random.seed(42)


# skip-gram: predict context words from the center word
# each (center, context) pair is one training example
def generate_skipgram_data(tokens, word_to_id, window):
    center_indices  = []
    context_indices = []
    n_tokens = len(tokens)

    for i in range(n_tokens):
        for j in range(max(0, i - window), min(n_tokens, i + window + 1)):
            if i == j:
                continue
            center_indices.append(word_to_id[tokens[i]])
            context_indices.append(word_to_id[tokens[j]])

    return np.array(center_indices), np.array(context_indices)


# cbow: predict center word from surrounding context words
# each example is all the context indices + the center word index
def generate_cbow_data(tokens, word_to_id, window):
    data     = []
    n_tokens = len(tokens)

    for i in range(n_tokens):
        context = [word_to_id[tokens[j]]
                   for j in range(max(0, i - window), min(n_tokens, i + window + 1))
                   if j != i]
        center = word_to_id[tokens[i]]
        data.append((context, center))

    return data


skipgram_data = generate_skipgram_data(tokens, word_to_id, window=2)
print("skipgram pairs loaded.")
print(f"skipgram pairs: {len(skipgram_data[0])}")

cbow_data     = generate_cbow_data(tokens, word_to_id, window=2)
print("cbow pairs loaded.")
print(f"cbow examples: {len(cbow_data)}")
