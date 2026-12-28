"""
embeddings.py - builds the embedding matrix from AraVec.

The embedding layer of each network is a big table: one row per word in OUR vocabulary,
EMBEDDING_DIM numbers per row. Here we fill that table:
    - word found in AraVec  -> copy its AraVec vector
    - word not in AraVec    -> small random vector (the network can learn it if fine-tuning)
    - row 0 (padding)       -> all zeros
"""
import numpy as np

import config


def find_aravec_file(path=config.ARAVEC_MODEL):
    """Return the AraVec .mdl file, or None if no AraVec model is in embeddings/."""
    if path.exists():
        return path
    candidates = sorted(config.EMB_DIR.rglob("*.mdl")) if config.EMB_DIR.exists() else []
    return candidates[0] if candidates else None


def load_aravec(path):
    """Load the word vectors with gensim. mmap='r' reads them from disk instead of copying into RAM."""
    import gensim

    errors = []
    for loader in (lambda: gensim.models.Word2Vec.load(str(path), mmap="r").wv,
                   lambda: gensim.models.Word2Vec.load(str(path)).wv,
                   lambda: gensim.models.KeyedVectors.load(str(path), mmap="r")):
        try:
            return loader()
        except Exception as e:  # try the next way of loading
            errors.append(repr(e))
    raise RuntimeError(
        f"Could not load AraVec file {path}.\n"
        "Make sure you unzipped ALL files from the zip (the .mdl file AND the .npy files) "
        "into the same folder.\nErrors:\n  " + "\n  ".join(errors))


def build_embedding_matrix(vocab, word_vectors, dim=config.EMBEDDING_DIM, seed=config.SEED):
    if word_vectors.vector_size != dim:
        raise ValueError(f"AraVec vectors have size {word_vectors.vector_size}, "
                         f"but EMBEDDING_DIM in config.py is {dim}. Make them match.")
    rng = np.random.default_rng(seed)
    matrix = rng.normal(0.0, 0.1, size=(len(vocab), dim)).astype(np.float32)
    matrix[0] = 0.0                                   # padding row
    found = 0
    for word, idx in vocab.word_to_id.items():
        if idx < 2:
            continue
        if word in word_vectors:
            matrix[idx] = word_vectors[word]
            found += 1
    coverage = found / max(1, len(vocab) - 2)
    return matrix, coverage
