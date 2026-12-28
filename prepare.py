"""
prepare.py - STEP 1. Run once before training.

    python prepare.py

What it does:
  1. downloads the datasets in config.DATASETS (LABR, HARD, ASTD) and builds the chosen
     task (3class / 2class) and split (balanced / unbalanced)
  2. holds out VAL_FRACTION of the training reviews as a validation set
  3. cleans every review and builds the vocabulary from the training reviews only
  4. turns every review into a fixed-length list of word ids
  5. if an AraVec model is in embeddings/, builds the embedding matrix from it
  6. saves everything in artifacts/<TASK>_<SPLIT>/ so training does not repeat this work
"""
import json

import numpy as np
from sklearn.model_selection import train_test_split

import config
from data import load_dataset
from embeddings import build_embedding_matrix, find_aravec_file, load_aravec
import augment
from preprocess import OOV_ID, PAD_ID, Vocabulary, tokenize_with_negation


def save_length_histogram(token_lists, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    lengths = np.array([len(t) for t in token_lists])
    fig, ax = plt.subplots(figsize=(8, 4.5), dpi=150)
    ax.hist(np.clip(lengths, 0, 600), bins=60, color="#257de0", edgecolor="white", linewidth=1)
    ax.axvline(config.MAX_LEN, color="#191919", linewidth=2, linestyle="--")
    share = (lengths <= config.MAX_LEN).mean()
    ax.text(config.MAX_LEN + 8, ax.get_ylim()[1] * 0.9,
            f"MAX_LEN = {config.MAX_LEN}\n{share:.0%} fit fully", color="#191919")
    ax.set_xlabel("Words per sentence (clipped at 600)", color="#666666")
    ax.set_ylabel("Number of sentences", color="#666666")
    ax.set_title("Training sentences: length distribution", color="#191919", loc="left")
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color="#e5e5e5")
    ax.set_axisbelow(True)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    config.ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. load
    (train_texts, train_labels, train_sources,
     test_texts, test_labels, test_sources) = load_dataset(config.TASK, config.SPLIT, config.DATASETS)
    print(f"{' + '.join(d.upper() for d in config.DATASETS)} | {config.TASK}, {config.SPLIT} split: "
          f"{len(train_texts)} train / {len(test_texts)} test sentences")

    # 2. validation split (stratified = same class proportions in both parts)
    tr_texts, val_texts, tr_labels, val_labels = train_test_split(
        train_texts, train_labels, test_size=config.VAL_FRACTION,
        stratify=train_labels, random_state=config.SEED)

    # 2b. negation: add the example sentences to the TRAINING part only
    n_added = 0
    if config.USE_NEGATION:
        aug_texts, aug_labels = augment.training_sentences()
        tr_texts, tr_labels = list(tr_texts) + aug_texts, list(tr_labels) + aug_labels
        n_added = len(aug_texts)
        print(f"Added {n_added} negation example sentences to the training data")

    def tokens_and_flags(texts):
        pairs = [tokenize_with_negation(t, config.NEGATION_SCOPE) for t in texts]
        tokens = [p[0] for p in pairs]
        flags = np.stack([Vocabulary.encode_flags(p[1] if config.USE_NEGATION else [], config.MAX_LEN)
                          for p in pairs])
        return tokens, flags

    # 3. vocabulary from training reviews only (never look at test data)
    tr_tokens, F_train = tokens_and_flags(tr_texts)
    val_tokens, F_val = tokens_and_flags(val_texts)
    te_tokens, F_test = tokens_and_flags(test_texts)
    neg_texts, neg_labels, neg_is_negated = augment.negation_test_sentences()
    neg_tokens, F_neg = tokens_and_flags(neg_texts)
    vocab = Vocabulary.build(tr_tokens, config.MIN_WORD_COUNT, config.MAX_VOCAB)
    vocab.save(config.ARTIFACTS_DIR / "vocab.json")
    print(f"Vocabulary: {len(vocab)} words (including <pad> and <oov>)")

    # 4. encode
    encode = lambda token_lists: np.stack([vocab.encode(t, config.MAX_LEN) for t in token_lists])
    X_train, X_val, X_test, X_neg = encode(tr_tokens), encode(val_tokens), encode(te_tokens), encode(neg_tokens)
    # F_* = negation flags (1 = word is negated), same shape as the word IDs
    np.savez_compressed(config.ARTIFACTS_DIR / "dataset.npz",
                        X_train=X_train, F_train=F_train, y_train=np.array(tr_labels, dtype=np.int32),
                        X_val=X_val, F_val=F_val, y_val=np.array(val_labels, dtype=np.int32),
                        X_test=X_test, F_test=F_test, y_test=np.array(test_labels, dtype=np.int32),
                        X_neg=X_neg, F_neg=F_neg, y_neg=np.array(neg_labels, dtype=np.int32),
                        neg_is_negated=np.array(neg_is_negated))
    with open(config.ARTIFACTS_DIR / "negation_test_texts.json", "w", encoding="utf-8") as f:
        json.dump(neg_texts, f, ensure_ascii=False)
    with open(config.ARTIFACTS_DIR / "test_texts.json", "w", encoding="utf-8") as f:
        json.dump(test_texts, f, ensure_ascii=False)
    with open(config.ARTIFACTS_DIR / "test_sources.json", "w") as f:     # labr / hard / astd
        json.dump(test_sources, f)

    real = X_test[X_test != PAD_ID]
    def class_counts(labels):
        counts = np.bincount(labels, minlength=config.NUM_CLASSES)
        return {name: int(c) for name, c in zip(config.CLASS_NAMES, counts)}

    stats = {
        "task": config.TASK, "split": config.SPLIT, "datasets": list(config.DATASETS),
        "train": len(X_train), "val": len(X_val), "test": len(X_test),
        "train_classes": class_counts(tr_labels),
        "test_classes": class_counts(test_labels),
        "train_sources": {s: train_sources.count(s) for s in config.DATASETS},
        "test_sources": {s: test_sources.count(s) for s in config.DATASETS},
        "vocab_size": len(vocab), "max_len": config.MAX_LEN,
        "use_negation": config.USE_NEGATION, "negation_sentences_added": n_added,
        "negation_test_sentences": len(neg_texts),
        "train_reviews_with_negation": int((F_train.sum(axis=1) > 0).sum()),
        "test_unknown_word_rate": float(np.mean(real == OOV_ID)),
    }
    save_length_histogram(tr_tokens, config.ARTIFACTS_DIR / "review_lengths.png")

    # 5. AraVec embedding matrix
    aravec_path = find_aravec_file()
    if aravec_path is None:
        print("\nNo AraVec model found in embeddings/ - only the 'random' embedding mode "
              "will be available.\nDownload one (see README) and run prepare.py again.")
    else:
        print(f"\nLoading AraVec from {aravec_path.name} (this can take a minute) ...")
        wv = load_aravec(aravec_path)
        matrix, coverage = build_embedding_matrix(vocab, wv)
        np.save(config.ARTIFACTS_DIR / "embedding_matrix.npy", matrix)
        stats.update(aravec_file=aravec_path.name, aravec_vocab_coverage=coverage)
        print(f"AraVec covers {coverage:.1%} of our vocabulary")

    with open(config.ARTIFACTS_DIR / "stats.json", "w") as f:
        json.dump(stats, f, indent=2)
    print(f"\nSaved to {config.ARTIFACTS_DIR}:", json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
