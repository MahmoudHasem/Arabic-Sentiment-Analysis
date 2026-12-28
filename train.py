"""
train.py - STEP 2. Train and evaluate ONE model.

    python train.py --model lstm --emb frozen
    python train.py --model gru  --emb finetune
    python train.py --model cnn  --emb random
    python train.py --model lstm --emb random --quick     # 1-epoch smoke test on a small subset

Results go to results/<TASK>_<SPLIT>/<model>_<emb>/ , e.g. results/3class_balanced/lstm_frozen/ :
    model.keras     the trained network (used by demo.py)
    metrics.json    test accuracy, precision, recall, F1, confusion matrix, time, parameters
    history.json    loss/accuracy per epoch
    curves.png      training curves for your slides
    errors.csv      the test reviews the model got most confidently wrong
"""
import argparse
import csv
import json
import time

import numpy as np

import config

# Colors for charts (light background): slot 1 blue, slot 2 orange; text greys
BLUE, ORANGE, INK, INK_2, GRID = "#257de0", "#f47230", "#191919", "#666666", "#e5e5e5"


def load_artifacts():
    if not (config.ARTIFACTS_DIR / "dataset.npz").exists():
        raise SystemExit("artifacts/dataset.npz not found - run `python prepare.py` first.")
    data = dict(np.load(config.ARTIFACTS_DIR / "dataset.npz"))
    with open(config.ARTIFACTS_DIR / "vocab.json", encoding="utf-8") as f:
        vocab_size = len(json.load(f))
    matrix_path = config.ARTIFACTS_DIR / "embedding_matrix.npy"
    matrix = np.load(matrix_path) if matrix_path.exists() else None
    return data, vocab_size, matrix


def class_weights(y):
    """Give rarer classes more weight so the model can't win by always guessing the common class.
    On a balanced split every weight is 1.0."""
    counts = np.bincount(y, minlength=config.NUM_CLASSES)
    return {c: float(len(y) / (config.NUM_CLASSES * counts[c])) for c in range(config.NUM_CLASSES)}


def evaluate(model, X, y, sources=None):
    from sklearn.metrics import (accuracy_score, confusion_matrix,
                                 precision_recall_fscore_support)
    labels = list(range(config.NUM_CLASSES))
    probs = model.predict(X, batch_size=256, verbose=0)      # shape (reviews, classes)
    preds = probs.argmax(axis=1)                             # class with the highest probability
    p, r, f, _ = precision_recall_fscore_support(y, preds, labels=labels, zero_division=0)
    metrics = {
        "accuracy": float(accuracy_score(y, preds)),
        "macro_f1": float(f.mean()),                         # average F1 over the classes
        "classes": list(config.CLASS_NAMES),
        # rows = true class, columns = predicted class
        "confusion_matrix": confusion_matrix(y, preds, labels=labels).tolist(),
    }
    for i, name in enumerate(config.CLASS_NAMES):
        metrics[f"precision_{name}"] = float(p[i])
        metrics[f"recall_{name}"] = float(r[i])
        metrics[f"f1_{name}"] = float(f[i])
    if sources is not None:            # accuracy per dataset: books (labr), hotels (hard), tweets (astd)
        sources = np.array(sources)
        for src in sorted(set(sources)):
            m = sources == src
            _, _, f_src, _ = precision_recall_fscore_support(
                y[m], preds[m], labels=sorted(set(y[m])), zero_division=0)
            metrics[f"accuracy_{src}"] = float(accuracy_score(y[m], preds[m]))
            metrics[f"macro_f1_{src}"] = float(f_src.mean())
    return probs, preds, metrics


def negation_metrics(model, data):
    """Accuracy on the separate negation test (adjectives never used in training sentences)."""
    probs = model.predict([data["X_neg"], data["F_neg"]], batch_size=256, verbose=0)
    correct = probs.argmax(axis=1) == data["y_neg"]
    negated = data["neg_is_negated"].astype(bool)
    return {"accuracy_negation_test": float(correct.mean()),
            "accuracy_negated_sentences": float(correct[negated].mean()),
            "accuracy_plain_sentences": float(correct[~negated].mean())}


def print_sanity_checks(model):
    """The example sentences from augment.SANITY, e.g. "كتاب غير سىء"."""
    import augment
    from preprocess import Vocabulary, tokenize_with_negation
    vocab = Vocabulary.load(config.ARTIFACTS_DIR / "vocab.json")
    for text, expected in augment.SANITY:
        tokens, flags = tokenize_with_negation(text, config.NEGATION_SCOPE)
        x = [vocab.encode(tokens, config.MAX_LEN)[None, :],
             Vocabulary.encode_flags(flags if config.USE_NEGATION else [], config.MAX_LEN)[None, :]]
        p = model.predict(x, verbose=0)[0]
        got = config.CLASS_NAMES[int(p.argmax())]
        print(f"    {'OK ' if got == expected else 'XX '} {got:8} ({p.max():.2f})  expected {expected:8}  {text}")


def plot_curves(history, title, path):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    epochs = np.arange(1, len(history["loss"]) + 1)
    best = int(np.argmin(history["val_loss"])) + 1
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), dpi=150)
    for ax, key, label in ((axes[0], "loss", "Loss"), (axes[1], "accuracy", "Accuracy")):
        ax.plot(epochs, history[key], color=BLUE, linewidth=2, marker="o", markersize=5, label="Training")
        ax.plot(epochs, history[f"val_{key}"], color=ORANGE, linewidth=2, marker="o", markersize=5,
                label="Validation")
        ax.axvline(best, color=INK_2, linewidth=1, linestyle=":")
        ax.set_xlabel("Epoch", color=INK_2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ax.set_title(label, color=INK, loc="left")
        ax.grid(color=GRID)
        ax.set_axisbelow(True)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        ax.legend(frameon=False)
    axes[0].text(best, axes[0].get_ylim()[1], " best epoch", color=INK_2, va="top", fontsize=8)
    fig.suptitle(title, color=INK, x=0.01, ha="left")
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def save_errors(probs, preds, y, path, n=30, sources=None):
    """The most confident mistakes - great examples for the 'error analysis' slide."""
    test_texts = json.load(open(config.ARTIFACTS_DIR / "test_texts.json", encoding="utf-8"))
    names = config.CLASS_NAMES
    wrong = np.where(preds != y)[0]
    confidence = probs[wrong, preds[wrong]]                  # how sure the model was of its wrong answer
    with open(path, "w", newline="", encoding="utf-8-sig") as f:      # utf-8-sig opens fine in Excel
        w = csv.writer(f)
        w.writerow(["source", "true", "predicted"] + [f"p_{c}" for c in names] + ["text"])
        for i in wrong[np.argsort(-confidence)][:n]:
            w.writerow([sources[i] if sources else "", names[y[i]], names[preds[i]]]
                       + [f"{v:.3f}" for v in probs[i]] + [test_texts[i]])


def run(model_name, emb_mode, epochs=None, quick=False):
    import keras
    from models import build_model

    keras.utils.set_random_seed(config.SEED)          # same start every time -> fair comparison
    data, vocab_size, matrix = load_artifacts()
    # each input is a pair: [word IDs, negation flags]
    X_train, y_train = [data["X_train"], data["F_train"]], data["y_train"]
    X_val, y_val = [data["X_val"], data["F_val"]], data["y_val"]
    X_test, y_test = [data["X_test"], data["F_test"]], data["y_test"]
    if quick:                                         # smoke test: small subset, 1 epoch
        X_train, y_train = [a[:1000] for a in X_train], y_train[:1000]
        X_val, y_val = [a[:300] for a in X_val], y_val[:300]
        epochs = 1

    model = build_model(model_name, vocab_size, emb_mode, matrix)   # fresh, untrained
    run_dir = config.RESULTS_DIR / f"{model_name}_{emb_mode}{'_quick' if quick else ''}"
    run_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        # stop when validation loss stops improving, and roll back to the best epoch
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=config.PATIENCE,
                                      restore_best_weights=True, verbose=1),
        # halve the learning rate if validation loss stalls for 2 epochs
        keras.callbacks.ReduceLROnPlateau(monitor="val_loss", factor=0.5, patience=2, verbose=1),
        keras.callbacks.CSVLogger(str(run_dir / "log.csv")),
    ]

    print(f"\n=== Training {model.name}: {len(y_train)} train / {len(y_val)} val reviews ===")
    start = time.time()
    hist = model.fit(X_train, y_train,
                     validation_data=(X_val, y_val),
                     epochs=epochs or config.EPOCHS,
                     batch_size=config.BATCH_SIZE,
                     class_weight=class_weights(y_train),
                     callbacks=callbacks,
                     verbose=2)
    train_seconds = time.time() - start
    history = {k: [float(v) for v in vals] for k, vals in hist.history.items()}

    sources_path = config.ARTIFACTS_DIR / "test_sources.json"
    sources = json.load(open(sources_path)) if sources_path.exists() else None
    probs, preds, metrics = evaluate(model, X_test, y_test, sources)
    metrics.update(negation_metrics(model, data))
    metrics.update(
        model=model_name, embedding=emb_mode, task=config.TASK, split=config.SPLIT,
        epochs_run=len(history["loss"]),
        best_epoch=int(np.argmin(history["val_loss"])) + 1,
        train_seconds=round(train_seconds, 1),
        trainable_params=int(sum(np.prod(w.shape) for w in model.trainable_weights)),
        total_params=int(model.count_params()),
        quick_test=quick)

    model.save(run_dir / "model.keras")
    json.dump(history, open(run_dir / "history.json", "w"), indent=2)
    json.dump(metrics, open(run_dir / "metrics.json", "w"), indent=2)
    plot_curves(history, f"{model.name} - test accuracy {metrics['accuracy']:.1%}, "
                         f"macro-F1 {metrics['macro_f1']:.3f}", run_dir / "curves.png")
    save_errors(probs, preds, y_test, run_dir / "errors.csv", sources=sources)

    print(f"\nTest accuracy {metrics['accuracy']:.4f} | macro-F1 {metrics['macro_f1']:.4f} | "
          f"{train_seconds:.0f}s | saved to {run_dir}")
    print(f"Negation test (unseen adjectives): {metrics['accuracy_negation_test']:.4f} overall | "
          f"{metrics['accuracy_negated_sentences']:.4f} on sentences with negation")
    print_sanity_checks(model)
    for src in config.DATASETS:
        if f"accuracy_{src}" in metrics:
            print(f"    {src:5}: accuracy {metrics[f'accuracy_{src}']:.4f} | "
                  f"macro-F1 {metrics[f'macro_f1_{src}']:.4f}")
    return metrics


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train one sentiment model on LABR")
    parser.add_argument("--model", choices=config.MODELS, required=True)
    parser.add_argument("--emb", choices=config.EMBEDDING_MODES, default="frozen",
                        help="random | frozen (AraVec, fixed) | finetune (AraVec, updated)")
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--quick", action="store_true", help="1-epoch smoke test on a small subset")
    args = parser.parse_args()
    run(args.model, args.emb, args.epochs, args.quick)
