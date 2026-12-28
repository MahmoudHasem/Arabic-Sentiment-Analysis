"""
compare.py - STEP 3. Collects every finished run and makes the comparison for your slides.

    python compare.py

Creates in results/<TASK>_<SPLIT>/ (e.g. results/3class_balanced/):
    comparison.csv              one row per run (accuracy, macro-F1, parameters, time, epochs)
    comparison_macro_f1.png     bar chart: LSTM vs GRU vs CNN for each embedding mode
    validation_curves.png       validation accuracy per epoch, one panel per embedding mode
    best_confusion_matrix.png   confusion matrix of the best run
"""
import csv
import json

import numpy as np

import config

COLORS = {"lstm": "#257de0", "gru": "#f47230", "cnn": "#00b894"}   # fixed color per model
NAMES = {"lstm": "LSTM", "gru": "GRU", "cnn": "1D CNN"}
EMB_NAMES = {"random": "Random init\n(learned from LABR)", "frozen": "AraVec frozen",
             "finetune": "AraVec fine-tuned"}
INK, INK_2, GRID = "#191919", "#666666", "#e5e5e5"


def load_runs():
    runs = []
    for path in sorted(config.RESULTS_DIR.glob("*/metrics.json")):
        m = json.load(open(path))
        if m.get("quick_test"):
            continue
        m["history"] = json.load(open(path.parent / "history.json"))
        runs.append(m)
    return runs


def _legend_handles(models):
    from matplotlib.patches import Patch
    return [Patch(color=COLORS[m], label=NAMES[m]) for m in models]


def _style(ax):
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    ax.grid(axis="y", color=GRID)
    ax.set_axisbelow(True)


def plot_bars(runs, path):
    import matplotlib.pyplot as plt
    modes = [e for e in config.EMBEDDING_MODES if any(r["embedding"] == e for r in runs)]
    models = [m for m in config.MODELS if any(r["model"] == m for r in runs)]
    width = 0.8 / len(models)
    fig, ax = plt.subplots(figsize=(9, 5), dpi=150)
    for j, model in enumerate(models):
        for i, mode in enumerate(modes):
            r = next((r for r in runs if r["model"] == model and r["embedding"] == mode), None)
            if r is None:
                continue
            x = i + (j - (len(models) - 1) / 2) * width
            ax.bar(x, r["macro_f1"], width, color=COLORS[model], edgecolor="white", linewidth=2)
            ax.text(x, r["macro_f1"] + 0.01, f"{r['macro_f1']:.3f}", ha="center", va="bottom",
                    fontsize=8, color=INK)
    ax.set_xticks(range(len(modes)), [EMB_NAMES[m] for m in modes], color=INK_2)
    ax.set_ylim(0, 1.08)
    ax.set_ylabel("Macro-F1 on the LABR test set", color=INK_2)
    ax.set_title(f"LSTM vs GRU vs 1D CNN, by embedding type ({' / '.join(config.CLASS_NAMES)})",
                 color=INK, loc="left")
    ax.legend(handles=_legend_handles(models), frameon=False, ncol=len(models), loc="upper left")
    _style(ax)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def plot_val_curves(runs, path):
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator
    modes = [e for e in config.EMBEDDING_MODES if any(r["embedding"] == e for r in runs)]
    fig, axes = plt.subplots(1, len(modes), figsize=(4.2 * len(modes), 4), dpi=150,
                             sharey=True, squeeze=False)
    for ax, mode in zip(axes[0], modes):
        for model in config.MODELS:
            r = next((r for r in runs if r["model"] == model and r["embedding"] == mode), None)
            if r is None:
                continue
            acc = r["history"]["val_accuracy"]
            ax.plot(range(1, len(acc) + 1), acc, color=COLORS[model], linewidth=2,
                    marker="o", markersize=4, label=NAMES[model])
        ax.set_title(EMB_NAMES[mode].replace("\n", " "), color=INK, loc="left", fontsize=10)
        ax.set_xlabel("Epoch", color=INK_2)
        ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        _style(ax)
    axes[0][0].set_ylabel("Validation accuracy", color=INK_2)
    models = [m for m in config.MODELS if any(r["model"] == m for r in runs)]
    fig.legend(handles=_legend_handles(models), frameon=False, ncol=len(models),
               loc="upper right")
    fig.suptitle("Validation accuracy per epoch", color=INK, x=0.01, ha="left")
    fig.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(path)
    plt.close(fig)


def plot_confusion(run, path):
    import matplotlib.pyplot as plt
    cm = np.array(run["confusion_matrix"])
    size = 1.4 * len(cm) + 1.8
    fig, ax = plt.subplots(figsize=(size + 0.6, size), dpi=150)
    ax.imshow(cm, cmap="Blues")
    labels = [c.capitalize() for c in run["classes"]]
    ticks = list(range(len(labels)))
    ax.set_xticks(ticks, labels)
    ax.set_yticks(ticks, labels)
    ax.set_xlabel("Predicted", color=INK_2)
    ax.set_ylabel("True", color=INK_2)
    for (i, j), v in np.ndenumerate(cm):
        ax.text(j, i, f"{v}\n({v / cm[i].sum():.0%} of row)", ha="center", va="center",
                color="white" if v > cm.max() / 2 else INK, fontsize=9)
    ax.set_title(f"Best run: {NAMES[run['model']]}, {EMB_NAMES[run['embedding']].splitlines()[0]}",
                 color=INK, loc="left", fontsize=10)
    fig.tight_layout()
    fig.savefig(path)
    plt.close(fig)


def main():
    import matplotlib
    matplotlib.use("Agg")

    runs = load_runs()
    if not runs:
        print("No finished runs in results/ yet - train some models first.")
        return
    runs.sort(key=lambda r: -r["macro_f1"])
    cols = (["model", "embedding", "accuracy", "macro_f1"]
            + [f"f1_{c}" for c in config.CLASS_NAMES]
            + [f"accuracy_{d}" for d in config.DATASETS]
            + ["accuracy_negation_test", "accuracy_negated_sentences"]
            + ["trainable_params", "total_params", "epochs_run", "best_epoch", "train_seconds"])
    with open(config.RESULTS_DIR / "comparison.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(cols)
        for r in runs:
            w.writerow([r.get(c, "") for c in cols])

    print(f"\n{'model':7} {'embedding':9} {'accuracy':>8} {'macro-F1':>8} {'negation':>8} {'params':>10} "
          f"{'epochs':>6} {'time(s)':>8}")
    for r in runs:
        print(f"{NAMES[r['model']]:7} {r['embedding']:9} {r['accuracy']:8.4f} {r['macro_f1']:8.4f} "
              f"{r.get('accuracy_negated_sentences', float('nan')):8.4f} "
              f"{r['trainable_params']:10,} {r['epochs_run']:6} {r['train_seconds']:8.0f}")

    plot_bars(runs, config.RESULTS_DIR / "comparison_macro_f1.png")
    plot_val_curves(runs, config.RESULTS_DIR / "validation_curves.png")
    plot_confusion(runs[0], config.RESULTS_DIR / "best_confusion_matrix.png")
    print(f"\nCharts and comparison.csv saved in {config.RESULTS_DIR}")


if __name__ == "__main__":
    main()
