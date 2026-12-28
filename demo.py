"""
demo.py - STEP 4. Live demo: type an Arabic sentence, see what each trained model predicts.

    python demo.py                 # web page (Gradio) at http://127.0.0.1:7860
    python demo.py --share         # also gives a public link (useful on Colab / for the presentation)
    python demo.py --cli           # simple version in the terminal, no Gradio needed

By default it loads the best run of each model (by macro-F1). Use --runs to choose:
    python demo.py --runs lstm_finetune gru_finetune cnn_finetune
"""
import argparse
import json
import warnings

import config
from preprocess import Vocabulary, normalize_arabic, tokenize, tokenize_with_negation

# same harmless Keras warning as in models.py (LSTM/GRU do use the padding mask)
warnings.filterwarnings("ignore", message=r".*was passed an input with a mask attached to it.*")

EXAMPLES = [   # short reviews written for this demo
    "رواية رائعة جدا، استمتعت بكل صفحة فيها وأنصح الجميع بقراءتها",
    "كتاب ممل ولم أستطع إكماله، مضيعة للوقت",
    "الكتاب عادي، فيه أجزاء جيدة وأجزاء مملة",
    "الفكرة جميلة لكن الأسلوب ضعيف والنهاية مخيبة للآمال",
    "من أفضل ما قرأت هذا العام، الكاتب مبدع",
    "كتاب غير سيء",
    "كتاب غير جيد",
    "الرواية ليست مملة",
]

SOURCE_NAMES = {"labr": "LABR (book reviews)", "hard": "HARD (hotel reviews)",
                "astd": "ASTD (tweets)"}

LABELS = {"negative": "☹️ Negative / سلبي", "neutral": "😐 Neutral / محايد",
          "positive": "😊 Positive / إيجابي"}


def pick_runs(requested):
    finished = {}
    for path in config.RESULTS_DIR.glob("*/metrics.json"):
        m = json.load(open(path))
        if not m.get("quick_test") and (path.parent / "model.keras").exists():
            finished[path.parent.name] = m
    if requested:
        missing = [r for r in requested if r not in finished]
        if missing:
            raise SystemExit(f"Not trained yet: {missing}. Finished runs: {sorted(finished)}")
        return requested
    best = {}
    for name, m in finished.items():
        if m["model"] not in best or m["macro_f1"] > finished[best[m["model"]]]["macro_f1"]:
            best[m["model"]] = name
    if not best:
        raise SystemExit(f"No trained models in {config.RESULTS_DIR} - run train.py or run_all.py "
                         "first (with the same TASK and SPLIT in config.py).")
    return [best[m] for m in config.MODELS if m in best]


class SentimentDemo:
    def __init__(self, run_names):
        import keras
        self.vocab = Vocabulary.load(config.ARTIFACTS_DIR / "vocab.json")
        self.models = {name: keras.models.load_model(config.RESULTS_DIR / name / "model.keras")
                       for name in run_names}

    def predict(self, text):
        """Returns, for each model, one probability per class, e.g.
        {"lstm_finetune": {"negative": 0.05, "neutral": 0.15, "positive": 0.80}, ...}"""
        tokens, flags = tokenize_with_negation(text, config.NEGATION_SCOPE)
        x = [self.vocab.encode(tokens, config.MAX_LEN)[None, :],
             Vocabulary.encode_flags(flags if config.USE_NEGATION else [], config.MAX_LEN)[None, :]]
        out = {}
        for name, m in self.models.items():
            probs = m.predict(x, verbose=0)[0]
            out[name] = {c: float(p) for c, p in zip(config.CLASS_NAMES, probs)}
        return out

    def explain_tokens(self, text):
        """Show which words the model actually 'sees' (unknown words become <oov>)."""
        return [w if w in self.vocab.word_to_id else f"<oov:{w}>" for w in tokenize(text)]

    def as_markdown(self, text):
        if not text.strip():
            return "اكتب جملة أولاً / Type a sentence first."
        names = config.CLASS_NAMES
        rows = ["| Model | Prediction | " + " | ".join(f"P({c})" for c in names) + " |",
                "|---|---|" + "---|" * len(names)]
        for model_name, probs in self.predict(text).items():
            best = max(probs, key=probs.get)          # class with the highest probability
            rows.append(f"| {model_name} | {LABELS[best]} | "
                        + " | ".join(f"{probs[c]:.2f}" for c in names) + " |")
        unknown = sum(t.startswith("<oov") for t in self.explain_tokens(text))
        tokens, flags = tokenize_with_negation(text, config.NEGATION_SCOPE)
        negated = [t for t, f in zip(tokens, flags) if f] if config.USE_NEGATION else []
        rows.append(f"\nNegated words: {'، '.join(negated) if negated else 'none'}  \n"
                    f"Normalized text: `{normalize_arabic(text)}`  \n"
                    f"Words unknown to the vocabulary: {unknown} of {len(tokenize(text))}")
        return "\n".join(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--runs", nargs="+", help="result folder names, e.g. lstm_finetune")
    parser.add_argument("--cli", action="store_true", help="terminal demo instead of a web page")
    parser.add_argument("--share", action="store_true", help="public Gradio link")
    args = parser.parse_args()

    demo = SentimentDemo(pick_runs(args.runs))
    print("Loaded:", ", ".join(demo.models))

    if args.cli:
        print("Type an Arabic sentence (empty line to quit).")
        while True:
            text = input("\n> ").strip()
            if not text:
                break
            print(demo.as_markdown(text))
        return

    build_ui(demo).launch(share=args.share)


def build_ui(demo):
    import gradio as gr
    return gr.Interface(
        fn=demo.as_markdown,
        inputs=gr.Textbox(lines=4, rtl=True, label="Arabic book review / مراجعة كتاب"),
        outputs=gr.Markdown(),
        examples=EXAMPLES,
        title="Arabic Sentiment Analysis - LSTM vs GRU vs 1D CNN",
        description=("Trained on " + " + ".join(SOURCE_NAMES[d] for d in config.DATASETS)
                     + ", with AraVec word embeddings."),
        flagging_mode="never",
    )


if __name__ == "__main__":
    main()
