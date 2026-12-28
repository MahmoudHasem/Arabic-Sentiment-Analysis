"""
run_all.py - trains every combination for the full experiment, then builds the comparison.

    python run_all.py                       # 3 models x 3 embedding modes = 9 runs
    python run_all.py --emb frozen          # only the main comparison (3 runs)
    python run_all.py --models lstm gru     # a subset

Runs that already have results/<TASK>_<SPLIT>/<model>_<emb>/metrics.json are skipped,
so if Colab disconnects you can just run it again and it continues.
"""
import argparse

import config
import train
from compare import main as compare


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--models", nargs="+", choices=config.MODELS, default=list(config.MODELS))
    parser.add_argument("--emb", nargs="+", choices=config.EMBEDDING_MODES,
                        default=list(config.EMBEDDING_MODES))
    args = parser.parse_args()

    has_aravec = (config.ARTIFACTS_DIR / "embedding_matrix.npy").exists()
    for emb in args.emb:
        if emb != "random" and not has_aravec:
            print(f"Skipping '{emb}' runs: no AraVec matrix (see README, then re-run prepare.py).")
            continue
        for model_name in args.models:
            if (config.RESULTS_DIR / f"{model_name}_{emb}" / "metrics.json").exists():
                print(f"Already done: {model_name}_{emb}")
                continue
            import keras
            keras.backend.clear_session()            # free memory from the previous model
            train.run(model_name, emb)
    compare()


if __name__ == "__main__":
    main()
