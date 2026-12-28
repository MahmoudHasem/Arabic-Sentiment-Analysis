"""
data.py - downloads and reads the LABR dataset (Large-scale Arabic Book Reviews).

LABR files (from github.com/mohamedadaly/LABR):
    reviews.tsv          rating<TAB>review id<TAB>user id<TAB>book id<TAB>review text
    2class-*-train.txt   line numbers (in reviews.tsv) of training reviews, 3-star reviews left out
    5class-*-train.txt   line numbers of training reviews, all ratings 1-5
    (and the matching *-test.txt files)

Labels used here:
    3class: 0 = negative (1-2 stars), 1 = neutral (3 stars), 2 = positive (4-5 stars)
    2class: 0 = negative (1-2 stars), 1 = positive (4-5 stars)

LABR has no ready-made 3-class split, so we build one from LABR's own 5-class
train/test split (which never mixes train and test reviews). For SPLIT = "balanced"
we randomly keep the same number of reviews in every class, so the model cannot score
well by guessing the most common class.

Extra datasets (used when config.DATASETS includes them):
    HARD - hotel reviews from Booking.com (balanced version: ratings 1-2 = negative, 4-5 = positive)
    ASTD - about 10,000 Arabic tweets labelled POS / NEG / NEUTRAL (mixed) / OBJ (objective).
           NEUTRAL and OBJ both become "neutral": a factual sentence carries no sentiment.
Neither has an official test split, so 20% of each is held out (stratified, fixed seed).
load_dataset() combines everything, keeps track of where each example came from
("labr", "hard", "astd"), and balances the classes while keeping the sources as even as possible.
"""
import io
import random
import re
import urllib.request
import zipfile

import config

FILES = ["reviews.tsv"] + [f"{task}-{s}-{part}.txt"
                           for task in ("2class", "5class")
                           for s in ("balanced", "unbalanced")
                           for part in ("train", "test")]


def download_labr(data_dir=config.DATA_DIR):
    """Download the LABR files once (about 40 MB). Skips files that already exist."""
    data_dir.mkdir(parents=True, exist_ok=True)
    for name in FILES:
        target = data_dir / name
        if target.exists() and target.stat().st_size > 0:
            continue
        print(f"Downloading {name} ...")
        urllib.request.urlretrieve(config.LABR_URL + name, target)


def _read_reviews(data_dir):
    ratings, texts = [], []
    with open(data_dir / "reviews.tsv", encoding="utf-8") as f:
        for line in f:
            rating, _review_id, _user_id, _book_id, text = line.rstrip("\n").split("\t", 4)
            ratings.append(int(rating))
            texts.append(text)
    return ratings, texts


def _read_indices(path):
    with open(path) as f:
        return [int(x) for x in f.read().split()]


def rating_to_label(rating, task=config.TASK):
    if task == "3class":
        return 0 if rating <= 2 else (1 if rating == 3 else 2)
    return 0 if rating <= 2 else 1          # 2class (3-star reviews are not in these splits)


def _balance(indices, labels, seed):
    """Keep the same number of reviews in every class (the size of the smallest class)."""
    by_class = {}
    for i, y in zip(indices, labels):
        by_class.setdefault(y, []).append(i)
    n = min(len(v) for v in by_class.values())
    rng = random.Random(seed)
    kept = [i for v in by_class.values() for i in rng.sample(v, n)]
    rng.shuffle(kept)
    return kept


def load_labr(task=config.TASK, split=config.SPLIT, data_dir=config.DATA_DIR):
    """Return (train_texts, train_labels, test_texts, test_labels)."""
    download_labr(data_dir)
    ratings, texts = _read_reviews(data_dir)

    def subset(part):
        if task == "2class":
            idx = _read_indices(data_dir / f"2class-{split}-{part}.txt")
        else:
            idx = _read_indices(data_dir / f"5class-unbalanced-{part}.txt")
            if split == "balanced":
                idx = _balance(idx, [rating_to_label(ratings[i], task) for i in idx],
                               seed=config.SEED)
        return [texts[i] for i in idx], [rating_to_label(ratings[i], task) for i in idx]

    train_texts, train_labels = subset("train")
    test_texts, test_labels = subset("test")
    return train_texts, train_labels, test_texts, test_labels


# ---------------------------------------------------------------- HARD (hotel reviews)
# Booking.com starts about half of the reviews with an automatic word for the score
# (e.g. "مخيب للأمل." on every bad score), and a few with the score itself, e.g. “8”.
# Left in, the model would just learn these words instead of reading the review,
# so they are removed. Longer phrases come first so "ضعيف جداً" is matched before "ضعيف".
_BOOKING_SCORE_WORDS = ("مخيب للأمل", "ضعيف جداً", "ضعيف جدا", "ضعيف", "جيد جداً", "جيد جدا", "جيد",
                        "استثنائي", "ممتاز", "رائع", "مقبول")
_NUMERIC_TITLE = re.compile(r'^\s*“\s*[\d.,]+\s*”\s*\.?')


def _strip_booking_score(text):
    text = _NUMERIC_TITLE.sub("", text).strip()
    bare = text.lstrip('"').strip()
    for word in _BOOKING_SCORE_WORDS:
        if bare.startswith(word + "."):
            return bare[len(word) + 1:].strip()
    return text


def load_hard(task=config.TASK, data_dir=config.DATA_DIR.parent / "hard"):
    """All HARD balanced reviews as (texts, labels). HARD has no 3-star reviews, so no neutral."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "balanced-reviews.txt"
    if not target.exists():
        print("Downloading HARD (hotel reviews) ...")
        raw = urllib.request.urlopen(config.HARD_URL).read()
        with zipfile.ZipFile(io.BytesIO(raw)) as z:
            name = next(n for n in z.namelist() if n.endswith(".txt"))
            target.write_bytes(z.read(name))
    texts, labels = [], []
    lines = target.read_text(encoding="utf-16").splitlines()
    for line in lines[1:]:                      # columns: no, hotel, rating, user type, room, nights, review
        parts = line.split("\t")
        if len(parts) < 7 or not parts[2].strip().isdigit():
            continue
        rating = int(parts[2])
        if rating == 3:
            continue
        text = _strip_booking_score(parts[6])
        if text:
            texts.append(text)
            labels.append(rating_to_label(rating, task))
    return texts, labels


# ---------------------------------------------------------------- ASTD (tweets)
def load_astd(task=config.TASK, data_dir=config.DATA_DIR.parent / "astd"):
    """All ASTD tweets as (texts, labels)."""
    data_dir.mkdir(parents=True, exist_ok=True)
    target = data_dir / "Tweets.txt"
    if not target.exists():
        print("Downloading ASTD (tweets) ...")
        urllib.request.urlretrieve(config.ASTD_URL, target)
    texts, labels = [], []
    for line in target.read_text(encoding="utf-8").splitlines():
        if "\t" not in line:
            continue
        text, tag = line.rsplit("\t", 1)
        tag = tag.strip()
        if tag == "NEG":
            label = 0
        elif tag == "POS":
            label = 2 if task == "3class" else 1
        elif tag in ("NEUTRAL", "OBJ") and task == "3class":
            label = 1
        else:
            continue                            # 2class: neutral/objective tweets are left out
        texts.append(text)
        labels.append(label)
    return texts, labels


# ---------------------------------------------------------------- combine
def _split(texts, labels, seed):
    from sklearn.model_selection import train_test_split
    return train_test_split(texts, labels, test_size=config.EXTRA_TEST_FRACTION,
                            stratify=labels, random_state=seed)


def _cap_per_class(texts, labels, cap, seed):
    rng = random.Random(seed)
    by_class = {}
    for t, y in zip(texts, labels):
        by_class.setdefault(y, []).append(t)
    out_t, out_y = [], []
    for y, ts in by_class.items():
        for t in (rng.sample(ts, cap) if len(ts) > cap else ts):
            out_t.append(t)
            out_y.append(y)
    return out_t, out_y


def _allocate(available, n):
    """Share n examples among sources as evenly as their sizes allow."""
    alloc, remaining = {}, n
    order = sorted(available, key=available.get)
    for i, src in enumerate(order):
        alloc[src] = min(available[src], remaining // (len(order) - i))
        remaining -= alloc[src]
    for src in reversed(order):                 # hand out any rounding leftovers
        extra = min(remaining, available[src] - alloc[src])
        alloc[src] += extra
        remaining -= extra
    return alloc


def _balance_multi(items, seed):
    """items = [(text, label, source)]. Same count per class, spread evenly over sources."""
    rng = random.Random(seed)
    groups = {}
    for item in items:
        groups.setdefault(item[1], {}).setdefault(item[2], []).append(item)
    n = min(sum(len(v) for v in by_src.values()) for by_src in groups.values())
    kept = []
    for by_src in groups.values():
        alloc = _allocate({s: len(v) for s, v in by_src.items()}, n)
        for src, k in alloc.items():
            kept += rng.sample(by_src[src], k)
    rng.shuffle(kept)
    return kept


def load_dataset(task=config.TASK, split=config.SPLIT, datasets=config.DATASETS):
    """Return train_texts, train_labels, train_sources, test_texts, test_labels, test_sources."""
    if tuple(datasets) == ("labr",):
        tr_x, tr_y, te_x, te_y = load_labr(task, split)
        return tr_x, tr_y, ["labr"] * len(tr_x), te_x, te_y, ["labr"] * len(te_x)

    train, test = [], []
    if "labr" in datasets:                      # all LABR reviews; balancing happens below
        tr_x, tr_y, te_x, te_y = load_labr(task, "unbalanced")
        train += [(t, y, "labr") for t, y in zip(tr_x, tr_y)]
        test += [(t, y, "labr") for t, y in zip(te_x, te_y)]
    if "hard" in datasets:
        tr_x, te_x, tr_y, te_y = _split(*load_hard(task), seed=config.SEED)
        tr_x, tr_y = _cap_per_class(tr_x, tr_y, config.HARD_MAX_PER_CLASS[0], config.SEED)
        te_x, te_y = _cap_per_class(te_x, te_y, config.HARD_MAX_PER_CLASS[1], config.SEED)
        train += [(t, y, "hard") for t, y in zip(tr_x, tr_y)]
        test += [(t, y, "hard") for t, y in zip(te_x, te_y)]
    if "astd" in datasets:
        tr_x, te_x, tr_y, te_y = _split(*load_astd(task), seed=config.SEED)
        train += [(t, y, "astd") for t, y in zip(tr_x, tr_y)]
        test += [(t, y, "astd") for t, y in zip(te_x, te_y)]

    # The same short text can appear many times (e.g. "ممتاز" or a retweet). Drop test items
    # whose exact text is also in training, so the test measures sentences the model never saw.
    seen = {t.strip() for t, _, _ in train}
    test = [item for item in test if item[0].strip() not in seen]

    if split == "balanced":
        train, test = _balance_multi(train, config.SEED), _balance_multi(test, config.SEED)
    else:
        random.Random(config.SEED).shuffle(train)
    unzip = lambda items: ([i[0] for i in items], [i[1] for i in items], [i[2] for i in items])
    return (*unzip(train), *unzip(test))


if __name__ == "__main__":
    from collections import Counter
    tr_x, tr_y, tr_s, te_x, te_y, te_s = load_dataset()
    print(f"datasets: {', '.join(config.DATASETS)} | task {config.TASK} | split {config.SPLIT}")
    for name, y, src in (("train", tr_y, tr_s), ("test", te_y, te_s)):
        counts = Counter(y)
        print(f"{name}: {len(y)} -",
              ", ".join(f"{config.CLASS_NAMES[c]} {counts[c]}" for c in range(config.NUM_CLASSES)),
              "| by source:", dict(Counter(src)))
    print("example:", config.CLASS_NAMES[tr_y[0]], f"({tr_s[0]}) |", tr_x[0][:120])
