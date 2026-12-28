"""
preprocess.py - turns raw Arabic text into lists of integers a network can read.

Pipeline for one review:
    raw text -> normalize_arabic() -> tokenize() -> Vocabulary.encode() -> [12, 845, 3, 0, 0 ...]

The normalization copies the cleaning AraVec used when it was trained, so that
our words are spelled the same way as the words inside AraVec. Otherwise
"أحببت" and "احببت" would be two different words and many would get no vector.
"""
import json
import re
from collections import Counter

import numpy as np

PAD_ID = 0   # used to fill short reviews up to MAX_LEN
OOV_ID = 1   # "out of vocabulary": any word we have no id for

# ---------------------------------------------------------------- normalization
_TASHKEEL = re.compile(r"[\u0617-\u061A\u064B-\u0652]")      # diacritics (harakat)
_REPEATS = re.compile(r"(.)\1+")                               # "جمييييل" -> "جمييل"
# Same search/replace table as AraVec's clean_str()
_SEARCH = ["أ", "إ", "آ", "ة", "_", "-", "/", ".", "،", " و ", " يا ", '"', "ـ", "'", "ى",
           "\\", "\n", "\t", "&quot;", "?", "؟", "!"]
_REPLACE = ["ا", "ا", "ا", "ه", " ", " ", "", "", "", " و", " يا", "", "", "", "ي",
            "", " ", " ", " ", " ? ", " ؟ ", " ! "]
# Extra step (not in AraVec): anything that is not an Arabic letter, Latin letter,
# digit or ? ! ؟ becomes a space, so brackets, colons, emojis etc. don't stick to words.
_KEEP = re.compile(r"[^\u0621-\u063A\u0641-\u064A\u0660-\u0669a-z0-9?!؟]+")


def normalize_arabic(text: str) -> str:
    """Clean one review the same way AraVec cleaned its training text."""
    text = _TASHKEEL.sub("", text)
    text = _REPEATS.sub(r"\1\1", text)
    text = text.replace("وو", "و").replace("يي", "ي").replace("اا", "ا")
    for s, r in zip(_SEARCH, _REPLACE):
        text = text.replace(s, r)
    text = _KEEP.sub(" ", text.lower())
    return " ".join(text.split())


# ---------------------------------------------------------------- negation
# Negation words, written the way normalize_arabic() writes them (أ -> ا, ة -> ه, ى -> ي).
# "ما" is left out on purpose: "ما أجمل" means "how beautiful", not a negation.
NEGATORS = {
    "لا", "لم", "لن", "ليس", "ليست", "لست", "لسنا", "ليسوا", "غير", "مش", "مو", "مب",
    "بدون", "بلا", "دون", "عدم", "ولا", "فلا", "ولم", "ولن", "وليس", "وليست", "وغير",
}
# Phrases that look negative but aren't, e.g. "لا شك انه رائع" (no doubt it's great),
# "لا بأس به" (it's fine), "لا أنكر" (I don't deny), "غير أن" (except that).
NOT_A_NEGATION_BEFORE = {"شك", "ريب", "باس", "بد", "سيما", "انكر", "ان", "انه", "انها"}
# Small words that carry no sentiment. Inside a negation they are skipped: not flagged, and not
# counted in the 3-word scope, so "لم يكن جيدا" and "غير ممتع على الاطلاق" flag the right word.
NEGATION_SKIP = {"يكن", "تكن", "يكون", "تكون", "كان", "كانت", "علي", "الاطلاق", "اطلاقا", "ابدا",
                 "اي", "شيء", "في", "من", "عن", "الي", "حتي", "هذا", "هذه", "ذلك", "تلك", "جدا", "كثيرا",
                 "بشكل", "حقا", "فعلا", "مره", "به", "بها", "له", "لها", "لي", "انا", "هو", "هي"}
# A negation stops at these words: "ليس جيداً لكن ممتع" - "ممتع" is not negated.
SCOPE_STOPS = {"لكن", "ولكن", "بل", "الا", "!", "?", "؟"} | NEGATORS
# Text is split into clauses at punctuation first, so negation never crosses a comma or full stop.
_CLAUSES = re.compile(r"[.,،؛;:\n]+")


def negation_flags(tokens, scope=3):
    """1 for each word inside a negation, 0 otherwise.
    ["الكتاب", "غير", "جيد"] -> [0, 0, 1]"""
    flags = [0] * len(tokens)
    for i, tok in enumerate(tokens):
        if tok not in NEGATORS:
            continue
        if i + 1 < len(tokens) and tokens[i + 1] in NOT_A_NEGATION_BEFORE:
            continue
        counted, j = 0, i + 1
        while j < len(tokens) and counted < scope:
            if tokens[j] in SCOPE_STOPS:
                break
            if tokens[j] not in NEGATION_SKIP:
                flags[j] = 1
                counted += 1
            j += 1
    return flags


def tokenize_with_negation(text: str, scope=3):
    """Split into clauses, normalize, split into words, and flag negated words."""
    tokens, flags = [], []
    for clause in _CLAUSES.split(text):
        words = normalize_arabic(clause).split()
        tokens += words
        flags += negation_flags(words, scope)
    return tokens, flags


def tokenize(text: str) -> list[str]:
    """Normalize, then split on spaces. Each piece is one token (word)."""
    return tokenize_with_negation(text)[0]


# ---------------------------------------------------------------- vocabulary
class Vocabulary:
    """Maps every known word to an integer id. 0 = padding, 1 = unknown word."""

    def __init__(self, word_to_id: dict[str, int]):
        self.word_to_id = word_to_id
        self.id_to_word = {i: w for w, i in word_to_id.items()}

    def __len__(self):
        return len(self.word_to_id)

    @classmethod
    def build(cls, token_lists, min_count=2, max_size=50_000):
        """Count words in the TRAINING reviews only and keep the frequent ones."""
        counts = Counter(tok for tokens in token_lists for tok in tokens)
        word_to_id = {"<pad>": PAD_ID, "<oov>": OOV_ID}
        for word, c in counts.most_common(max_size - 2):
            if c < min_count:
                break
            word_to_id[word] = len(word_to_id)
        return cls(word_to_id)

    def encode(self, tokens, max_len):
        """Words -> fixed-length id array. Long reviews are cut, short ones padded with 0."""
        ids = [self.word_to_id.get(t, OOV_ID) for t in tokens[:max_len]]
        if not ids:
            # A review with no words after cleaning (e.g. only ":|") becomes one unknown word.
            # A completely empty review would crash the LSTM/GRU on a GPU (cuDNN).
            ids = [OOV_ID]
        ids += [PAD_ID] * (max_len - len(ids))
        return np.array(ids, dtype=np.int32)

    @staticmethod
    def encode_flags(flags, max_len):
        """Negation flags -> fixed length, cut and padded exactly like the word IDs."""
        f = list(flags[:max_len]) + [0] * (max_len - min(len(flags), max_len))
        return np.array(f, dtype=np.float32)

    def encode_texts(self, texts, max_len):
        return np.stack([self.encode(tokenize(t), max_len) for t in texts])

    def save(self, path):
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.word_to_id, f, ensure_ascii=False)

    @classmethod
    def load(cls, path):
        with open(path, encoding="utf-8") as f:
            return cls(json.load(f))


if __name__ == "__main__":
    sample = "الرواية جمييييلة جداً، وأنصح بقراءتها!!"
    print("raw       :", sample)
    print("normalized:", normalize_arabic(sample))
    print("tokens    :", tokenize(sample))
    for sample in ("كتاب غير سىء", "الرواية ليست جيدة لكن النهاية ممتعة", "لا شك انه كتاب رائع",
                   "الرواية لم تكن ممتعة على الإطلاق", "لم يزعجني أي شيء في هذه الرواية"):
        toks, flags = tokenize_with_negation(sample)
        print("negation  :", " ".join(f"[{t}]" if f else t for t, f in zip(toks, flags)))
