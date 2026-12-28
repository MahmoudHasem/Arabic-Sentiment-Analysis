"""
augment.py - short example sentences that teach the models how negation works.

LABR has many negation words (لم يكن، لا أدري ...), but very few sentences like
"الكتاب غير جيد" or "الرواية ليست سيئة". So a model learns "جيد = positive" and
"سيء = negative" and ignores the "غير" in front. These templates add such sentences:

    affirmative:  "الكتاب جيد"        -> positive      "الكتاب ممل"       -> negative
    negated:      "الكتاب غير جيد"    -> negative      "الكتاب غير ممل"   -> positive
    neutral:      "الكتاب عادي"       -> neutral

Two separate word lists are used:
    TRAIN adjectives  -> sentences added to the training data
    TEST adjectives   -> a separate "negation test" the models never train on.
                         Scoring well here means the model learned how negation works,
                         not just memorised the training sentences.
"""
import random

import config

# (masculine, masculine after ليس/لم يكن, feminine)
TRAIN_POSITIVE = [("جيد", "جيدا", "جيدة"), ("رائع", "رائعا", "رائعة"), ("ممتع", "ممتعا", "ممتعة"),
                  ("جميل", "جميلا", "جميلة"), ("مفيد", "مفيدا", "مفيدة"), ("مشوق", "مشوقا", "مشوقة")]
TRAIN_NEGATIVE = [("سيء", "سيئا", "سيئة"), ("سيئ", "سيئا", "سيئة"), ("ممل", "مملا", "مملة"),
                  ("ضعيف", "ضعيفا", "ضعيفة"), ("سخيف", "سخيفا", "سخيفة"), ("تافه", "تافها", "تافهة")]
TEST_POSITIVE = [("ممتاز", "ممتازا", "ممتازة"), ("مدهش", "مدهشا", "مدهشة"),
                 ("مميز", "مميزا", "مميزة"), ("عظيم", "عظيما", "عظيمة")]
TEST_NEGATIVE = [("رديء", "رديئا", "رديئة"), ("مزعج", "مزعجا", "مزعجة"),
                 ("سطحي", "سطحيا", "سطحية"), ("مكرر", "مكررا", "مكررة")]

NOUNS_M = ["كتاب", "الكتاب", "هذا الكتاب", "الأسلوب", "العمل", "الكاتب"]
NOUNS_F = ["رواية", "الرواية", "هذه الرواية", "القصة", "النهاية", "الترجمة"]

# {n} = noun, {a} = adjective form. Each entry: (masculine template, feminine template, negated?)
ADJ_TEMPLATES = [
    ("{n} {m}", "{n} {f}", False),
    ("{n} {m} جدا", "{n} {f} جدا", False),
    ("{n} كان {acc}", "{n} كانت {f}", False),
    ("{n} غير {m}", "{n} غير {f}", True),
    ("{n} ليس {acc}", "{n} ليست {f}", True),
    ("{n} لم يكن {acc}", "{n} لم تكن {f}", True),
    ("{n} مش {m}", "{n} مش {f}", True),
]
# Verb phrases about the book: (affirmative, negated), the affirmative being positive
VERB_TEMPLATES = [("أعجبني {n}", "لم يعجبني {n}", "أعجبتني {n}", "لم تعجبني {n}"),
                  ("استمتعت ب{n}", "لم أستمتع ب{n}", "استمتعت ب{n}", "لم أستمتع ب{n}"),
                  ("أنصح ب{n}", "لا أنصح ب{n}", "أنصح ب{n}", "لا أنصح ب{n}")]
# Negative verb phrases: (affirmative masc, negated masc, affirmative fem, negated fem).
# Affirmative is negative, negated is positive: "لم يخيب ظني" = it did not disappoint me.
NEGATIVE_VERB_TEMPLATES = [("{n} خيب ظني", "{n} لم يخيب ظني", "{n} خيبت ظني", "{n} لم تخيب ظني"),
                           ("شعرت بالملل من {n}", "لم أشعر بالملل من {n}", "شعرت بالملل من {n}", "لم أشعر بالملل من {n}"),
                           ("ندمت على قراءة {n}", "لم أندم على قراءة {n}", "ندمت على قراءة {n}", "لم أندم على قراءة {n}"),
                           ("أضعت وقتي في {n}", "لم أضيع وقتي في {n}", "أضعت وقتي في {n}", "لم أضيع وقتي في {n}")]
NEUTRAL_M = ["{n} عادي", "{n} متوسط", "{n} مقبول", "{n} لا بأس به", "{n} كان عاديا", "{n} عادي جدا"]
NEUTRAL_F = ["{n} عادية", "{n} متوسطة", "{n} مقبولة", "{n} لا بأس بها", "{n} كانت عادية", "{n} عادية جدا"]

# The sentences from the demo that started this - checked after every training run.
SANITY = [("كتاب غير سىء", "positive"), ("كتاب غير جيد", "negative"),
          ("الرواية ليست ممتعة", "negative"), ("الرواية ليست مملة", "positive"),
          ("لم يعجبني الكتاب", "negative"), ("لا شك انه كتاب رائع", "positive")]


def _label(polarity, negated):
    """polarity: 'positive' or 'negative' (of the adjective). Returns the class index."""
    if not negated:
        name = polarity
    elif polarity == "positive":
        name = "negative"                               # "غير جيد" -> negative
    else:
        name = config.NEGATED_NEGATIVE_LABEL            # "غير سيء" -> positive (default)
    if config.TASK == "2class" and name == "neutral":
        return None
    return config.CLASS_NAMES.index(name)


def _adjective_sentences(positive, negative):
    out = []
    for polarity, adjectives in (("positive", positive), ("negative", negative)):
        for m, acc, f in adjectives:
            for t_m, t_f, negated in ADJ_TEMPLATES:
                y = _label(polarity, negated)
                if y is None:
                    continue
                out += [(t_m.format(n=n, m=m, acc=acc), y) for n in NOUNS_M]
                out += [(t_f.format(n=n, f=f), y) for n in NOUNS_F]
    return out


def training_sentences():
    """About 1,250 sentences that go into the training data only."""
    out = _adjective_sentences(TRAIN_POSITIVE, TRAIN_NEGATIVE)
    pos, neg = _label("positive", False), _label("positive", True)
    for aff_m, neg_m, aff_f, neg_f in VERB_TEMPLATES:
        for n in NOUNS_M:
            out += [(aff_m.format(n=n), pos), (neg_m.format(n=n), neg)]
        for n in NOUNS_F:
            out += [(aff_f.format(n=n), pos), (neg_f.format(n=n), neg)]
    not_bad = _label("negative", True)                  # "لم يخيب ظني" -> positive (default)
    for aff_m, neg_m, aff_f, neg_f in NEGATIVE_VERB_TEMPLATES:
        for n in NOUNS_M:
            out += [(aff_m.format(n=n), neg), (neg_m.format(n=n), not_bad)]
        for n in NOUNS_F:
            out += [(aff_f.format(n=n), neg), (neg_f.format(n=n), not_bad)]
    if config.TASK == "3class":
        neutral = config.CLASS_NAMES.index("neutral")
        out += [(t.format(n=n), neutral) for t in NEUTRAL_M for n in NOUNS_M]
        out += [(t.format(n=n), neutral) for t in NEUTRAL_F for n in NOUNS_F]
    random.Random(config.SEED).shuffle(out)
    return [t for t, _ in out], [y for _, y in out]


def negation_test_sentences():
    """Sentences with adjectives the models never see in the added training sentences."""
    out = _adjective_sentences(TEST_POSITIVE, TEST_NEGATIVE)
    negated = [any(w in t.split() for w in ("غير", "ليس", "ليست", "لم", "مش")) for t, _ in out]
    return [t for t, _ in out], [y for _, y in out], negated


if __name__ == "__main__":
    tr_x, tr_y = training_sentences()
    te_x, te_y, te_neg = negation_test_sentences()
    print(f"training sentences: {len(tr_x)}  |  negation test sentences: {len(te_x)} "
          f"({sum(te_neg)} with negation)")
    for t, y in list(zip(tr_x, tr_y))[:8]:
        print(f"  {config.CLASS_NAMES[y]:8} {t}")
