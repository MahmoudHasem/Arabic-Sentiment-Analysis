"""
config.py - every setting of the project in one place.

Change values here instead of editing the other files.
"""
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")   # hide TensorFlow's startup info messages

# ---------------------------------------------------------------- folders
ROOT = Path(__file__).resolve().parent
DATA_DIR = ROOT / "data" / "labr"        # LABR files are downloaded here
EMB_DIR = ROOT / "embeddings"            # put the unzipped AraVec files here

# ---------------------------------------------------------------- dataset
LABR_URL = "https://raw.githubusercontent.com/mohamedadaly/LABR/master/data/"

# TASK = "3class": negative (1-2 stars) / neutral (3 stars) / positive (4-5 stars)
# TASK = "2class": negative (1-2 stars) / positive (4-5 stars), 3-star reviews left out
TASK = "3class"

# SPLIT = "balanced": every class the same size (recommended)
#     3class -> 19,602 train / 5,070 test reviews, one third per class
#     2class -> 13,160 train / 3,288 test reviews, half per class
# SPLIT = "unbalanced": all available reviews, but most are positive
#     3class -> 50,606 train, about 68% positive / 19% neutral / 13% negative
#     2class -> 40,845 train, about 84% positive
#     (class weights are applied automatically; judge the models by macro-F1)
SPLIT = "balanced"
VAL_FRACTION = 0.10          # part of the training set held out to watch for overfitting

CLASS_NAMES = (["negative", "neutral", "positive"] if TASK == "3class"
               else ["negative", "positive"])
NUM_CLASSES = len(CLASS_NAMES)

# Which datasets to train on. More domains = works on more kinds of Arabic sentences.
#   "labr" - book reviews (Goodreads)              negative / neutral / positive
#   "hard" - hotel reviews (Booking.com)           negative / positive
#   "astd" - tweets (news, politics, daily life)   negative / neutral / positive
#            (ASTD's "objective" tweets, i.e. factual statements, count as neutral)
# DATASETS = ("labr",) trains on book reviews only, as in the original project idea.
DATASETS = ("labr",)
HARD_URL = "https://raw.githubusercontent.com/elnagara/HARD-Arabic-Dataset/master/data/balanced-reviews.zip"
ASTD_URL = "https://raw.githubusercontent.com/mahmoudnabil/ASTD/master/data/Tweets.txt"
HARD_MAX_PER_CLASS = (10_000, 2_500)   # (train, test) cap so hotels don't drown out the rest
EXTRA_TEST_FRACTION = 0.20             # HARD and ASTD have no official test split

# Each setting gets its own folders, e.g. artifacts/3class_balanced_multidomain/,
# so switching settings never mixes their data or results.
# ---------------------------------------------------------------- negation ("غير جيد", "ليس سيئاً")
# USE_NEGATION = True:
#   - every word that comes after a negation word (غير، ليس، لا، لم، لن، مش ...) gets a
#     "negated" flag, which the network receives next to the word's meaning
#   - about 1,250 short example sentences with negation are added to the training data
#     (training only - the LABR test set is unchanged)
# USE_NEGATION = False gives the original model, for a before/after comparison.
USE_NEGATION = True
NEGATION_SCOPE = 3                     # how many words after the negation word are flagged
NEGATED_NEGATIVE_LABEL = "positive"    # label for "not bad" sentences ("neutral" is also defensible)

SETTING = (f"{TASK}_{SPLIT}" + ("" if tuple(DATASETS) == ("labr",) else "_multidomain")
           + ("_negation" if USE_NEGATION else ""))
ARTIFACTS_DIR = ROOT / "artifacts" / SETTING   # vocabulary, encoded dataset, embedding matrix
RESULTS_DIR = ROOT / "results" / SETTING       # one sub-folder per training run

# ---------------------------------------------------------------- text -> numbers
MAX_LEN = 200                # words kept per review (about 95% of LABR reviews fit fully)
MIN_WORD_COUNT = 2           # words seen less often than this in training become "unknown"
MAX_VOCAB = 50_000           # cap on vocabulary size

# ---------------------------------------------------------------- AraVec embeddings
# Unzip full_uni_sg_100_twitter.zip into the embeddings/ folder (use 7z, see README).
# (The 300-dimension zip on the AraVec server is damaged: its word-vector file won't unpack.)
# If this exact file is missing, the code searches embeddings/ for any *.mdl file.
ARAVEC_MODEL = EMB_DIR / "full_uni_sg_100_twitter.mdl"
EMBEDDING_DIM = 100          # must match the AraVec file you downloaded (100 or 300)

# ---------------------------------------------------------------- training
BATCH_SIZE = 64
EPOCHS = 20                  # upper limit - early stopping usually stops sooner
LEARNING_RATE = 1e-3
PATIENCE = 3                 # stop after this many epochs without validation improvement
SEED = 42

# ---------------------------------------------------------------- model sizes
RNN_UNITS = 128              # LSTM / GRU hidden size
CNN_FILTERS = 100            # filters per kernel size
CNN_KERNEL_SIZES = (3, 4, 5) # the CNN looks at 3-, 4- and 5-word windows
DENSE_UNITS = 64
DROPOUT = 0.4
EMBED_DROPOUT = 0.25

MODELS = ("lstm", "gru", "cnn")
EMBEDDING_MODES = ("random", "frozen", "finetune")
