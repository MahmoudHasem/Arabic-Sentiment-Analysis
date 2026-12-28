# Arabic Sentiment Analysis of Book Reviews

**LSTM vs GRU vs 1D CNN, with AraVec word embeddings and negation handling**

A neural network that reads an Arabic book review and classifies it as **negative**, **neutral** or
**positive**. Three architectures are designed, trained from scratch and compared, together with an
experiment on pretrained Arabic word embeddings (AraVec) and a module that teaches the models how
negation works ("كتاب غير جيد" = not good).

*Neural Networks course project by **Mahmoud Hasem** and **Tamer Mohamed**. Instructor: Ahmed Goudah.*

---

## Highlights

- **Three architectures** on the same pipeline: LSTM, GRU and a multi-kernel 1D CNN.
- **Transfer-learning experiment:** each model is trained with random, frozen and fine-tuned AraVec embeddings (9 runs).
- **Arabic-specific preprocessing:** diacritics removal, letter normalization (أ إ آ → ا, ة → ه, ى → ي), elongation removal.
- **Negation handling:** words after غير، ليس، لا، لم، لن، مش ... are flagged, and the network learns that a negated word counts the other way.
- **Live demo** in the browser (Gradio), showing each model's prediction and probabilities.

## Example

```
Input:  رواية رائعة جدا وأنصح بقراءتها

| Model         | Prediction | P(negative) | P(neutral) | P(positive) |
|---------------|------------|-------------|------------|-------------|
| gru_frozen    | positive   | 0.01        | 0.08       | 0.91        |
```
*(Illustrative output format.)*

---

## Results

Measured on **5,070 LABR test reviews** the models never saw during training (3 balanced classes, so
random guessing scores 0.33). These results are from version 1, before negation handling was added.

**Macro-F1 by architecture and embedding type**

| | Random embeddings | AraVec frozen | AraVec fine-tuned |
|---|---|---|---|
| **LSTM** | 0.523 | 0.575 | 0.576 |
| **GRU** | 0.493 | **0.582** | 0.558 |
| **1D CNN** | 0.580 | 0.581 | 0.560 |

**Best model:** GRU with frozen AraVec: **58.7% accuracy**, 0.582 macro-F1, only 96,771 trainable weights.

**Findings**
1. **Embeddings matter more than architecture.** With AraVec, all three networks reach about 58%, and the top five runs are within 0.7 points of each other.
2. **AraVec strongly helps the recurrent models** (GRU +8.9 points, LSTM +5.2) but not the CNN, which learns short phrase patterns well from the data alone.
3. **Frozen beats fine-tuned.** Training the 4.9 M embedding weights on 17,600 reviews overfits within 4–8 epochs. With frozen vectors, the models train only about 100 K weights and keep improving for 17–20 epochs.
4. **Neutral is the hardest class.** The F1 score is 0.65 for negative and positive but 0.44 for neutral, partly because 3-star reviews are mixed or inconsistently rated. Negative and positive are rarely confused with each other.

Running version 2 also prints a **negation test** score (see [Negation handling](#negation-handling)).

---

## How it works

```
Arabic review
   │  clean: remove diacritics, unify letter forms, shorten elongated letters
   ▼
words  ──►  word IDs (48,878-word vocabulary)  +  negation flags (1 = word is negated)
   │  cut or pad to 200 words
   ▼
Embedding (100-d AraVec)  ──►  [ meaning | meaning × negation flag | flag ]
   ▼
LSTM (128)  |  GRU (128)  |  1D CNN (100 filters × 3, 4, 5-word windows + max pooling)
   ▼
Dense (64, ReLU) + Dropout  ──►  Softmax (3 classes: negative / neutral / positive)
```

**Training:** Adam (learning rate 0.001, halved on plateau), sparse categorical cross-entropy, batch
size 64, up to 20 epochs with early stopping on validation loss (patience 3), dropout 0.4 and spatial
dropout 0.25.

---

## Negation handling

The first version judged reviews mostly by their words, so "كتاب غير جيد" (not good) came out
positive and "كتاب غير سيء" (not bad) came out negative. LABR contains many negation words, but
sentences like these are rare. Version 2 adds:

1. **Negation flags** (`preprocess.py`). Up to 3 meaningful words after a negation word are flagged.
   The scope stops at punctuation and at لكن / بل. It skips filler words (على، أي، شيء، يكن ...), and
   it ignores phrases that are not real negations, such as "لا شك" and "لا بأس".
2. **Negation-aware input** (`models.py`). A negated word's meaning is routed into a separate part of
   the input, so the network learns it counts the opposite way. Because similar words have similar
   AraVec vectors, this extends to negated words never seen in training.
3. **Example sentences** (`augment.py`). About 1,250 short sentences such as "الرواية ليست مملة" →
   positive and "لم يعجبني الكتاب" → negative are added to the **training data only**.
4. **A separate negation test.** 672 sentences built with adjectives that never appear in the example
   sentences (ممتاز، مدهش، رديء، مزعج ...), to check that the model learned how negation works rather
   than memorising the examples.

Set `USE_NEGATION = False` in `config.py` to train the original model for a before/after comparison.

---

## Project structure

```
config.py       all settings (data, sizes, training, negation)
preprocess.py   Arabic normalization, negation flags, vocabulary
data.py         downloads and reads LABR
augment.py      negation example sentences and the negation test
embeddings.py   loads AraVec and builds the embedding matrix
prepare.py      STEP 1: data -> artifacts/
models.py       the three untrained networks (python models.py prints them)
train.py        STEP 2: train and evaluate one model
run_all.py      STEP 2 (all): 3 models x 3 embedding modes
compare.py      STEP 3: comparison table and charts
demo.py         STEP 4: live demo (web page or terminal)
```

---

## Getting started

### Google Colab (recommended, free GPU)

Choose **Runtime → Change runtime type → T4 GPU**, then run these cells one at a time.

```python
# 1. Get the code (replace YOUR-USERNAME with the GitHub account that hosts this repository)
!git clone https://github.com/YOUR-USERNAME/arabic-sentiment-analysis.git /content/arabic_sentiment
%cd /content/arabic_sentiment
!pip install -q gensim gradio
```

```python
# 2. Download AraVec (Twitter, skip-gram, 100-d). Unzip with 7z: plain unzip fails on this file.
!mkdir -p embeddings
%cd embeddings
!wget -q --show-progress https://bakrianoo.ewr1.vultrobjects.com/aravec/full_uni_sg_100_twitter.zip
!apt-get -qq install -y p7zip-full > /dev/null
!7z x -y full_uni_sg_100_twitter.zip
%cd /content/arabic_sentiment
```

```python
# 3. Prepare the data (downloads LABR automatically)
!python prepare.py
```

```python
# 4. Train all 9 models and build the comparison (about 10 to 15 minutes on a T4)
!python run_all.py
```

```python
# 5. Download the results (trained models, metrics, charts)
!zip -r -q my_results.zip results artifacts
from google.colab import files
files.download("/content/arabic_sentiment/my_results.zip")
```

```python
# 6. Live demo - open the link ending in .gradio.live
!python demo.py --share
```

To run the demo later without retraining, put the code and `my_results.zip` in Colab, run
`!unzip -q -o my_results.zip` inside the project folder, then `!python demo.py --share`.

### Your own computer

```bash
git clone https://github.com/YOUR-USERNAME/arabic-sentiment-analysis.git
cd arabic-sentiment-analysis
python -m venv venv && source venv/bin/activate      # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

Download `full_uni_sg_100_twitter.zip` from the [AraVec repository](https://github.com/bakrianoo/aravec)
and unzip it into `embeddings/`, keeping the `.mdl` file together with its `.npy` files. Then:

```bash
python prepare.py
python run_all.py          # or one run: python train.py --model gru --emb frozen
python compare.py
python demo.py             # opens http://127.0.0.1:7860
```

Training on a CPU works but is slow: roughly 1 minute per epoch per model.

---

## Configuration

Everything is set in `config.py`:

| Setting | Default | Meaning |
|---|---|---|
| `TASK` | `"3class"` | `"3class"` (negative / neutral / positive) or `"2class"` (negative / positive) |
| `SPLIT` | `"balanced"` | `"balanced"` (equal classes) or `"unbalanced"` (all reviews, mostly positive) |
| `USE_NEGATION` | `True` | negation flags + example sentences |
| `NEGATED_NEGATIVE_LABEL` | `"positive"` | what "not bad" means: `"positive"` or `"neutral"` |
| `MAX_LEN` | `200` | words kept per review (95% of reviews fit fully) |
| `EMBEDDING_DIM` | `100` | must match the AraVec file |
| `RNN_UNITS`, `CNN_FILTERS`, `DROPOUT`, `LEARNING_RATE`, `BATCH_SIZE`, `EPOCHS` | | model and training sizes |

Each setting combination writes to its own `artifacts/<setting>/` and `results/<setting>/` folders.

---

## Data

**[LABR](https://github.com/mohamedadaly/LABR)** has about 63,000 Arabic book reviews from Goodreads,
rated 1 to 5 stars. Labels are mapped as **1–2 stars → negative, 3 → neutral, 4–5 → positive**. A
balanced 3-class split is built from LABR's own train/test split: 17,641 training, 1,961 validation
and 5,070 test reviews, one third per class. The vocabulary is built from training reviews only, and
the test set is used once, at the end.

**[AraVec](https://github.com/bakrianoo/aravec)** provides the word vectors: the Twitter skip-gram
model with 100 dimensions, which covers about 97% of the vocabulary. (The 300-dimension archive on
the AraVec server is damaged, so the 100-d model is used.)

Neither the dataset nor the embeddings are stored in this repository: `prepare.py` downloads LABR,
and AraVec is downloaded as shown above.

---

## Limitations and future work

- Neutral (3-star) reviews remain the weakest class, partly because of noisy labels.
- Sarcasm ("إذا كانت هذه من أفضل الروايات فأنا من أسوأ القراء") and negation of verbs not covered by
  the examples ("لم أكره") can still be misclassified.
- Next steps: bidirectional layers and attention, 300-dimension vectors, more data and domains, and a
  comparison with an Arabic BERT model.

---

## References

- Mohamed Aly and Amir Atiya. *LABR: A Large Scale Arabic Book Reviews Dataset.* ACL 2013.
- Abu Bakr Soliman, Kareem Eisa and Samhaa R. El-Beltagy. *AraVec: A set of Arabic Word Embedding Models for use in Arabic NLP.* ACLing 2017.

## Authors

**Mahmoud Hasem** and **Tamer Mohamed**. Neural Networks course project, December 2026.
