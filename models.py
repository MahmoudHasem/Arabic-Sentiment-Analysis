"""
models.py - the three UNTRAINED networks: LSTM, GRU and 1D CNN.

All three share the same front and back:
    word ids + negation flags -> Embedding (+ negation) -> [ LSTM | GRU | 1D CNN ] -> Dense -> Dropout -> softmax
The softmax output has one number per class (negative, neutral, positive).
Each is between 0 and 1 and together they add up to 1, e.g. [0.05, 0.15, 0.80].
The class with the highest number is the prediction.

Embedding modes (the transfer-learning experiment):
    "random"   embedding table starts random and is learned from LABR only
    "frozen"   embedding table = AraVec vectors, NOT updated during training
    "finetune" embedding table starts as AraVec vectors and IS updated during training

Every other weight (LSTM/GRU/CNN and Dense layers) always starts random and is
trained by you - nothing pretrained except the optional AraVec word vectors.

    python models.py      # prints the architecture and parameter count of each untrained model
"""
import warnings

import keras
from keras import layers

import config

# Keras 3 prints a misleading warning that LSTM/GRU "do not support masking".
# They DO use the mask (padding is skipped); they just don't pass it on to the next layer,
# which is fine because they return one vector per review. So we hide that one warning.
warnings.filterwarnings("ignore", message=r".*was passed an input with a mask attached to it.*")


def _inputs_and_embedding(vocab_size, emb_mode):
    ids = keras.Input(shape=(config.MAX_LEN,), dtype="int32", name="word_ids")
    # 1 for each word that comes after a negation word (غير، ليس، لا، لم ...), else 0
    neg = keras.Input(shape=(config.MAX_LEN,), dtype="float32", name="negation_flags")
    embedding = layers.Embedding(
        input_dim=vocab_size, output_dim=config.EMBEDDING_DIM,
        trainable=(emb_mode != "frozen"),
        name="embedding")
    x = embedding(ids)
    # SpatialDropout drops whole word-vector channels - regularizes the embedding
    x = layers.SpatialDropout1D(config.EMBED_DROPOUT, name="embedding_dropout")(x)

    # Negation: each word is given to the network as three parts
    #   [ word meaning | word meaning x flag | flag ]
    # For "جيد" the middle part is zeros; for "غير جيد" the meaning of "جيد" is copied
    # into the middle part instead. The network learns that meaning arriving in the
    # middle part counts the opposite way - and because similar words have similar
    # vectors, this also works for negated words it never saw in training.
    flag_per_dim = layers.Permute((2, 1), name="flag_per_dimension")(
        layers.RepeatVector(config.EMBEDDING_DIM, name="repeat_flag")(neg))
    negated = layers.Multiply(name="negated_meaning")([x, flag_per_dim])
    flag = layers.Reshape((config.MAX_LEN, 1), name="flag")(neg)
    x = layers.Concatenate(name="word_and_negation")([x, negated, flag])
    # Padding mask (True = real word, False = padding). It is given to the LSTM/GRU directly
    # because Keras loses the automatic mask when layers are joined as above.
    mask = keras.ops.not_equal(ids, 0)
    return [ids, neg], x, mask


def _classifier_head(x):
    x = layers.Dropout(config.DROPOUT, name="dropout_1")(x)
    x = layers.Dense(config.DENSE_UNITS, activation="relu", name="dense")(x)
    x = layers.Dropout(config.DROPOUT, name="dropout_2")(x)
    return layers.Dense(config.NUM_CLASSES, activation="softmax", name="class_probabilities")(x)


def build_lstm(vocab_size, emb_mode="random"):
    inputs, x, mask = _inputs_and_embedding(vocab_size, emb_mode)
    # Reads the review word by word; its cell state carries information across the sequence.
    # Returns the final hidden state = a 128-number summary of the whole review.
    x = layers.LSTM(config.RNN_UNITS, name="lstm")(x, mask=mask)    # mask: skip the padding
    return keras.Model(inputs, _classifier_head(x), name=f"LSTM_{emb_mode}")


def build_gru(vocab_size, emb_mode="random"):
    inputs, x, mask = _inputs_and_embedding(vocab_size, emb_mode)
    # Same idea as LSTM with 2 gates instead of 3 and no separate cell state -> fewer parameters.
    x = layers.GRU(config.RNN_UNITS, name="gru")(x, mask=mask)
    return keras.Model(inputs, _classifier_head(x), name=f"GRU_{emb_mode}")


def build_cnn(vocab_size, emb_mode="random"):
    inputs, x, _ = _inputs_and_embedding(vocab_size, emb_mode)   # the CNN uses max pooling, no mask
    # Parallel convolutions slide over 3-, 4- and 5-word windows (like detecting key phrases).
    # Global max pooling keeps the strongest match of each filter anywhere in the review.
    branches = []
    for k in config.CNN_KERNEL_SIZES:
        b = layers.Conv1D(config.CNN_FILTERS, k, activation="relu", name=f"conv_{k}words")(x)
        b = layers.GlobalMaxPooling1D(name=f"maxpool_{k}words")(b)
        branches.append(b)
    x = layers.Concatenate(name="concat")(branches)
    return keras.Model(inputs, _classifier_head(x), name=f"CNN1D_{emb_mode}")


BUILDERS = {"lstm": build_lstm, "gru": build_gru, "cnn": build_cnn}


def build_model(name, vocab_size, emb_mode="random", embedding_matrix=None):
    """Create a fresh, untrained, compiled model."""
    if emb_mode in ("frozen", "finetune") and embedding_matrix is None:
        raise ValueError(f"Embedding mode '{emb_mode}' needs the AraVec matrix - run prepare.py "
                         "with an AraVec model in embeddings/ first.")
    model = BUILDERS[name](vocab_size, emb_mode)
    if embedding_matrix is not None and emb_mode != "random":
        model.get_layer("embedding").set_weights([embedding_matrix])
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate=config.LEARNING_RATE),
        # standard loss for choosing one class out of several; labels are 0, 1, 2
        loss="sparse_categorical_crossentropy",
        metrics=["accuracy"])
    return model


if __name__ == "__main__":
    import json
    vocab_file = config.ARTIFACTS_DIR / "vocab.json"
    vocab_size = len(json.load(open(vocab_file, encoding="utf-8"))) if vocab_file.exists() else 30_000
    print(f"(vocabulary size used for this printout: {vocab_size})\n")
    for name in config.MODELS:
        m = build_model(name, vocab_size, "random")
        m.summary()
        print()
