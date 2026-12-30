"""Train both classifiers, choose by validation macro F1, then evaluate once."""
import argparse
import json
import os
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
os.environ.setdefault("TF_NUM_INTRAOP_THREADS", "2")
os.environ.setdefault("TF_NUM_INTEROP_THREADS", "1")
os.environ.setdefault("CUDA_VISIBLE_DEVICES", "-1")

import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import LabelEncoder
from predict import Predictor

ROOT = Path(__file__).resolve().parent
CSV = ROOT / "data" / "Student_Helpdesk_Tickets.csv"
TEAMS = {"Assessment": "Assessment Team", "Attendance": "Attendance Coordinator",
         "Schedule": "Academic Coordinator", "Technical": "IT Support"}
SEED = 42
MAX_LENGTH = 40
THRESHOLD = 0.60
EPOCHS = 10
EXAMPLES = [
    "Could I get an extension on my assignment? I need two more days.",
    "I was in class yesterday, but my attendance still shows me as absent.",
    "What time does tomorrow’s training session start?",
    "My Jupyter notebook keeps crashing when I run a cell.",
    "I was marked absent and my quiz score is missing.",
]


def load_data():
    df = pd.read_csv(CSV)
    missing = df.isna().sum()
    blanks = df.apply(lambda s: s.str.strip().eq("").sum())
    duplicates = {"rows": int(df.duplicated().sum()),
                  "IDs": int(df.ticket_id.duplicated().sum()),
                  "messages": int(df.message.str.strip().str.casefold().duplicated().sum())}
    print("Missing values", missing.to_dict(), "\nBlank fields", blanks.to_dict())
    print("Duplicates", duplicates)
    counts = pd.crosstab(df.category, df.split, margins=True)
    print(counts[["train", "validation", "test", "All"]])
    if missing.sum() or blanks.sum() or any(duplicates.values()):
        raise ValueError("Resolve missing or duplicate data before fitting.")
    if set(df.category) != set(TEAMS) or set(df.split) != {"train", "validation", "test"}:
        raise ValueError("Unexpected labels or split names.")
    return {name: group.reset_index(drop=True) for name, group in df.groupby("split")}


def fit_baseline(train):
    # Ignore common filler words but keep question words such as 'when' and 'where'.
    stop = "am an and are as at be but by can could do for from has have help i in is it me my of on please the to was with would you".split()
    vectorizer = TfidfVectorizer(token_pattern=r"[a-z0-9]+", stop_words=stop,
                                 sublinear_tf=True, norm="l2")
    classifier = LogisticRegression(C=20.0, max_iter=1000, random_state=SEED)
    return make_pipeline(vectorizer, classifier).fit(train.message, train.category)


def fit_gru(train, val, encoder):
    import tensorflow as tf
    from tensorflow import keras

    keras.utils.set_random_seed(SEED)
    tf.config.experimental.enable_op_determinism()
    vectorize = keras.layers.TextVectorization(
        standardize="lower_and_strip_punctuation", output_mode="int",
        output_sequence_length=MAX_LENGTH)
    vectorize.adapt(tf.constant(train.message.tolist()))

    def tokens(messages):
        return vectorize(tf.constant(list(messages))).numpy()

    network = keras.Sequential([
        keras.Input(shape=(MAX_LENGTH,), dtype="int32"),
        keras.layers.Embedding(vectorize.vocabulary_size(), 48, mask_zero=True),
        keras.layers.GRU(32),
        keras.layers.Dense(4, activation="softmax"),
    ])
    network.compile(optimizer=keras.optimizers.Adam(learning_rate=0.008),
                    loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    history = network.fit(
        tokens(train.message), encoder.transform(train.category),
        validation_data=(tokens(val.message), encoder.transform(val.category)),
        batch_size=16, epochs=EPOCHS, verbose=2)

    def predict(messages):
        return network(tokens(messages), training=False).numpy()

    return predict, network, vectorize.get_vocabulary(), history.history


def score(frame, predict, labels):
    # Derive all measures from the same probability matrix.
    proba = predict(frame.message.tolist())
    guess = labels[proba.argmax(axis=1)]
    metrics = {"accuracy": float(accuracy_score(frame.category, guess)),
               "macro_f1": float(f1_score(frame.category, guess, labels=labels,
                                          average="macro", zero_division=0))}
    return metrics, guess


def export_model(name, baseline, net, vocab, labels):
    """Store the selected model as plain numbers for local inference."""
    state = dict(kind=name, labels=labels.tolist(), teams=TEAMS, threshold=THRESHOLD,
                 examples=EXAMPLES)
    if name == "TF-IDF + Logistic Regression":
        vec, clf = baseline.steps[0][1], baseline.steps[1][1]
        state.update(words=vec.get_feature_names_out().tolist(),
                     idf=vec.idf_.tolist(), coef=clf.coef_.tolist(),
                     intercept=clf.intercept_.tolist())
    else:
        state.update(words=vocab, length=MAX_LENGTH,
                     weights=[w.tolist() for w in net.get_weights()])
    data = json.dumps(state, ensure_ascii=False, separators=(",", ":"))
    (ROOT / "app" / "model.js").write_text("const MODEL = " + data + ";\n", encoding="utf-8")


def check_app(reference):
    """Check that the portable model reproduces the trained model on new queries."""
    app = Predictor()
    demo = []
    for message, expected in zip(EXAMPLES, reference):
        result = app.analyze(message)
        np.testing.assert_allclose(result["probabilities"], expected, atol=1e-6, rtol=1e-6)
        score = max(result["probabilities"])
        print(message, result["category"], round(score, 4), result["route"])
        demo.append(dict(message=message, score=score, **result))
    for blank in ("", "   "):
        try:
            app.analyze(blank)
        except ValueError:
            continue
        raise AssertionError("The app accepted a blank message.")
    print("Empty and whitespace-only messages rejected.")
    return demo


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--results", type=Path, help="Optional path for detailed results in JSON")
    args = parser.parse_args()
    splits = load_data()
    train, val = splits["train"], splits["validation"]
    encoder = LabelEncoder().fit(train.category)
    labels = encoder.classes_
    print("Label order", labels)
    baseline = fit_baseline(train)
    assert np.array_equal(baseline.classes_, labels)
    gru, net, vocabulary, history = fit_gru(train, val, encoder)
    models = {"TF-IDF + Logistic Regression": baseline.predict_proba, "GRU": gru}
    validation = {name: score(val, predict, labels)[0] for name, predict in models.items()}
    # Dictionary order prefers the simpler model on an exact tie.
    selected = max(models, key=lambda name: validation[name]["macro_f1"])
    print("Validation", validation, "\nSelected", selected)
    export_model(selected, baseline, net, vocabulary, labels)

    test = splits["test"]
    results = {"selected": selected, "validation": validation, "test": {},
               "labels": labels.tolist(), "training": history}
    for name, predict in models.items():
        metrics, predictions = score(test, predict, labels)
        results["test"][name] = metrics
        if name == selected:
            results["matrix"] = confusion_matrix(test.category, predictions, labels=labels).tolist()
            wrong = test.assign(prediction=predictions).query("category != prediction")
            results["errors"] = wrong.to_dict("records")
    print("Test", results["test"], "\nActual rows, predicted columns\n", np.array(results["matrix"]))
    for error in results["errors"]:
        print(error["ticket_id"], error["category"], "->", error["prediction"], error["message"])

    assert all(set(EXAMPLES).isdisjoint(part.message) for part in splits.values())
    results["demo"] = check_app(models[selected](EXAMPLES))
    if args.results:
        args.results.write_text(json.dumps(results, indent=2, ensure_ascii=False), encoding="utf-8")


if __name__ == "__main__":
    main()
