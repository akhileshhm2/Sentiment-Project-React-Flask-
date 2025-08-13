# train_model.py
import os, re, json, pickle
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = BASE_DIR / "data" / "C:/sentiment app/data/EmotionDetection (1).csv"
MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
EVAL_PATH = MODEL_DIR / "eval.txt"
INFO_PATH = MODEL_DIR / "model_info.json"

def infer_columns(df):
    cols = [c.lower() for c in df.columns]
    df.columns = cols
    text_col = None
    label_col = None

    for c in ["text","comment","feedback","content","sentence","utterance","review"]:
        if c in df.columns:
            text_col = c
            break
    for c in ["label","emotion","sentiment","target","category"]:
        if c in df.columns:
            label_col = c
            break

    if text_col is None:
        for c in df.columns:
            if df[c].dtype == object and not re.search(r'id$', c):
                text_col = c
                break
    if label_col is None:
        for c in df.columns:
            if c != text_col and df[c].dtype == object:
                label_col = c
                break

    if text_col is None or label_col is None:
        raise ValueError("Could not infer text/label columns. Rename columns or update the script.")
    return text_col, label_col

def to_sentiment(df, label_col):
    # Map common emotions to 3-class sentiment
    emotion_to_sent = {
        "joy":"positive","happiness":"positive","love":"positive","surprise":"positive",
        "sadness":"negative","anger":"negative","fear":"negative","disgust":"negative",
        "neutral":"neutral"
    }
    uniq = set(map(str.lower, df[label_col].astype(str)))
    # If looks like emotions -> map to sentiment; else normalize likely sentiment labels
    if sum(l in emotion_to_sent for l in uniq) / max(1, len(uniq)) > 0.4:
        return df[label_col].astype(str).str.lower().map(lambda x: emotion_to_sent.get(x, "neutral"))
    else:
        def norm(x):
            x = str(x).lower()
            if "pos" in x or x in {"positive","5","4","good","great","excellent"}:
                return "positive"
            if "neg" in x or x in {"negative","1","2","bad","poor","terrible"}:
                return "negative"
            return "neutral"
        return df[label_col].map(norm)

def main():
    if not DATA_PATH.exists():
        print(f"Dataset not found at {DATA_PATH}")
        return

    df = pd.read_csv(DATA_PATH).dropna()
    text_col, label_col = infer_columns(df)
    df = df[[text_col, label_col]].dropna().reset_index(drop=True)
    df["sentiment"] = to_sentiment(df, label_col)

    X = df[text_col].astype(str).tolist()
    y = df["sentiment"].astype(str).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=30000,
            ngram_range=(1,2),
            stop_words="english",
            min_df=2,
            max_df=0.95
        )),
        # LinearSVC + calibration => reliable predict_proba for your Flask app
       ("clf", CalibratedClassifierCV(
    estimator=LinearSVC(class_weight="balanced"),
    method="sigmoid",
    cv=3
))

    ])

    pipe.fit(X_train, y_train)
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred)

    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)

    MODEL_INFO = {
        "algorithm": "TF-IDF + LinearSVC (Calibrated)",
        "accuracy": float(acc),
        "classes": sorted(list(set(y))),
        "num_samples": int(len(df)),
        "text_column": text_col,
        "label_column": label_col
    }
    with open(INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(MODEL_INFO, f, indent=2)
    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        f.write(f"Accuracy: {acc:.4f}\n\n{report}\n")

    print(f"Saved model to {MODEL_PATH}")
    print(f"Accuracy: {acc:.4f}")
    print("Classes:", MODEL_INFO["classes"])

if __name__ == "__main__":
    main()
