
import os, re, json, pickle
import pandas as pd
from pathlib import Path
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.svm import LinearSVC
from sklearn.calibration import CalibratedClassifierCV
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, accuracy_score
from sklearn.utils import resample

BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = Path(r"C:/sentiment app/data/EmotionDetection (1).csv")

MODEL_DIR = BASE_DIR / "model"
MODEL_DIR.mkdir(parents=True, exist_ok=True)
MODEL_PATH = MODEL_DIR / "sentiment_model.pkl"
EVAL_PATH = MODEL_DIR / "eval.txt"
INFO_PATH = MODEL_DIR / "model_info.json"


def infer_columns(df: pd.DataFrame):
    cols = [c.lower() for c in df.columns]
    df.columns = cols
    text_col = None
    label_col = None

    for c in ["text","comment","feedback","content","sentence","utterance","review","message","body"]:
        if c in df.columns:
            text_col = c
            break

    for c in ["label","emotion","sentiment","target","category","rating","score","stars"]:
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
            if c != text_col and (df[c].dtype == object or pd.api.types.is_numeric_dtype(df[c])):
                label_col = c
                break

    if text_col is None or label_col is None:
        raise ValueError("Could not infer text/label columns. Rename columns or update the script.")
    return text_col, label_col


def clean_text(text: str) -> str:
    text = str(text)
    text = re.sub(r"<[^>]+>", " ", text)   # remove HTML tags
    text = re.sub(r"http\S+|www\.\S+", " ", text)  # remove URLs
    text = re.sub(r"\s+", " ", text)       # collapse whitespace
    return text.strip()


def to_sentiment(df: pd.DataFrame, label_col: str) -> pd.Series:
    """
    Map labels (emotions or ratings) to one of {'positive','negative','neutral'}.
    - If numeric ratings: <=2 → negative, >=4 → positive, else neutral.
    - If emotion words: map via dictionary; unknowns default to 'neutral'.
    - If free text labels: heuristic keywords.
    """
    emotion_to_sent = {
        "joy":"positive","happiness":"positive","love":"positive","surprise":"positive",
        "sadness":"negative","anger":"negative","fear":"negative","disgust":"negative",
        "neutral":"neutral"
    }

    col = df[label_col]

    
    numeric = pd.to_numeric(col, errors="coerce")
    numeric_non_null_ratio = numeric.notna().mean()

    if numeric_non_null_ratio > 0.6: 
        def from_numeric(v):
            if pd.isna(v): return "neutral"
            if v <= 2: return "negative"
            if v >= 4: return "positive"
            return "neutral"
        return numeric.map(from_numeric)

    
    labels = col.astype(str).str.lower().str.strip()
    uniq = set(labels.unique())
    if len(uniq) > 0:
        emotion_ratio = sum(1 for l in uniq if l in emotion_to_sent) / max(1, len(uniq))
    else:
        emotion_ratio = 0.0

    if emotion_ratio > 0.4:
        return labels.map(lambda x: emotion_to_sent.get(x, "neutral"))

    
    def norm(x: str) -> str:
        x = x.lower()
        
        if any(k in x for k in ["pos", "positive", "good", "great", "excellent", "love", "5", "4"]):
            return "positive"
        
        if any(k in x for k in ["neg", "negative", "bad", "poor", "terrible", "hate", "1", "2"]):
            return "negative"
        return "neutral"

    return labels.map(norm)


def oversample_training(X_train, y_train, text_col: str):
    """
    Oversample the minority classes in the training set only
    (avoids leakage to the test set).
    """
    df_tr = pd.DataFrame({text_col: X_train, "sentiment": y_train})
    counts = df_tr["sentiment"].value_counts()
    max_n = counts.max()

    parts = []
    rng = 42
    for cls, n in counts.items():
        df_c = df_tr[df_tr["sentiment"] == cls]
        if n < max_n:
            df_c_up = resample(df_c, replace=True, n_samples=max_n, random_state=rng)
            parts.append(df_c_up)
        else:
            parts.append(df_c)
    df_bal = pd.concat(parts, axis=0).sample(frac=1.0, random_state=42).reset_index(drop=True)

    print("\nTraining distribution AFTER oversampling:")
    print(df_bal["sentiment"].value_counts(normalize=True))

    return df_bal[text_col].tolist(), df_bal["sentiment"].tolist()


def main():
    if not DATA_PATH.exists():
        print(f"Dataset not found at {DATA_PATH}")
        return

    
    df = pd.read_csv(DATA_PATH).dropna(how="all")
    text_col, label_col = infer_columns(df)

    
    df = df[[text_col, label_col]].dropna().reset_index(drop=True)

    
    df[text_col] = df[text_col].astype(str).apply(clean_text)

    
    df["sentiment"] = to_sentiment(df, label_col).astype(str)

    
    df["sentiment"] = df["sentiment"].where(df["sentiment"].isin(["positive","negative","neutral"]), "neutral")

    
    n_classes = df["sentiment"].nunique()
    if n_classes < 2:
        print("Not enough classes to train (need at least 2 after mapping).")
        print(df["sentiment"].value_counts())
        return

    
    print("\nOverall class distribution (before split):")
    print(df["sentiment"].value_counts(normalize=True).round(4))

    majority_ratio = df["sentiment"].value_counts(normalize=True).max()
    if majority_ratio > 0.8:
        print("⚠ WARNING: One class dominates the dataset. Model may predict it most of the time.")

    
    X = df[text_col].astype(str).tolist()
    y = df["sentiment"].astype(str).tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    
    print("\nTraining distribution BEFORE oversampling:")
    pd.Series(y_train).value_counts(normalize=True).sort_index().pipe(print)

    
    X_train_bal, y_train_bal = oversample_training(X_train, y_train, text_col=text_col)

    
    pipe = Pipeline([
        ("tfidf", TfidfVectorizer(
            max_features=60000,
            ngram_range=(1, 2),
            stop_words="english",
            min_df=2,
            max_df=0.95
        )),
        ("clf", CalibratedClassifierCV(
            estimator=LinearSVC(class_weight="balanced"),
            method="sigmoid",
            cv=3
        ))
    ])

    
    pipe.fit(X_train_bal, y_train_bal)

    
    y_pred = pipe.predict(X_test)
    acc = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, digits=4)

    
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(pipe, f)

    
    model_info = {
        "algorithm": "TF-IDF + LinearSVC (Calibrated)",
        "accuracy": float(acc),
        "classes": sorted(list(set(y))),
        "num_samples": int(len(df)),
        "text_column": text_col,
        "label_column": label_col,
        "train_size": len(X_train_bal),
        "test_size": len(X_test)
    }
    with open(INFO_PATH, "w", encoding="utf-8") as f:
        json.dump(model_info, f, indent=2)

    
    with open(EVAL_PATH, "w", encoding="utf-8") as f:
        f.write(f"Accuracy (test set): {acc:.4f}\n\n")
        f.write(report + "\n")

    
    print(f"\n✅ Saved model to {MODEL_PATH}")
    print(f"Accuracy (test set): {acc:.4f}")
    print("\nClassification report:\n", report)
    print("Classes:", model_info["classes"])

if __name__ == "__main__":
    main()



