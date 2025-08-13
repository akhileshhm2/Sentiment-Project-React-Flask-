# Flask Feedback App with Sentiment Analysis

Features:
- SignUp & SignIn (SQLite)
- Feedback form (rating + comments)
- AI Assessment: Sentiment analysis using TF-IDF + Logistic Regression (if trained model is available)
- Admin (static credentials: `admin` / `admin123`) with dashboard summary and per-review sentiment

## Quick Start

```bash
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open http://127.0.0.1:5000

### Model Training
A pre-trained model file will be placed in `model/sentiment_model.pkl` if training succeeded during packaging here.
If you want to retrain with your CSV:

1. Put your dataset at `data/EmotionDetection.csv` (columns: one text column and one label-like column).
2. Run:
```bash
python train_model.py
```
3. Restart the app.

### Admin
- Login at `/admin/signin` with `admin` / `admin123`.

