import os
import sqlite3
from datetime import datetime
from flask import Flask, render_template, request, redirect, url_for, session, flash, g
from werkzeug.security import generate_password_hash, check_password_hash
import pickle

BASE_DIR = os.path.abspath(os.path.dirname(__file__))
DB_PATH = os.path.join(BASE_DIR, "app.db")
MODEL_PATH = os.path.join(BASE_DIR, "model", "sentiment_model.pkl")

app = Flask(__name__)
app.secret_key = os.environ.get("SECRET_KEY", "super-secret-key")

# --- Database helpers ---
def get_db():
    if "db" not in g:
        g.db = sqlite3.connect(DB_PATH)
        g.db.row_factory = sqlite3.Row
    return g.db

@app.teardown_appcontext
def close_db(exception):
    db = g.pop("db", None)
    if db is not None:
        db.close()

def init_db():
    db = get_db()
    db.executescript("""
    CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        username TEXT UNIQUE NOT NULL,
        email TEXT UNIQUE NOT NULL,
        password_hash TEXT NOT NULL,
        created_at TEXT NOT NULL
    );
    CREATE TABLE IF NOT EXISTS feedback (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        user_id INTEGER NOT NULL,
        rating INTEGER NOT NULL,
        comment TEXT NOT NULL,
        sentiment_label TEXT,
        sentiment_score REAL,
        created_at TEXT NOT NULL,
        FOREIGN KEY (user_id) REFERENCES users(id)
    );
    """)
    db.commit()

with app.app_context():
    init_db()

# --- Load ML model ---
MODEL = None
if os.path.exists(MODEL_PATH):
    try:
        with open(MODEL_PATH, "rb") as f:
            MODEL = pickle.load(f)
    except Exception as e:
        print("Failed to load model:", e)

def predict_sentiment(text):
    """Return (label, score-like proxy)."""
    if MODEL is None:
        # Fallback simple heuristic if model isn't available
        t = text.lower()
        pos_words = ["good","great","love","excellent","awesome","nice","happy","satisfied"]
        neg_words = ["bad","terrible","hate","poor","awful","angry","sad","disappointed"]
        pos = sum(w in t for w in pos_words)
        neg = sum(w in t for w in neg_words)
        if pos > neg: return "positive", 0.6 + 0.1*pos
        if neg > pos: return "negative", 0.6 + 0.1*neg
        return "neutral", 0.5
    # Try to obtain probabilities if available
    try:
        if hasattr(MODEL, "predict_proba"):
            proba = MODEL.predict_proba([text])[0]
            label_idx = proba.argmax()
            label = MODEL.classes_[label_idx] if hasattr(MODEL, "classes_") else None
            score = float(proba[label_idx])
            if label is None:
                label = MODEL.predict([text])[0]
                score = max(proba)
            return label, score
        else:
            label = MODEL.predict([text])[0]
            return label, 0.5
    except Exception:
        return "neutral", 0.5

# --- Auth helpers ---
def current_user():
    if "user_id" in session:
        db = get_db()
        row = db.execute("SELECT * FROM users WHERE id=?", (session["user_id"],)).fetchone()
        return row
    return None

def is_admin():
    return session.get("is_admin") is True

# --- Routes ---
@app.route("/")
def index():
    if current_user():
        return redirect(url_for("feedback"))
    return render_template("index.html")

# SignUp
@app.route("/signup", methods=["GET","POST"])
def signup():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        email = request.form.get("email","").strip().lower()
        password = request.form.get("password","")
        confirm = request.form.get("confirm","")

        # basic validation
        errors = []
        if not username or not email or not password:
            errors.append("All fields are required.")
        if password != confirm:
            errors.append("Passwords do not match.")
        if len(password) < 6:
            errors.append("Password must be at least 6 characters.")

        if errors:
            for e in errors: flash(e, "danger")
            return render_template("signup.html")

        db = get_db()
        try:
            db.execute(
                "INSERT INTO users (username, email, password_hash, created_at) VALUES (?, ?, ?, ?)",
                (username, email, generate_password_hash(password), datetime.utcnow().isoformat())
            )
            db.commit()
            flash("Account created. Please sign in.", "success")
            return redirect(url_for("signin"))
        except sqlite3.IntegrityError as e:
            msg = "Username or email already exists."
            flash(msg, "danger")
            return render_template("signup.html")

    return render_template("signup.html")

# SignIn (User)
@app.route("/signin", methods=["GET","POST"])
def signin():
    if request.method == "POST":
        username = request.form.get("username","").strip()
        password = request.form.get("password","")
        db = get_db()
        user = db.execute("SELECT * FROM users WHERE username=?", (username,)).fetchone()
        if user and check_password_hash(user["password_hash"], password):
            session.clear()
            session["user_id"] = user["id"]
            session["is_admin"] = False
            flash("Welcome back!", "success")
            return redirect(url_for("feedback"))
        flash("Invalid credentials.", "danger")
    return render_template("signin.html")

# Feedback (User)
@app.route("/feedback", methods=["GET","POST"])
def feedback():
    user = current_user()
    if not user:
        return redirect(url_for("signin"))
    if request.method == "POST":
        rating = int(request.form.get("rating","0"))
        comment = request.form.get("comment","").strip()
        if rating < 1 or rating > 5 or not comment:
            flash("Please provide a rating (1-5) and a comment.", "danger")
            return render_template("feedback.html", user=user)
        label, score = predict_sentiment(comment)
        db = get_db()
        db.execute(
            "INSERT INTO feedback (user_id, rating, comment, sentiment_label, sentiment_score, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (user["id"], rating, comment, label, score, datetime.utcnow().isoformat())
        )
        db.commit()
        flash(f"Thanks! We detected sentiment: {label} (score {score:.2f}).", "info")
        return redirect(url_for("my_reviews"))
    return render_template("feedback.html", user=user)

@app.route("/my-reviews")
def my_reviews():
    user = current_user()
    if not user:
        return redirect(url_for("signin"))
    db = get_db()
    rows = db.execute(
        "SELECT * FROM feedback WHERE user_id=? ORDER BY created_at DESC", (user["id"],)
    ).fetchall()
    return render_template("my_reviews.html", user=user, rows=rows)

@app.route("/logout")
def logout():
    session.clear()
    flash("Logged out.", "info")
    return redirect(url_for("index"))

# --- Admin ---
@app.route("/admin/signin", methods=["GET","POST"])
def admin_signin():
    if request.method == "POST":
        username = request.form.get("username","")
        password = request.form.get("password","")
        if username == "admin" and password == "admin123":
            session.clear()
            session["is_admin"] = True
            flash("Admin logged in.", "success")
            return redirect(url_for("admin_dashboard"))
        flash("Invalid admin credentials.", "danger")
    return render_template("admin_signin.html")

@app.route("/admin/logout")
def admin_logout():
    session.clear()
    flash("Admin logged out.", "info")
    return redirect(url_for("index"))

@app.route("/admin")
def admin_dashboard():
    if not is_admin():
        return redirect(url_for("admin_signin"))
    db = get_db()
    # Summary metrics
    total_users = db.execute("SELECT COUNT(*) FROM users").fetchone()[0]
    total_reviews = db.execute("SELECT COUNT(*) FROM feedback").fetchone()[0]
    avg_rating = db.execute("SELECT AVG(rating) FROM feedback").fetchone()[0] or 0
    # Sentiment counts
    sentiment_counts = dict(db.execute("""
        SELECT sentiment_label, COUNT(*) FROM feedback GROUP BY sentiment_label
    """).fetchall() or [])
    # Latest reviews with user info
    latest = db.execute("""
        SELECT f.id, u.username, f.rating, f.comment, f.sentiment_label, f.sentiment_score, f.created_at
        FROM feedback f
        JOIN users u ON u.id = f.user_id
        ORDER BY f.created_at DESC
        LIMIT 50
    """).fetchall()
    return render_template("admin_dashboard.html",
                           total_users=total_users,
                           total_reviews=total_reviews,
                           avg_rating=avg_rating,
                           sentiment_counts=sentiment_counts,
                           latest=latest)

if __name__ == "__main__":
    app.run(debug=True)
