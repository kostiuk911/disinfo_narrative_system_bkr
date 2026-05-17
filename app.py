from datetime import datetime
from functools import wraps
import json
import os
from pathlib import Path
import shutil
import sqlite3
import uuid

import pandas as pd
from flask import (
    Flask,
    render_template,
    request,
    redirect,
    url_for,
    send_from_directory,
    flash,
    session,
)
from werkzeug.security import generate_password_hash, check_password_hash

from src.pipeline import run_analysis

BASE_DIR = Path(__file__).resolve().parent
RESULTS_DIR = BASE_DIR / "results"
REPORTS_DIR = BASE_DIR / "reports"
HISTORY_DIR = RESULTS_DIR / "history"
HISTORY_INDEX_PATH = RESULTS_DIR / "web_history.json"
USERS_DB_PATH = RESULTS_DIR / "users.sqlite"
ANALYSIS_DB_PATH = RESULTS_DIR / "analysis_results.sqlite"

app = Flask(__name__)
app.secret_key = "disinfo_narrative_system_ui_auth"


def ensure_dirs():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    HISTORY_DIR.mkdir(parents=True, exist_ok=True)
    if not HISTORY_INDEX_PATH.exists():
        HISTORY_INDEX_PATH.write_text("[]", encoding="utf-8")
    init_user_db()
    init_analysis_db()
    migrate_json_history_to_sqlite()


def get_db():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(USERS_DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_user_db():
    with get_db() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS users (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                username TEXT UNIQUE NOT NULL,
                email TEXT UNIQUE NOT NULL,
                password_hash TEXT NOT NULL,
                created_at TEXT NOT NULL
            )
            """
        )
        connection.commit()


def get_analysis_db():
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(ANALYSIS_DB_PATH)
    connection.row_factory = sqlite3.Row
    return connection


def init_analysis_db():
    with get_analysis_db() as connection:
        connection.execute(
            """
            CREATE TABLE IF NOT EXISTS analysis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                run_id TEXT UNIQUE NOT NULL,
                user_id INTEGER NOT NULL,
                username TEXT NOT NULL,
                created_at TEXT NOT NULL,
                source_preview TEXT,
                summary_json TEXT NOT NULL
            )
            """
        )
        connection.execute(
            """
            CREATE INDEX IF NOT EXISTS idx_analysis_history_user_id
            ON analysis_history(user_id)
            """
        )
        connection.commit()


def migrate_json_history_to_sqlite():
    if not HISTORY_INDEX_PATH.exists():
        return

    try:
        items = json.loads(HISTORY_INDEX_PATH.read_text(encoding="utf-8"))
    except Exception:
        return

    if not isinstance(items, list) or not items:
        return

    with get_analysis_db() as connection:
        for item in items:
            run_id = item.get("run_id")
            user_id = item.get("user_id")
            username = item.get("username", "unknown")
            created_at = item.get("created_at", datetime.now().strftime("%Y-%m-%d %H:%M:%S"))
            source_preview = item.get("source_preview", "")
            summary = item.get("summary", {})

            if not run_id or not user_id:
                continue

            connection.execute(
                """
                INSERT OR IGNORE INTO analysis_history
                (run_id, user_id, username, created_at, source_preview, summary_json)
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (
                    run_id,
                    int(user_id),
                    username,
                    created_at,
                    source_preview,
                    json.dumps(summary, ensure_ascii=False),
                ),
            )
        connection.commit()


def row_to_dict(row):
    return dict(row) if row is not None else None


def get_user_by_id(user_id):
    with get_db() as connection:
        row = connection.execute(
            "SELECT id, username, email, created_at FROM users WHERE id = ?",
            (user_id,),
        ).fetchone()
    return row_to_dict(row)


def get_user_by_username(username):
    with get_db() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE username = ?",
            (username,),
        ).fetchone()
    return row_to_dict(row)


def get_user_by_email(email):
    with get_db() as connection:
        row = connection.execute(
            "SELECT * FROM users WHERE email = ?",
            (email,),
        ).fetchone()
    return row_to_dict(row)


def get_current_user():
    user_id = session.get("user_id")
    if not user_id:
        return None
    return get_user_by_id(user_id)


def login_required(view_func):
    @wraps(view_func)
    def wrapped_view(*args, **kwargs):
        if not session.get("user_id"):
            return redirect(url_for("login"))
        return view_func(*args, **kwargs)

    return wrapped_view


@app.context_processor
def inject_current_user():
    return {"current_user": get_current_user()}


def history_row_to_payload(row):
    try:
        summary = json.loads(row["summary_json"])
    except Exception:
        summary = {}

    return {
        "run_id": row["run_id"],
        "user_id": row["user_id"],
        "username": row["username"],
        "created_at": row["created_at"],
        "summary": summary,
        "source_preview": row["source_preview"] or "",
    }


def load_history(user_id=None):
    ensure_dirs()

    query = """
        SELECT run_id, user_id, username, created_at, source_preview, summary_json
        FROM analysis_history
    """
    params = []

    if user_id is not None:
        query += " WHERE user_id = ?"
        params.append(int(user_id))

    query += " ORDER BY id DESC LIMIT 100"

    with get_analysis_db() as connection:
        rows = connection.execute(query, params).fetchall()

    return [history_row_to_payload(row) for row in rows]


def save_history_item(item):
    with get_analysis_db() as connection:
        connection.execute(
            """
            INSERT OR REPLACE INTO analysis_history
            (run_id, user_id, username, created_at, source_preview, summary_json)
            VALUES (?, ?, ?, ?, ?, ?)
            """,
            (
                item["run_id"],
                int(item["user_id"]),
                item["username"],
                item["created_at"],
                item.get("source_preview", ""),
                json.dumps(item.get("summary", {}), ensure_ascii=False),
            ),
        )
        connection.commit()


def shorten(text, n=110):
    text = " ".join(str(text).split())
    return text if len(text) <= n else text[: n - 3] + "..."


def user_owns_run(run_id, user_id):
    with get_analysis_db() as connection:
        row = connection.execute(
            """
            SELECT 1 FROM analysis_history
            WHERE run_id = ? AND user_id = ?
            LIMIT 1
            """,
            (run_id, int(user_id)),
        ).fetchone()
    return row is not None


def archive_current_run(run_id, result, source_text, user):
    run_dir = HISTORY_DIR / run_id
    run_dir.mkdir(parents=True, exist_ok=True)

    files_to_copy = [
        RESULTS_DIR / "classification_results.csv",
        RESULTS_DIR / "message_chunks.csv",
        RESULTS_DIR / "narratives.csv",
        RESULTS_DIR / "ml_clusters.csv",
        RESULTS_DIR / "top_matches.csv",
        RESULTS_DIR / "analysis_results.sqlite",
        REPORTS_DIR / "report.html",
        RESULTS_DIR / "class_distribution.png",
        RESULTS_DIR / "narrative_distribution.png",
        RESULTS_DIR / "category_distribution.png",
        RESULTS_DIR / "ml_cluster_distribution.png",
        RESULTS_DIR / "confidence_distribution.png",
        RESULTS_DIR / "top_keywords.png",
    ]

    for source in files_to_copy:
        if source.exists():
            shutil.copy2(source, run_dir / source.name)

    summary_payload = {
        "run_id": run_id,
        "user_id": user["id"],
        "username": user["username"],
        "created_at": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "summary": result["summary"],
        "source_preview": shorten(source_text, 350),
    }

    (run_dir / "summary.json").write_text(
        json.dumps(summary_payload, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )

    save_history_item(summary_payload)

    return summary_payload


def read_csv_safe(path):
    if not path.exists():
        return pd.DataFrame()
    try:
        return pd.read_csv(path, encoding="utf-8-sig")
    except Exception:
        try:
            return pd.read_csv(path, encoding="utf-8")
        except Exception:
            return pd.DataFrame()


@app.route("/register", methods=["GET", "POST"])
def register():
    ensure_dirs()

    if session.get("user_id"):
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        email = request.form.get("email", "").strip().lower()
        password = request.form.get("password", "")
        confirm_password = request.form.get("confirm_password", "")

        if not username or not email or not password:
            flash("Заповни логін, пошту та пароль.")
            return render_template("register.html", username=username, email=email)

        if len(username) < 3:
            flash("Логін має містити щонайменше 3 символи.")
            return render_template("register.html", username=username, email=email)

        if "@" not in email or "." not in email:
            flash("Введи коректну електронну пошту.")
            return render_template("register.html", username=username, email=email)

        if len(password) < 4:
            flash("Пароль має містити щонайменше 4 символи.")
            return render_template("register.html", username=username, email=email)

        if password != confirm_password:
            flash("Паролі не збігаються.")
            return render_template("register.html", username=username, email=email)

        if get_user_by_username(username):
            flash("Такий логін уже існує.")
            return render_template("register.html", username=username, email=email)

        if get_user_by_email(email):
            flash("Користувач із такою поштою вже зареєстрований.")
            return render_template("register.html", username=username, email=email)

        created_at = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        password_hash = generate_password_hash(password)

        with get_db() as connection:
            cursor = connection.execute(
                """
                INSERT INTO users (username, email, password_hash, created_at)
                VALUES (?, ?, ?, ?)
                """,
                (username, email, password_hash, created_at),
            )
            connection.commit()
            user_id = cursor.lastrowid

        session["user_id"] = user_id
        session["username"] = username
        flash("Профіль створено. Тепер можна запускати аналіз.")
        return redirect(url_for("index"))

    return render_template("register.html")


@app.route("/login", methods=["GET", "POST"])
def login():
    ensure_dirs()

    if session.get("user_id"):
        return redirect(url_for("index"))

    if request.method == "POST":
        username = request.form.get("username", "").strip()
        password = request.form.get("password", "")

        user = get_user_by_username(username)

        if not user or not check_password_hash(user["password_hash"], password):
            flash("Неправильний логін або пароль.")
            return render_template("login.html", username=username)

        session["user_id"] = user["id"]
        session["username"] = user["username"]
        flash("Вхід виконано успішно.")
        return redirect(url_for("index"))

    return render_template("login.html")


@app.route("/logout")
def logout():
    session.clear()
    flash("Ви вийшли з профілю.")
    return redirect(url_for("login"))


@app.route("/profile")
@login_required
def profile():
    user = get_current_user()
    history_items = load_history(user["id"])
    total_runs = len(history_items)
    total_fragments = sum(int(item.get("summary", {}).get("total_fragments", 0)) for item in history_items)
    total_disinfo = sum(int(item.get("summary", {}).get("disinfo_fragments", 0)) for item in history_items)
    avg_risk = 0
    if history_items:
        avg_risk = round(
            sum(float(item.get("summary", {}).get("avg_risk_score", 0)) for item in history_items) / len(history_items),
            3,
        )

    stats = {
        "total_runs": total_runs,
        "total_fragments": total_fragments,
        "total_disinfo": total_disinfo,
        "avg_risk": avg_risk,
    }

    return render_template("profile.html", user=user, stats=stats, history=history_items)


@app.route("/", methods=["GET", "POST"])
@login_required
def index():
    current_user = get_current_user()
    history_items = load_history(current_user["id"])

    if request.method == "POST":
        text = request.form.get("text", "").strip()
        if not text:
            flash("Встав текст статті або повідомлення перед запуском аналізу.")
            return render_template("index.html", history=history_items, default_text="")

        try:
            result = run_analysis(direct_text=text)
            run_id = uuid.uuid4().hex[:12]
            archive = archive_current_run(run_id, result, text, current_user)

            messages = result["messages"].copy()
            messages = messages[
                [
                    c
                    for c in [
                        "chunk_id",
                        "predicted_class",
                        "confidence",
                        "risk_score",
                        "ml_cluster_id",
                        "narrative_name",
                        "narrative_category",
                        "narrative_score",
                        "matched_keywords",
                        "chunk_text",
                    ]
                    if c in messages.columns
                ]
            ]

            narratives = result["narrative_summary"].copy()
            clusters = result["cluster_summary"].copy()

            return render_template(
                "index.html",
                history=load_history(current_user["id"]),
                default_text=text,
                summary=result["summary"],
                run_id=run_id,
                last_run=archive,
                messages=messages.head(30).to_dict(orient="records"),
                narratives=narratives.head(15).to_dict(orient="records"),
                clusters=clusters.head(15).to_dict(orient="records"),
                report_link=url_for("history_detail", run_id=run_id),
            )
        except Exception as exc:
            flash(f"Сталася помилка під час аналізу: {exc}")
            return render_template("index.html", history=history_items, default_text=text)

    return render_template("index.html", history=history_items, default_text="")


@app.route("/history")
@login_required
def history_list():
    current_user = get_current_user()
    return render_template("history.html", history=load_history(current_user["id"]))


@app.route("/history/<run_id>")
@login_required
def history_detail(run_id):
    current_user = get_current_user()

    if not user_owns_run(run_id, current_user["id"]):
        flash("Цей запис історії не знайдено або він належить іншому користувачу.")
        return redirect(url_for("history_list"))

    run_dir = HISTORY_DIR / run_id
    summary_path = run_dir / "summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8")) if summary_path.exists() else {}

    messages = read_csv_safe(run_dir / "classification_results.csv")
    narratives = read_csv_safe(run_dir / "narratives.csv")
    clusters = read_csv_safe(run_dir / "ml_clusters.csv")

    if not messages.empty:
        messages = messages[
            [
                c
                for c in [
                    "chunk_id",
                    "predicted_class",
                    "confidence",
                    "risk_score",
                    "ml_cluster_id",
                    "narrative_name",
                    "narrative_category",
                    "narrative_score",
                    "matched_keywords",
                    "chunk_text",
                ]
                if c in messages.columns
            ]
        ]

    return render_template(
        "history_detail.html",
        run_id=run_id,
        item=summary,
        messages=messages.head(30).to_dict(orient="records") if not messages.empty else [],
        narratives=narratives.head(15).to_dict(orient="records") if not narratives.empty else [],
        clusters=clusters.head(15).to_dict(orient="records") if not clusters.empty else [],
    )


@app.route("/history/<run_id>/file/<path:filename>")
@login_required
def history_file(run_id, filename):
    current_user = get_current_user()
    if not user_owns_run(run_id, current_user["id"]):
        flash("Немає доступу до цього файлу.")
        return redirect(url_for("history_list"))

    run_dir = HISTORY_DIR / run_id
    return send_from_directory(run_dir, filename)


@app.route("/generated/<path:filename>")
@login_required
def generated_file(filename):
    return send_from_directory(RESULTS_DIR, filename)


if __name__ == "__main__":
    ensure_dirs()
    host = os.environ.get("APP_HOST", "127.0.0.1")
    port = int(os.environ.get("APP_PORT", "5000"))
    app.run(host=host, port=port, debug=False)
