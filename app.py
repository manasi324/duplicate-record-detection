from __future__ import annotations

import csv
import io
import json
import os
import sqlite3
import time
import unicodedata
from pathlib import Path

import pandas as pd
from flask import Flask, flash, redirect, render_template, request, send_file, url_for

try:
    from rapidfuzz import fuzz
except ImportError:
    from difflib import SequenceMatcher

    class fuzz:
        @staticmethod
        def WRatio(a, b):
            if not a or not b:
                return 0
            return SequenceMatcher(None, a, b).ratio() * 100

BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "duplicate_records.db"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY", "development-only-key")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    return connection


def init_db():
    with get_db() as db:
        db.executescript("""
        CREATE TABLE IF NOT EXISTS datasets (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT NOT NULL,
            original_filename TEXT NOT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
        );

        CREATE TABLE IF NOT EXISTS records (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER NOT NULL,
            row_number INTEGER NOT NULL,
            data_json TEXT NOT NULL,
            FOREIGN KEY(dataset_id) REFERENCES datasets(id)
        );

        CREATE TABLE IF NOT EXISTS candidates (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER NOT NULL,
            left_record_id INTEGER NOT NULL,
            right_record_id INTEGER NOT NULL,
            exact_score REAL NOT NULL,
            normalized_score REAL NOT NULL,
            fuzzy_score REAL NOT NULL,
            hybrid_score REAL NOT NULL,
            decision TEXT DEFAULT 'pending',
            FOREIGN KEY(dataset_id) REFERENCES datasets(id)
        );
        """)


def normalize_text(value):
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(char for char in text if not unicodedata.combining(char))
    text = "".join(char for char in text if char.isalnum() or char.isspace())
    return " ".join(text.lower().split())


def field_key(field):
    key = normalize_text(field)
    replacements = {
        "student name": "name",
        "employee name": "name",
        "full name": "name",
        "phone": "phone",
        "mobile": "phone",
        "contact": "phone",
        "email address": "email",
        "mail": "email",
        "postal address": "address",
        "home address": "address",
    }
    return replacements.get(key, key.replace(" ", "_").replace("-", "_"))


def infer_fields(columns):
    lowered = {normalize_text(column): column for column in columns}
    name = next((lowered[k] for k in lowered if "name" in k), None)
    email = next((lowered[k] for k in lowered if "email" in k or k == "mail"), None)
    phone = next((lowered[k] for k in lowered if "phone" in k or "mobile" in k or "contact" in k), None)
    address = next((lowered[k] for k in lowered if "address" in k or "city" in k), None)
    return {"name": name, "email": email, "phone": phone, "address": address}


def values_for_record(record, fields):
    data = json.loads(record["data_json"])
    return {kind: str(data.get(column, "")) if column else "" for kind, column in fields.items()}


def similarity_score(left, right):
    if left == right:
        return 100.0
    if not left or not right:
        return 0.0
    return float(fuzz.WRatio(left, right))


def calculate_pair_scores(left_data, right_data, fields):
    left_values = values_for_data(left_data, fields)
    right_values = values_for_data(right_data, fields)

    exact_matches = []
    normalized_matches = []
    fuzzy_scores = []
    weights = {"name": 0.40, "email": 0.25, "phone": 0.25, "address": 0.10}

    for kind in ("name", "email", "phone", "address"):
        left = left_values[kind]
        right = right_values[kind]
        if not left and not right:
            continue

        exact_matches.append(1 if left and left == right else 0)
        norm_left = normalize_text(left)
        norm_right = normalize_text(right)
        normalized_matches.append(1 if norm_left and norm_left == norm_right else 0)
        fuzzy_scores.append((kind, similarity_score(norm_left, norm_right), weights[kind]))

    exact_score = (sum(exact_matches) / len(exact_matches) * 100) if exact_matches else 0
    normalized_score = (sum(normalized_matches) / len(normalized_matches) * 100) if normalized_matches else 0
    present_weight = sum(weight for _, _, weight in fuzzy_scores)
    fuzzy_score = sum(score * weight for _, score, weight in fuzzy_scores) / present_weight if present_weight else 0
    hybrid_score = fuzzy_score

    return exact_score, normalized_score, fuzzy_score, hybrid_score


def values_for_data(data, fields):
    return {kind: str(data.get(column, "")) if column else "" for kind, column in fields.items()}


def blocking_key(data, fields):
    name = normalize_text(str(data.get(fields["name"], ""))) if fields["name"] else ""
    phone = normalize_text(str(data.get(fields["phone"], ""))) if fields["phone"] else ""
    email = normalize_text(str(data.get(fields["email"], ""))) if fields["email"] else ""

    if phone:
        return "phone:" + phone[:4]
    if name:
        return "name:" + name[0]
    if email:
        return "email:" + email.split("@")[0][:3]
    return "other"


@app.route("/")
def index():
    with get_db() as db:
        datasets = db.execute("SELECT * FROM datasets ORDER BY created_at DESC").fetchall()
    return render_template("index.html", datasets=datasets)


@app.route("/upload", methods=["POST"])
def upload():
    file = request.files.get("csv_file")
    if not file or not file.filename:
        flash("Please choose a CSV file.", "error")
        return redirect(url_for("index"))

    filename = file.filename
    if not filename.lower().endswith(".csv"):
        flash("Only CSV files are supported.", "error")
        return redirect(url_for("index"))

    try:
        dataframe = pd.read_csv(file)
    except Exception as exc:
        flash(f"Could not read CSV: {exc}", "error")
        return redirect(url_for("index"))

    if dataframe.empty:
        flash("The uploaded CSV is empty.", "error")
        return redirect(url_for("index"))

    saved_path = UPLOAD_DIR / f"{int(time.time() * 1000)}_{filename}"
    dataframe.to_csv(saved_path, index=False)

    with get_db() as db:
        cursor = db.execute(
            "INSERT INTO datasets (name, original_filename) VALUES (?, ?)",
            (filename.rsplit(".", 1)[0], filename),
        )
        dataset_id = cursor.lastrowid
        for row_number, row in enumerate(dataframe.to_dict(orient="records"), start=1):
            cleaned_row = {key: (None if pd.isna(value) else value) for key, value in row.items()}
            db.execute(
                "INSERT INTO records (dataset_id, row_number, data_json) VALUES (?, ?, ?)",
                (dataset_id, row_number, json.dumps(cleaned_row, ensure_ascii=False)),
            )

    return redirect(url_for("dataset_detail", dataset_id=dataset_id))


@app.route("/dataset/<int:dataset_id>")
def dataset_detail(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        if not dataset:
            flash("Dataset not found.", "error")
            return redirect(url_for("index"))
        records = db.execute(
            "SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)
        ).fetchall()
        candidate_count = db.execute(
            "SELECT COUNT(*) AS count FROM candidates WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()["count"]

    if not records:
        flash("This dataset has no records.", "error")
        return redirect(url_for("index"))

    first_data = json.loads(records[0]["data_json"])
    columns = list(first_data.keys())
    fields = infer_fields(columns)
    preview = [json.loads(record["data_json"]) for record in records[:10]]

    return render_template(
        "dataset.html",
        dataset=dataset,
        columns=columns,
        fields=fields,
        preview=preview,
        record_count=len(records),
        candidate_count=candidate_count,
    )


@app.route("/dataset/<int:dataset_id>/detect", methods=["POST"])
def detect(dataset_id):
    threshold = float(request.form.get("threshold", 80))
    method = request.form.get("method", "hybrid")

    with get_db() as db:
        db.execute("DELETE FROM candidates WHERE dataset_id = ?", (dataset_id,))
        records = db.execute(
            "SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)
        ).fetchall()

    if not records:
        flash("No records available for matching.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))

    first_data = json.loads(records[0]["data_json"])
    all_columns = list(first_data.keys())
    fields = infer_fields(all_columns)

    for kind in ("name", "email", "phone", "address"):
        posted_column = request.form.get(f"{kind}_column")
        fields[kind] = posted_column if posted_column in all_columns else None

    groups = {}
    parsed_records = []
    for record in records:
        data = json.loads(record["data_json"])
        key = blocking_key(data, fields)
        groups.setdefault(key, []).append((record, data))
        parsed_records.append((record, data))

    candidate_pairs = 0
    started = time.perf_counter()

    with get_db() as db:
        for group in groups.values():
            for index, (left_record, left_data) in enumerate(group):
                for right_record, right_data in group[index + 1:]:
                    scores = calculate_pair_scores(left_data, right_data, fields)
                    exact_score, normalized_score, fuzzy_score, hybrid_score = scores
                    score_by_method = {
                        "exact": exact_score,
                        "normalized": normalized_score,
                        "fuzzy": fuzzy_score,
                        "hybrid": hybrid_score,
                    }
                    if score_by_method[method] >= threshold:
                        db.execute("""
                            INSERT INTO candidates (
                                dataset_id, left_record_id, right_record_id,
                                exact_score, normalized_score, fuzzy_score, hybrid_score
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, (
                            dataset_id,
                            left_record["id"],
                            right_record["id"],
                            exact_score,
                            normalized_score,
                            fuzzy_score,
                            hybrid_score,
                        ))
                        candidate_pairs += 1

    elapsed = round(time.perf_counter() - started, 4)
    flash(f"Detected {candidate_pairs} possible duplicate pairs in {elapsed} seconds.", "success")
    return redirect(url_for("candidates", dataset_id=dataset_id))


@app.route("/dataset/<int:dataset_id>/candidates")
def candidates(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        candidate_rows = db.execute("""
            SELECT c.*,
                   l.row_number AS left_row,
                   l.data_json AS left_data,
                   r.row_number AS right_row,
                   r.data_json AS right_data
            FROM candidates c
            JOIN records l ON l.id = c.left_record_id
            JOIN records r ON r.id = c.right_record_id
            WHERE c.dataset_id = ?
            ORDER BY c.hybrid_score DESC
        """, (dataset_id,)).fetchall()

    items = []
    for row in candidate_rows:
        items.append({
            "id": row["id"],
            "left_row": row["left_row"],
            "right_row": row["right_row"],
            "left": json.loads(row["left_data"]),
            "right": json.loads(row["right_data"]),
            "exact_score": round(row["exact_score"], 1),
            "normalized_score": round(row["normalized_score"], 1),
            "fuzzy_score": round(row["fuzzy_score"], 1),
            "hybrid_score": round(row["hybrid_score"], 1),
            "decision": row["decision"],
        })

    return render_template("candidates.html", dataset=dataset, candidates=items)


@app.route("/candidate/<int:candidate_id>/<decision>", methods=["POST"])
def review_candidate(candidate_id, decision):
    if decision not in ("duplicate", "not_duplicate"):
        flash("Invalid decision.", "error")
        return redirect(url_for("index"))

    with get_db() as db:
        row = db.execute("SELECT dataset_id FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        db.execute("UPDATE candidates SET decision = ? WHERE id = ?", (decision, candidate_id))

    if row:
        return redirect(url_for("candidates", dataset_id=row["dataset_id"]))
    return redirect(url_for("index"))


@app.route("/dataset/<int:dataset_id>/metrics")
def metrics(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        rows = db.execute("SELECT decision FROM candidates WHERE dataset_id = ?", (dataset_id,)).fetchall()

    total = len(rows)
    true_positives = sum(row["decision"] == "duplicate" for row in rows)
    false_positives = sum(row["decision"] == "not_duplicate" for row in rows)
    false_negatives = 0
    precision = true_positives / (true_positives + false_positives) if (true_positives + false_positives) else 0
    recall = true_positives / (true_positives + false_negatives) if (true_positives + false_negatives) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    if false_negatives == 0:
        recall = 0 if true_positives == 0 else 1.0
        f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0

    return render_template(
        "metrics.html",
        dataset=dataset,
        total=total,
        true_positives=true_positives,
        false_positives=false_positives,
        false_negatives=false_negatives,
        precision=precision,
        recall=recall,
        f1=f1,
    )


@app.route("/dataset/<int:dataset_id>/export")
def export_cleaned(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        records = db.execute(
            "SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)
        ).fetchall()
        duplicates = db.execute("""
            SELECT left_record_id, right_record_id
            FROM candidates
            WHERE dataset_id = ? AND decision = 'duplicate'
        """, (dataset_id,)).fetchall()

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    parent = {record["id"]: record["id"] for record in records}

    def find(record_id):
        while parent[record_id] != record_id:
            parent[record_id] = parent[parent[record_id]]
            record_id = parent[record_id]
        return record_id

    def union(left_id, right_id):
        left_root = find(left_id)
        right_root = find(right_id)
        if left_root != right_root:
            parent[right_root] = left_root

    for pair in duplicates:
        union(pair["left_record_id"], pair["right_record_id"])

    groups = {}
    for record in records:
        root = find(record["id"])
        groups.setdefault(root, []).append(record)

    kept_records = [group[0] for group in sorted(groups.values(), key=lambda group: group[0]["row_number"])]
    if not kept_records:
        flash("No records to export.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))

    data_rows = [json.loads(record["data_json"]) for record in kept_records]
    dataframe = pd.DataFrame(data_rows)

    output = io.StringIO()
    dataframe.to_csv(output, index=False)
    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8-sig")),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"cleaned_{dataset['original_filename']}",
    )


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
