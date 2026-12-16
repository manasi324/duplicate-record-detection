from __future__ import annotations

import io
import json
import os
import sqlite3
import time
import unicodedata
from pathlib import Path

import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, send_file, url_for
from rapidfuzz import fuzz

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
            original_filename TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            last_method TEXT,
            last_threshold REAL,
            last_processing_time REAL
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

        CREATE TABLE IF NOT EXISTS ground_truth (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER NOT NULL,
            left_record_id INTEGER NOT NULL,
            right_record_id INTEGER NOT NULL,
            label TEXT NOT NULL,
            UNIQUE(dataset_id, left_record_id, right_record_id),
            FOREIGN KEY(dataset_id) REFERENCES datasets(id)
        );
        """)


def normalize_text(value):
    if value is None:
        return ""
    text = unicodedata.normalize("NFKD", str(value))
    text = "".join(character for character in text if not unicodedata.combining(character))
    text = "".join(character for character in text if character.isalnum() or character.isspace())
    return " ".join(text.lower().split())


def infer_fields(columns):
    lowered = {normalize_text(column): column for column in columns}
    name = next((lowered[k] for k in lowered if "name" in k), None)
    email = next((lowered[k] for k in lowered if "email" in k or k == "mail"), None)
    phone = next((lowered[k] for k in lowered if "phone" in k or "mobile" in k or "contact" in k), None)
    address = next((lowered[k] for k in lowered if "address" in k or "city" in k), None)
    return {"name": name, "email": email, "phone": phone, "address": address}


def values_for_data(data, fields):
    return {kind: str(data.get(column, "")) if column else "" for kind, column in fields.items()}


def pair_scores(left_data, right_data, fields):
    left_values = values_for_data(left_data, fields)
    right_values = values_for_data(right_data, fields)
    weights = {"name": 0.40, "email": 0.25, "phone": 0.25, "address": 0.10}

    exact_matches = []
    normalized_matches = []
    fuzzy_matches = []

    for kind in ("name", "email", "phone", "address"):
        left = left_values[kind]
        right = right_values[kind]
        if not left and not right:
            continue

        exact_matches.append(1 if left and left == right else 0)
        normalized_left = normalize_text(left)
        normalized_right = normalize_text(right)
        normalized_matches.append(1 if normalized_left and normalized_left == normalized_right else 0)

        fuzzy_score = 100.0 if normalized_left == normalized_right else (fuzz.WRatio(normalized_left, normalized_right) if normalized_left and normalized_right else 0.0)
        fuzzy_matches.append((float(fuzzy_score), weights[kind]))

    exact_score = sum(exact_matches) / len(exact_matches) * 100 if exact_matches else 0.0
    normalized_score = sum(normalized_matches) / len(normalized_matches) * 100 if normalized_matches else 0.0
    weight_total = sum(weight for _, weight in fuzzy_matches)
    fuzzy_score = sum(score * weight for score, weight in fuzzy_matches) / weight_total if weight_total else 0.0

    return exact_score, normalized_score, fuzzy_score, fuzzy_score


calculate_pair_scores = pair_scores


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


def canonical_pair(left_id, right_id):
    return (min(left_id, right_id), max(left_id, right_id))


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
    if not file.filename.lower().endswith(".csv"):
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

    saved_path = UPLOAD_DIR / f"{int(time.time() * 1000)}_{Path(file.filename).name}"
    dataframe.to_csv(saved_path, index=False)

    with get_db() as db:
        cursor = db.execute(
            "INSERT INTO datasets (name, original_filename) VALUES (?, ?)",
            (file.filename.rsplit(".", 1)[0], file.filename),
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
        records = db.execute("SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)).fetchall()
        candidate_count = db.execute("SELECT COUNT(*) AS count FROM candidates WHERE dataset_id = ?", (dataset_id,)).fetchone()["count"]
        ground_truth_count = db.execute("SELECT COUNT(*) AS count FROM ground_truth WHERE dataset_id = ?", (dataset_id,)).fetchone()["count"]

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    first_data = json.loads(records[0]["data_json"])
    columns = list(first_data.keys())
    fields = infer_fields(columns)
    preview = [json.loads(record["data_json"]) for record in records[:10]]

    return render_template("dataset.html", dataset=dataset, columns=columns, fields=fields,
                           preview=preview, record_count=len(records), candidate_count=candidate_count,
                           ground_truth_count=ground_truth_count)


@app.route("/dataset/<int:dataset_id>/detect", methods=["POST"])
def detect(dataset_id):
    threshold = float(request.form.get("threshold", 80))
    method = request.form.get("method", "hybrid")

    with get_db() as db:
        db.execute("DELETE FROM candidates WHERE dataset_id = ?", (dataset_id,))
        records = db.execute("SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)).fetchall()

    if not records:
        flash("No records available for matching.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))

    columns = list(json.loads(records[0]["data_json"]).keys())
    fields = infer_fields(columns)
    for kind in ("name", "email", "phone", "address"):
        posted_column = request.form.get(f"{kind}_column")
        fields[kind] = posted_column if posted_column in columns else None

    groups = {}
    for record in records:
        data = json.loads(record["data_json"])
        groups.setdefault(blocking_key(data, fields), []).append((record, data))

    candidate_pairs = 0
    started = time.perf_counter()

    with get_db() as db:
        for group in groups.values():
            for index, (left_record, left_data) in enumerate(group):
                for right_record, right_data in group[index + 1:]:
                    exact_score, normalized_score, fuzzy_score, hybrid_score = pair_scores(left_data, right_data, fields)
                    score_by_method = {"exact": exact_score, "normalized": normalized_score,
                                       "fuzzy": fuzzy_score, "hybrid": hybrid_score}
                    if score_by_method[method] >= threshold:
                        db.execute("""
                            INSERT INTO candidates (
                                dataset_id, left_record_id, right_record_id,
                                exact_score, normalized_score, fuzzy_score, hybrid_score
                            ) VALUES (?, ?, ?, ?, ?, ?, ?)
                        """, (dataset_id, left_record["id"], right_record["id"],
                              exact_score, normalized_score, fuzzy_score, hybrid_score))
                        candidate_pairs += 1

        elapsed = time.perf_counter() - started
        db.execute("""
            UPDATE datasets SET last_method = ?, last_threshold = ?, last_processing_time = ?
            WHERE id = ?
        """, (method, threshold, elapsed, dataset_id))

    flash(f"Detected {candidate_pairs} candidate pairs in {elapsed:.4f} seconds.", "success")
    return redirect(url_for("candidates", dataset_id=dataset_id))


@app.route("/dataset/<int:dataset_id>/candidates")
def candidates(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        rows = db.execute("""
            SELECT c.*, l.row_number AS left_row, l.data_json AS left_data,
                   r.row_number AS right_row, r.data_json AS right_data
            FROM candidates c
            JOIN records l ON l.id = c.left_record_id
            JOIN records r ON r.id = c.right_record_id
            WHERE c.dataset_id = ? ORDER BY c.hybrid_score DESC
        """, (dataset_id,)).fetchall()

    items = [{"id": row["id"], "left_row": row["left_row"], "right_row": row["right_row"],
              "left": json.loads(row["left_data"]), "right": json.loads(row["right_data"]),
              "exact_score": row["exact_score"], "normalized_score": row["normalized_score"],
              "fuzzy_score": row["fuzzy_score"], "hybrid_score": row["hybrid_score"],
              "decision": row["decision"]} for row in rows]
    return render_template("candidates.html", dataset=dataset, candidates=items)


@app.route("/candidate/<int:candidate_id>/<decision>", methods=["POST"])
def review_candidate(candidate_id, decision):
    if decision not in ("duplicate", "not_duplicate"):
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": "Invalid decision."}), 400
        flash("Invalid decision.", "error")
        return redirect(url_for("index"))
    with get_db() as db:
        row = db.execute("SELECT dataset_id FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        db.execute("UPDATE candidates SET decision = ? WHERE id = ?", (decision, candidate_id))
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"success": True, "decision": decision, "candidate_id": candidate_id})
    return redirect(url_for("candidates", dataset_id=row["dataset_id"])) if row else redirect(url_for("index"))


@app.route("/dataset/<int:dataset_id>/ground-truth")
def ground_truth(dataset_id):
    offset = max(int(request.args.get("offset", 0)), 0)
    limit = 50

    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        records = db.execute("SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)).fetchall()
        existing = db.execute("SELECT * FROM ground_truth WHERE dataset_id = ?", (dataset_id,)).fetchall()

    labels = {canonical_pair(row["left_record_id"], row["right_record_id"]): row["label"] for row in existing}
    all_pairs = [(records[i], records[j]) for i in range(len(records)) for j in range(i + 1, len(records))]
    total_pairs = len(all_pairs)

    items = []
    for left_record, right_record in all_pairs[offset:offset + limit]:
        pair = canonical_pair(left_record["id"], right_record["id"])
        items.append({
            "left_id": left_record["id"], "right_id": right_record["id"],
            "left_row": left_record["row_number"], "right_row": right_record["row_number"],
            "left": json.loads(left_record["data_json"]), "right": json.loads(right_record["data_json"]),
            "label": labels.get(pair),
        })

    return render_template("ground_truth.html", dataset=dataset, items=items, offset=offset,
                           limit=limit, total_pairs=total_pairs, labeled_count=len(labels))


@app.route("/dataset/<int:dataset_id>/ground-truth", methods=["POST"])
def save_ground_truth(dataset_id):
    left_id = int(request.form["left_id"])
    right_id = int(request.form["right_id"])
    label = request.form["label"]
    if label not in ("duplicate", "not_duplicate"):
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": "Invalid ground-truth label."}), 400
        flash("Invalid ground-truth label.", "error")
        return redirect(url_for("ground_truth", dataset_id=dataset_id))

    left_id, right_id = canonical_pair(left_id, right_id)
    with get_db() as db:
        db.execute("""
            INSERT INTO ground_truth (dataset_id, left_record_id, right_record_id, label)
            VALUES (?, ?, ?, ?)
            ON CONFLICT(dataset_id, left_record_id, right_record_id)
            DO UPDATE SET label = excluded.label
        """, (dataset_id, left_id, right_id, label))

    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"success": True, "label": label})
    return redirect(url_for("ground_truth", dataset_id=dataset_id, offset=request.form.get("offset", 0)))


@app.route("/dataset/<int:dataset_id>/metrics")
def metrics(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        ground_truth_rows = db.execute("SELECT * FROM ground_truth WHERE dataset_id = ?", (dataset_id,)).fetchall()
        candidate_rows = db.execute("SELECT left_record_id, right_record_id FROM candidates WHERE dataset_id = ?", (dataset_id,)).fetchall()

    predicted = {canonical_pair(row["left_record_id"], row["right_record_id"]) for row in candidate_rows}
    true_positive = false_positive = true_negative = false_negative = 0

    for row in ground_truth_rows:
        pair = canonical_pair(row["left_record_id"], row["right_record_id"])
        is_predicted = pair in predicted
        if row["label"] == "duplicate" and is_predicted:
            true_positive += 1
        elif row["label"] != "duplicate" and is_predicted:
            false_positive += 1
        elif row["label"] == "duplicate" and not is_predicted:
            false_negative += 1
        else:
            true_negative += 1

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / (true_positive + false_negative) if true_positive + false_negative else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return render_template("metrics.html", dataset=dataset, precision=precision, recall=recall, f1=f1,
                           true_positive=true_positive, false_positive=false_positive,
                           false_negative=false_negative, true_negative=true_negative,
                           labeled_count=len(ground_truth_rows), candidate_count=len(predicted))


@app.route("/dataset/<int:dataset_id>/export")
def export_cleaned(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        records = db.execute("SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)).fetchall()
        duplicates = db.execute("SELECT left_record_id, right_record_id FROM candidates WHERE dataset_id = ? AND decision = 'duplicate'", (dataset_id,)).fetchall()

    parent = {record["id"]: record["id"] for record in records}

    def find(record_id):
        if parent[record_id] != record_id:
            parent[record_id] = find(parent[record_id])
        return parent[record_id]

    def union(left_id, right_id):
        left_root, right_root = find(left_id), find(right_id)
        if left_root != right_root:
            parent[right_root] = left_root

    for pair in duplicates:
        union(pair["left_record_id"], pair["right_record_id"])

    groups = {}
    for record in records:
        groups.setdefault(find(record["id"]), []).append(record)

    kept = [group[0] for group in sorted(groups.values(), key=lambda group: group[0]["row_number"])]
    dataframe = pd.DataFrame([json.loads(record["data_json"]) for record in kept])

    output = io.StringIO()
    dataframe.to_csv(output, index=False)
    output.seek(0)
    return send_file(io.BytesIO(output.getvalue().encode("utf-8-sig")), mimetype="text/csv",
                     as_attachment=True, download_name=f"cleaned_{dataset['original_filename']}")


if __name__ == "__main__":
    init_db()
    app.run(debug=True)
