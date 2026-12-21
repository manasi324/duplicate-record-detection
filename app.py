from __future__ import annotations

import io
import json
import os
import sqlite3
import time
import unicodedata
from contextlib import contextmanager
from pathlib import Path

import pandas as pd
from flask import Flask, flash, jsonify, redirect, render_template, request, send_file, url_for
from rapidfuzz import fuzz

BASE_DIR = Path(__file__).resolve().parent
DATABASE = BASE_DIR / "duplicate_records.db"
UPLOAD_DIR = BASE_DIR / "uploads"
UPLOAD_DIR.mkdir(exist_ok=True)

app = Flask(__name__, static_folder="static", template_folder="templates")
app.config["SECRET_KEY"] = os.environ.get("SECRET_KEY")
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024


@contextmanager
def get_db():
    connection = sqlite3.connect(DATABASE)
    connection.row_factory = sqlite3.Row
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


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
            last_processing_time REAL,
            last_run_id INTEGER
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
            run_id INTEGER,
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

        CREATE TABLE IF NOT EXISTS experiment_runs (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            dataset_id INTEGER NOT NULL,
            method TEXT NOT NULL,
            threshold REAL NOT NULL,
            field_mapping_json TEXT NOT NULL,
            processing_time REAL NOT NULL,
            candidate_count INTEGER NOT NULL,
            blocking_pair_count INTEGER NOT NULL,
            labeled_count INTEGER NOT NULL,
            true_positive INTEGER NOT NULL,
            false_positive INTEGER NOT NULL,
            false_negative INTEGER NOT NULL,
            true_negative INTEGER NOT NULL,
            candidate_recall REAL,
            created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP,
            FOREIGN KEY(dataset_id) REFERENCES datasets(id)
        );
        """)
        dataset_columns = {row["name"] for row in db.execute("PRAGMA table_info(datasets)")}
        if "last_run_id" not in dataset_columns:
            db.execute("ALTER TABLE datasets ADD COLUMN last_run_id INTEGER")

        candidate_columns = {row["name"] for row in db.execute("PRAGMA table_info(candidates)")}
        if "run_id" not in candidate_columns:
            db.execute("ALTER TABLE candidates ADD COLUMN run_id INTEGER")
        db.execute("CREATE INDEX IF NOT EXISTS idx_candidates_run ON candidates(run_id)")
        db.execute("CREATE INDEX IF NOT EXISTS idx_experiment_runs_dataset ON experiment_runs(dataset_id, id)")


def normalize_text(value):
    if value is None or pd.isna(value):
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


def infer_column_kind(column):
    normalized = normalize_text(column)
    if "name" in normalized:
        return "name"
    if "email" in normalized or normalized == "mail":
        return "email"
    if any(token in normalized for token in ("phone", "mobile", "contact")):
        return "phone"
    if "address" in normalized or "city" in normalized:
        return "address"
    return "other"


def selected_columns(fields):
    if isinstance(fields, dict) and isinstance(fields.get("selected_columns"), list):
        return list(dict.fromkeys(fields["selected_columns"]))
    if isinstance(fields, dict):
        return list(dict.fromkeys(column for column in fields.values() if isinstance(column, str) and column))
    if isinstance(fields, (list, tuple)):
        return list(dict.fromkeys(column for column in fields if isinstance(column, str) and column))
    return []


def _present_value(value):
    if value is None or pd.isna(value):
        return ""
    text = str(value).strip()
    return "" if not text else text


def values_for_data(data, fields):
    return {column: _present_value(data.get(column)) for column in selected_columns(fields)}


def pair_scores(left_data, right_data, fields):
    left_values = values_for_data(left_data, fields)
    right_values = values_for_data(right_data, fields)
    weights = {"name": 0.40, "email": 0.25, "phone": 0.25, "address": 0.10}

    exact_matches = []
    normalized_matches = []
    fuzzy_matches = []

    for column in selected_columns(fields):
        left = left_values[column]
        right = right_values[column]
        if not left and not right:
            continue

        exact_matches.append(1 if left and left == right else 0)
        normalized_left = normalize_text(left) if left else ""
        normalized_right = normalize_text(right) if right else ""
        normalized_matches.append(1 if normalized_left and normalized_left == normalized_right else 0)

        fuzzy_score = (
            float(fuzz.WRatio(normalized_left, normalized_right))
            if normalized_left and normalized_right else 0.0
        )
        fuzzy_matches.append((float(fuzzy_score), weights.get(infer_column_kind(column), 1.0)))

    exact_score = sum(exact_matches) / len(exact_matches) * 100 if exact_matches else 0.0
    normalized_score = sum(normalized_matches) / len(normalized_matches) * 100 if normalized_matches else 0.0
    fuzzy_score = sum(score for score, _ in fuzzy_matches) / len(fuzzy_matches) if fuzzy_matches else 0.0
    weight_total = sum(weight for _, weight in fuzzy_matches)
    hybrid_score = (
        sum(score * weight for score, weight in fuzzy_matches) / weight_total
        if weight_total else 0.0
    )

    return exact_score, normalized_score, fuzzy_score, hybrid_score


calculate_pair_scores = pair_scores


def blocking_keys(data, fields):
    keys = set()
    for column in selected_columns(fields):
        value = _present_value(data.get(column))
        normalized = normalize_text(value)
        if not normalized:
            continue

        prefix = f"column:{column}:"
        keys.add(prefix + "value:" + normalized)
        if infer_column_kind(column) == "phone":
            digits = "".join(character for character in value if character.isdigit())
            if len(digits) >= 4:
                keys.add(prefix + "phone-prefix:" + digits[:4])
            if len(digits) >= 7:
                keys.add(prefix + "phone-suffix:" + digits[-4:])
            continue

        for token in normalized.split():
            if len(token) < 2:
                keys.add(prefix + "short:" + token)
            else:
                keys.update(
                    prefix + "bigram:" + token[index:index + 2]
                    for index in range(len(token) - 1)
                )
    return keys


def build_blocking_pairs(records, fields):
    groups = {}
    for record_id, data in records:
        for key in blocking_keys(data, fields):
            groups.setdefault(key, []).append(record_id)

    pairs = set()
    for group in groups.values():
        for index, left_id in enumerate(group):
            for right_id in group[index + 1:]:
                pairs.add(canonical_pair(left_id, right_id))
    return pairs


def evaluate_pairs(ground_truth_rows, predicted_pairs, blocking_pairs):
    true_positive = false_positive = true_negative = false_negative = 0
    labeled_duplicates = 0
    covered_duplicates = 0

    for row in ground_truth_rows:
        pair = canonical_pair(row["left_record_id"], row["right_record_id"])
        is_predicted = pair in predicted_pairs
        is_duplicate = row["label"] == "duplicate"
        if is_duplicate:
            labeled_duplicates += 1
            covered_duplicates += pair in blocking_pairs
            if is_predicted:
                true_positive += 1
            else:
                false_negative += 1
        elif is_predicted:
            false_positive += 1
        else:
            true_negative += 1

    precision = true_positive / (true_positive + false_positive) if true_positive + false_positive else 0.0
    recall = true_positive / labeled_duplicates if labeled_duplicates else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    candidate_recall = covered_duplicates / labeled_duplicates if labeled_duplicates else None
    return {
        "true_positive": true_positive,
        "false_positive": false_positive,
        "false_negative": false_negative,
        "true_negative": true_negative,
        "labeled_count": len(ground_truth_rows),
        "precision": precision,
        "recall": recall,
        "f1_score": f1,
        "candidate_recall": candidate_recall,
    }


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
        candidate_count = db.execute("""
            SELECT COUNT(*) AS count FROM candidates
            WHERE dataset_id = ? AND run_id IS (SELECT last_run_id FROM datasets WHERE id = ?)
        """, (dataset_id, dataset_id)).fetchone()["count"]
        ground_truth_count = db.execute("SELECT COUNT(*) AS count FROM ground_truth WHERE dataset_id = ?", (dataset_id,)).fetchone()["count"]
        latest_run = db.execute(
            "SELECT field_mapping_json FROM experiment_runs WHERE dataset_id = ? ORDER BY id DESC LIMIT 1",
            (dataset_id,),
        ).fetchone()

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    first_data = json.loads(records[0]["data_json"])
    columns = list(first_data.keys())
    inferred = infer_fields(columns)
    selected = selected_columns(inferred)
    if latest_run:
        saved_mapping = json.loads(latest_run["field_mapping_json"])
        if "selected_columns" in saved_mapping:
            selected = [column for column in saved_mapping["selected_columns"] if column in columns]
        else:
            selected = [column for column in saved_mapping.values() if column in columns]
    if not selected:
        selected = columns
    preview = [json.loads(record["data_json"]) for record in records[:10]]

    return render_template(
        "dataset.html", dataset=dataset, columns=columns,
        column_kinds={column: infer_column_kind(column) for column in columns},
                           preview=preview, record_count=len(records), candidate_count=candidate_count,
        ground_truth_count=ground_truth_count, selected_columns=selected,
    )


@app.route("/dataset/<int:dataset_id>/detect", methods=["POST"])
def detect(dataset_id):
    try:
        threshold = float(request.form.get("threshold", 80))
    except (TypeError, ValueError):
        flash("Threshold must be a number between 0 and 100.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))
    if not 0 <= threshold <= 100:
        flash("Threshold must be between 0 and 100.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))

    method = request.form.get("method", "hybrid")
    if method not in ("exact", "normalized", "fuzzy", "hybrid"):
        flash("Choose a valid matching method.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))

    with get_db() as db:
        dataset = db.execute("SELECT id FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        records = db.execute("SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)).fetchall()
        ground_truth_rows = db.execute(
            "SELECT left_record_id, right_record_id, label FROM ground_truth WHERE dataset_id = ?",
            (dataset_id,),
        ).fetchall()

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))
    if not records:
        flash("No records available for matching.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))

    columns = list(json.loads(records[0]["data_json"]).keys())
    requested_columns = request.form.getlist("selected_columns")
    if "column_selection_submitted" in request.form:
        selected = list(dict.fromkeys(column for column in requested_columns if column in columns))
    elif any(f"{kind}_column" in request.form for kind in ("name", "email", "phone", "address")):
        legacy_fields = infer_fields(columns)
        for kind in ("name", "email", "phone", "address"):
            posted_column = request.form.get(f"{kind}_column")
            if posted_column is not None:
                legacy_fields[kind] = posted_column if posted_column in columns else None
        selected = selected_columns(legacy_fields)
    else:
        selected = selected_columns(infer_fields(columns))
        if not selected:
            selected = columns

    if not selected:
        flash("Select at least one column to compare.", "error")
        return redirect(url_for("dataset_detail", dataset_id=dataset_id))
    fields = {
        **{
            kind: column if column in selected else None
            for kind, column in infer_fields(columns).items()
        },
        "selected_columns": selected,
    }

    started = time.perf_counter()
    data_by_id = {
        record["id"]: (record, json.loads(record["data_json"]))
        for record in records
    }
    blocking_pairs = build_blocking_pairs(
        [(record_id, data) for record_id, (record, data) in data_by_id.items()],
        fields,
    )
    candidate_values = []
    predicted_pairs = set()

    for left_id, right_id in sorted(blocking_pairs):
        left_record, left_data = data_by_id[left_id]
        right_record, right_data = data_by_id[right_id]
        exact_score, normalized_score, fuzzy_score, hybrid_score = pair_scores(left_data, right_data, fields)
        score_by_method = {
            "exact": exact_score,
            "normalized": normalized_score,
            "fuzzy": fuzzy_score,
            "hybrid": hybrid_score,
        }
        if score_by_method[method] >= threshold:
            predicted_pairs.add((left_id, right_id))
            candidate_values.append((
                left_id, right_id, exact_score, normalized_score, fuzzy_score, hybrid_score,
            ))

    evaluation = evaluate_pairs(ground_truth_rows, predicted_pairs, blocking_pairs)

    with get_db() as db:
        cursor = db.execute("""
            INSERT INTO experiment_runs (
                dataset_id, method, threshold, field_mapping_json, processing_time,
                candidate_count, blocking_pair_count, labeled_count, true_positive,
                false_positive, false_negative, true_negative, candidate_recall
            ) VALUES (?, ?, ?, ?, 0, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            dataset_id, method, threshold, json.dumps(fields), len(candidate_values),
            len(blocking_pairs), evaluation["labeled_count"], evaluation["true_positive"],
            evaluation["false_positive"], evaluation["false_negative"],
            evaluation["true_negative"], evaluation["candidate_recall"],
        ))
        run_id = cursor.lastrowid
        db.executemany("""
            INSERT INTO candidates (
                dataset_id, left_record_id, right_record_id, run_id,
                exact_score, normalized_score, fuzzy_score, hybrid_score
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?)
        """, [
            (dataset_id, left_id, right_id, run_id, exact_score, normalized_score, fuzzy_score, hybrid_score)
            for left_id, right_id, exact_score, normalized_score, fuzzy_score, hybrid_score in candidate_values
        ])
        elapsed = time.perf_counter() - started
        db.execute("UPDATE experiment_runs SET processing_time = ? WHERE id = ?", (elapsed, run_id))
        db.execute("""
            UPDATE datasets
            SET last_method = ?, last_threshold = ?, last_processing_time = ?, last_run_id = ?
            WHERE id = ?
        """, (method, threshold, elapsed, run_id, dataset_id))

    flash(f"Detected {len(candidate_values)} candidate pairs in {elapsed:.4f} seconds.", "success")
    return redirect(url_for("candidates", dataset_id=dataset_id))


@app.route("/dataset/<int:dataset_id>/candidates")
def candidates(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        active_method = dataset["last_method"] if dataset and dataset["last_method"] else "hybrid"
        active_run_id = dataset["last_run_id"] if dataset else None
        rows = db.execute("""
            SELECT c.*, l.row_number AS left_row, l.data_json AS left_data,
                   r.row_number AS right_row, r.data_json AS right_data
            FROM candidates c
            JOIN records l ON l.id = c.left_record_id
            JOIN records r ON r.id = c.right_record_id
            WHERE c.dataset_id = ? AND c.run_id IS ?
            ORDER BY CASE ?
                WHEN 'exact' THEN c.exact_score
                WHEN 'normalized' THEN c.normalized_score
                WHEN 'fuzzy' THEN c.fuzzy_score
                ELSE c.hybrid_score
            END DESC
        """, (dataset_id, active_run_id, active_method)).fetchall()

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    items = [{"id": row["id"], "left_row": row["left_row"], "right_row": row["right_row"],
              "left": json.loads(row["left_data"]), "right": json.loads(row["right_data"]),
              "exact_score": row["exact_score"], "normalized_score": row["normalized_score"],
              "fuzzy_score": row["fuzzy_score"], "hybrid_score": row["hybrid_score"],
              "active_score": row[f"{active_method}_score"],
              "decision": row["decision"]} for row in rows]
    return render_template(
        "candidates.html", dataset=dataset, candidates=items, active_method=active_method,
    )


@app.route("/candidate/<int:candidate_id>/<decision>", methods=["POST"])
def review_candidate(candidate_id, decision):
    if decision not in ("duplicate", "not_duplicate"):
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": "Invalid decision."}), 400
        flash("Invalid decision.", "error")
        return redirect(url_for("index"))
    with get_db() as db:
        row = db.execute(
            "SELECT dataset_id FROM candidates WHERE id = ?", (candidate_id,)
        ).fetchone()
        if not row:
            if request.headers.get("X-Requested-With") == "XMLHttpRequest":
                return jsonify({"success": False, "error": "Candidate not found."}), 404
            flash("Candidate not found.", "error")
            return redirect(url_for("index"))
        db.execute("UPDATE candidates SET decision = ? WHERE id = ?", (decision, candidate_id))
    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"success": True, "decision": decision, "candidate_id": candidate_id})
    return redirect(url_for("candidates", dataset_id=row["dataset_id"])) if row else redirect(url_for("index"))


@app.route("/dataset/<int:dataset_id>/ground-truth")
def ground_truth(dataset_id):
    try:
        offset = max(int(request.args.get("offset", 0)), 0)
    except ValueError:
        offset = 0
    limit = 50

    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        record_count = db.execute(
            "SELECT COUNT(*) AS count FROM records WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()["count"]
        page = db.execute("""
            SELECT l.id AS left_id, l.row_number AS left_row, l.data_json AS left_data,
                   r.id AS right_id, r.row_number AS right_row, r.data_json AS right_data,
                   g.label
            FROM records l
            JOIN records r ON r.dataset_id = l.dataset_id AND r.row_number > l.row_number
            LEFT JOIN ground_truth g
              ON g.dataset_id = l.dataset_id
             AND g.left_record_id = MIN(l.id, r.id)
             AND g.right_record_id = MAX(l.id, r.id)
            WHERE l.dataset_id = ?
            ORDER BY l.row_number, r.row_number
            LIMIT ? OFFSET ?
        """, (dataset_id, limit, offset)).fetchall()
        labeled_count = db.execute(
            "SELECT COUNT(*) AS count FROM ground_truth WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()["count"]

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    total_pairs = record_count * (record_count - 1) // 2
    items = [{
        "left_id": row["left_id"], "right_id": row["right_id"],
        "left_row": row["left_row"], "right_row": row["right_row"],
        "left": json.loads(row["left_data"]), "right": json.loads(row["right_data"]),
        "label": row["label"],
    } for row in page]
    return render_template(
        "ground_truth.html", dataset=dataset, items=items, offset=offset,
        limit=limit, total_pairs=total_pairs, labeled_count=labeled_count,
    )


@app.route("/dataset/<int:dataset_id>/ground-truth", methods=["POST"])
def save_ground_truth(dataset_id):
    try:
        left_id = int(request.form["left_id"])
        right_id = int(request.form["right_id"])
    except (KeyError, ValueError):
        flash("Select a valid pair of records.", "error")
        return redirect(url_for("ground_truth", dataset_id=dataset_id))
    label = request.form.get("label", "")
    if label not in ("duplicate", "not_duplicate"):
        if request.headers.get("X-Requested-With") == "XMLHttpRequest":
            return jsonify({"success": False, "error": "Invalid ground-truth label."}), 400
        flash("Invalid ground-truth label.", "error")
        return redirect(url_for("ground_truth", dataset_id=dataset_id))

    left_id, right_id = canonical_pair(left_id, right_id)
    with get_db() as db:
        matching_records = db.execute("""
            SELECT COUNT(*) AS count FROM records
            WHERE dataset_id = ? AND id IN (?, ?)
        """, (dataset_id, left_id, right_id)).fetchone()["count"]
        if left_id == right_id or matching_records != 2:
            flash("The selected records do not belong to this dataset.", "error")
            return redirect(url_for("ground_truth", dataset_id=dataset_id))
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
        run = db.execute(
            "SELECT * FROM experiment_runs WHERE dataset_id = ? ORDER BY id DESC LIMIT 1",
            (dataset_id,),
        ).fetchone()
        labeled_count = db.execute(
            "SELECT COUNT(*) AS count FROM ground_truth WHERE dataset_id = ?", (dataset_id,)
        ).fetchone()["count"]
    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    evaluation = {
        "precision": 0.0, "recall": 0.0, "f1_score": 0.0,
        "true_positive": 0, "false_positive": 0, "false_negative": 0,
        "true_negative": 0, "labeled_count": labeled_count,
        "candidate_recall": None,
    }
    if run:
        evaluation.update({
            "precision": _metric(run, "true_positive", "false_positive"),
            "recall": _metric(run, "true_positive", "false_negative", denominator_is_positives=True),
            "true_positive": run["true_positive"],
            "false_positive": run["false_positive"],
            "false_negative": run["false_negative"],
            "true_negative": run["true_negative"],
            "labeled_count": run["labeled_count"],
            "candidate_recall": run["candidate_recall"],
        })
        precision, recall = evaluation["precision"], evaluation["recall"]
        evaluation["f1_score"] = 2 * precision * recall / (precision + recall) if precision + recall else 0.0

    return render_template(
        "metrics.html", dataset=dataset, run=run, evaluation=evaluation,
        candidate_count=run["candidate_count"] if run else 0,
    )


def _metric(run, numerator_key, other_key, denominator_is_positives=False):
    denominator = run[numerator_key] + run[other_key]
    if denominator_is_positives:
        denominator = run["true_positive"] + run["false_negative"]
    return run[numerator_key] / denominator if denominator else 0.0


@app.route("/dataset/<int:dataset_id>/experiments")
def experiments(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        runs = db.execute(
            "SELECT * FROM experiment_runs WHERE dataset_id = ? ORDER BY id DESC",
            (dataset_id,),
        ).fetchall()
    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    items = []
    for run in runs:
        run_data = dict(run)
        field_mapping = json.loads(run["field_mapping_json"])
        if isinstance(field_mapping.get("selected_columns"), list):
            run_data["field_mapping_label"] = ", ".join(field_mapping["selected_columns"]) or "No fields selected"
        else:
            run_data["field_mapping_label"] = ", ".join(
                f"{kind}: {column}" for kind, column in field_mapping.items() if column
            ) or "No fields selected"
        precision = _metric(run, "true_positive", "false_positive")
        recall = _metric(run, "true_positive", "false_negative", denominator_is_positives=True)
        run_data["precision"] = precision
        run_data["recall"] = recall
        run_data["f1_score"] = (
            2 * precision * recall / (precision + recall) if precision + recall else 0.0
        )
        items.append(run_data)
    return render_template("experiments.html", dataset=dataset, runs=items)


@app.route("/dataset/<int:dataset_id>/experiments.csv")
def export_experiments(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        runs = db.execute(
            "SELECT * FROM experiment_runs WHERE dataset_id = ? ORDER BY id",
            (dataset_id,),
        ).fetchall()
    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    rows = []
    for run in runs:
        precision = _metric(run, "true_positive", "false_positive")
        recall = _metric(run, "true_positive", "false_negative", denominator_is_positives=True)
        rows.append({
            "run_id": run["id"], "created_at": run["created_at"],
            "method": run["method"], "threshold": run["threshold"],
            "candidate_count": run["candidate_count"],
            "blocking_pair_count": run["blocking_pair_count"],
            "candidate_recall": run["candidate_recall"],
            "labeled_count": run["labeled_count"],
            "precision": precision, "recall": recall,
            "f1_score": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
            "true_positive": run["true_positive"], "false_positive": run["false_positive"],
            "false_negative": run["false_negative"], "true_negative": run["true_negative"],
            "processing_time": run["processing_time"],
            "field_mapping": run["field_mapping_json"],
        })
    output = io.StringIO()
    pd.DataFrame(rows).to_csv(output, index=False)
    output.seek(0)
    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8-sig")), mimetype="text/csv",
        as_attachment=True, download_name=f"experiments_{Path(dataset['original_filename']).stem}.csv",
    )


@app.route("/dataset/<int:dataset_id>/export")
def export_cleaned(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        records = db.execute("SELECT * FROM records WHERE dataset_id = ? ORDER BY row_number", (dataset_id,)).fetchall()
        duplicates = db.execute("""
            SELECT left_record_id, right_record_id FROM candidates
            WHERE dataset_id = ? AND run_id IS
                (SELECT last_run_id FROM datasets WHERE id = ?)
              AND decision = 'duplicate'
        """, (dataset_id, dataset_id)).fetchall()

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
    if not app.config["SECRET_KEY"]:
        raise RuntimeError("Set the SECRET_KEY environment variable before starting the app.")
    init_db()
    app.run(debug=False)
