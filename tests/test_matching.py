import importlib.util
import io
import json
import sqlite3
import tempfile
import unittest
from pathlib import Path

spec = importlib.util.spec_from_file_location("app", "app.py")
app_module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(app_module)


class MatchingTests(unittest.TestCase):
    def setUp(self):
        self.fields = {
            "name": "name",
            "email": "email",
            "phone": "phone",
            "address": "address",
        }

    def test_normalization_removes_case_spaces_and_punctuation(self):
        self.assertEqual(app_module.normalize_text("  Priya   Paatil! "), "priya paatil")

    def test_identical_records_receive_high_scores(self):
        left = {
            "name": "Rahul Sharma",
            "email": "rahul@example.com",
            "phone": "9876543210",
            "address": "Pune",
        }
        right = dict(left)
        scores = app_module.calculate_pair_scores(left, right, self.fields)
        self.assertGreaterEqual(scores[0], 99)
        self.assertGreaterEqual(scores[3], 99)

    def test_fuzzy_matching_detects_spelling_difference(self):
        left = {
            "name": "Priya Patil",
            "email": "priya@example.com",
            "phone": "9876501234",
            "address": "Mumbai",
        }
        right = {
            "name": "Priya Paatil",
            "email": "priya.paatil@example.com",
            "phone": "9876501234",
            "address": "Mumbai",
        }
        scores = app_module.calculate_pair_scores(left, right, self.fields)
        self.assertGreater(scores[2], 85)

    def test_missing_values_are_not_matched_as_text(self):
        scores = app_module.calculate_pair_scores(
            {"name": None, "email": None, "phone": None, "address": None},
            {"name": None, "email": None, "phone": None, "address": None},
            self.fields,
        )
        self.assertEqual(scores, (0.0, 0.0, 0.0, 0.0))

    def test_fuzzy_and_hybrid_use_different_aggregation(self):
        left = {
            "name": "Maria Smith",
            "email": "alice@example.com",
            "phone": "1111111111",
            "address": None,
        }
        right = {
            "name": "Maria Smith",
            "email": "different@example.org",
            "phone": "2222222222",
            "address": None,
        }
        scores = app_module.calculate_pair_scores(left, right, self.fields)
        self.assertNotEqual(scores[2], scores[3])

    def test_blocking_uses_multiple_keys_and_counts_candidate_recall(self):
        fields = {"name": None, "email": None, "phone": "phone", "address": None}
        records = [
            (1, {"phone": "1234567890"}),
            (2, {"phone": "9999567890"}),
            (3, {"phone": "3333444455"}),
        ]
        blocking_pairs = app_module.build_blocking_pairs(records, fields)
        self.assertIn((1, 2), blocking_pairs)
        self.assertNotIn((1, 3), blocking_pairs)

        labels = [
            {"left_record_id": 1, "right_record_id": 2, "label": "duplicate"},
            {"left_record_id": 1, "right_record_id": 3, "label": "duplicate"},
            {"left_record_id": 2, "right_record_id": 3, "label": "not_duplicate"},
        ]
        result = app_module.evaluate_pairs(
            labels,
            {(1, 2), (2, 3), (3, 4)},
            blocking_pairs,
        )
        self.assertEqual(result["labeled_count"], 3)
        self.assertEqual(result["true_positive"], 1)
        self.assertEqual(result["false_positive"], 1)
        self.assertEqual(result["false_negative"], 1)
        self.assertEqual(result["true_negative"], 0)
        self.assertEqual(result["precision"], 0.5)
        self.assertEqual(result["recall"], 0.5)
        self.assertEqual(result["candidate_recall"], 0.5)

    def test_email_and_name_keys_are_alternative_blocks(self):
        email_fields = {"name": None, "email": "email", "phone": None, "address": None}
        email_pairs = app_module.build_blocking_pairs(
            [(1, {"email": "maya@example.org"}), (2, {"email": "myaa@different.net"})],
            email_fields,
        )
        self.assertIn((1, 2), email_pairs)

        name_fields = {"name": "name", "email": None, "phone": None, "address": None}
        name_pairs = app_module.build_blocking_pairs(
            [(1, {"name": "Maya Rao"}), (2, {"name": "Mya Rao"})],
            name_fields,
        )
        self.assertIn((1, 2), name_pairs)


class WorkflowTests(unittest.TestCase):
    def setUp(self):
        self.temporary_directory = tempfile.TemporaryDirectory()
        self.database_path = app_module.DATABASE
        self.upload_directory = app_module.UPLOAD_DIR
        app_module.DATABASE = Path(self.temporary_directory.name) / "test.db"
        app_module.UPLOAD_DIR = Path(self.temporary_directory.name) / "uploads"
        app_module.UPLOAD_DIR.mkdir()
        app_module.app.config.update(TESTING=True, SECRET_KEY="test-secret")
        app_module.init_db()
        self.client = app_module.app.test_client()

        with app_module.get_db() as db:
            cursor = db.execute(
                "INSERT INTO datasets (name, original_filename) VALUES (?, ?)",
                ("Example", "example.csv"),
            )
            self.dataset_id = cursor.lastrowid
            self.record_ids = []
            rows = [
                {"name": "Maya Rao", "email": "maya@example.org", "phone": "1111222233", "address": "Pune"},
                {"name": "Maya Rao", "email": "maya@example.org", "phone": "1111222233", "address": "Pune"},
                {"name": "Zara Ali", "email": "zara@example.net", "phone": "9999888877", "address": "Delhi"},
            ]
            for row_number, row in enumerate(rows, start=1):
                result = db.execute(
                    "INSERT INTO records (dataset_id, row_number, data_json) VALUES (?, ?, ?)",
                    (self.dataset_id, row_number, json.dumps(row)),
                )
                self.record_ids.append(result.lastrowid)

    def tearDown(self):
        app_module.DATABASE = self.database_path
        app_module.UPLOAD_DIR = self.upload_directory
        self.temporary_directory.cleanup()

    def _label_pair(self, left, right, label):
        with app_module.get_db() as db:
            db.execute("""
                INSERT INTO ground_truth (dataset_id, left_record_id, right_record_id, label)
                VALUES (?, ?, ?, ?)
            """, (self.dataset_id, left, right, label))

    def _run(self, method="exact", threshold=80, **mapping):
        form = {"method": method, "threshold": str(threshold)}
        form.update(mapping)
        return self.client.post(f"/dataset/{self.dataset_id}/detect", data=form)

    def test_existing_database_schema_is_migrated(self):
        legacy_path = Path(self.temporary_directory.name) / "legacy.db"
        with sqlite3.connect(legacy_path) as db:
            db.executescript("""
                CREATE TABLE datasets (
                    id INTEGER PRIMARY KEY, name TEXT NOT NULL,
                    original_filename TEXT NOT NULL, created_at TIMESTAMP,
                    last_method TEXT, last_threshold REAL, last_processing_time REAL
                );
                CREATE TABLE candidates (
                    id INTEGER PRIMARY KEY, dataset_id INTEGER NOT NULL,
                    left_record_id INTEGER NOT NULL, right_record_id INTEGER NOT NULL,
                    exact_score REAL NOT NULL, normalized_score REAL NOT NULL,
                    fuzzy_score REAL NOT NULL, hybrid_score REAL NOT NULL,
                    decision TEXT DEFAULT 'pending'
                );
            """)

        current_path = app_module.DATABASE
        app_module.DATABASE = legacy_path
        try:
            app_module.init_db()
            with app_module.get_db() as db:
                dataset_columns = {row["name"] for row in db.execute("PRAGMA table_info(datasets)")}
                candidate_columns = {row["name"] for row in db.execute("PRAGMA table_info(candidates)")}
                run_table = db.execute(
                    "SELECT name FROM sqlite_master WHERE type = 'table' AND name = 'experiment_runs'"
                ).fetchone()
            self.assertIn("last_run_id", dataset_columns)
            self.assertIn("run_id", candidate_columns)
            self.assertIsNotNone(run_table)
        finally:
            app_module.DATABASE = current_path

    def test_runs_are_persisted_and_metrics_are_snapshotted(self):
        self._label_pair(self.record_ids[0], self.record_ids[1], "duplicate")
        self._label_pair(self.record_ids[0], self.record_ids[2], "not_duplicate")

        first_response = self._run(method="exact")
        second_response = self._run(
            method="fuzzy", threshold=90, name_column="name",
            email_column="email", phone_column="", address_column="",
        )
        self.assertEqual(first_response.status_code, 302)
        self.assertEqual(second_response.status_code, 302)

        with app_module.get_db() as db:
            runs = db.execute(
                "SELECT * FROM experiment_runs WHERE dataset_id = ? ORDER BY id",
                (self.dataset_id,),
            ).fetchall()
            candidate_count = db.execute(
                "SELECT COUNT(*) AS count FROM candidates WHERE dataset_id = ?",
                (self.dataset_id,),
            ).fetchone()["count"]
            active_run = db.execute(
                "SELECT last_run_id FROM datasets WHERE id = ?", (self.dataset_id,)
            ).fetchone()["last_run_id"]

        self.assertEqual(len(runs), 2)
        self.assertEqual(runs[0]["method"], "exact")
        self.assertEqual(runs[1]["method"], "fuzzy")
        self.assertEqual(runs[1]["labeled_count"], 2)
        self.assertEqual(runs[1]["candidate_recall"], 1.0)
        self.assertEqual(json.loads(runs[1]["field_mapping_json"])["phone"], None)
        self.assertGreater(candidate_count, 0)
        self.assertEqual(active_run, runs[1]["id"])

        history = self.client.get(f"/dataset/{self.dataset_id}/experiments")
        metrics = self.client.get(f"/dataset/{self.dataset_id}/metrics")
        export = self.client.get(f"/dataset/{self.dataset_id}/experiments.csv")
        candidates = self.client.get(f"/dataset/{self.dataset_id}/candidates")
        configuration = self.client.get(f"/dataset/{self.dataset_id}")
        self.assertEqual(history.status_code, 200)
        self.assertIn(b"2 recorded experiments", history.data)
        self.assertIn(b"2 labeled record pairs", metrics.data)
        self.assertEqual(export.mimetype, "text/csv")
        self.assertIn(b"Fuzzy score", candidates.data)
        self.assertIn(b'name="selected_columns"', configuration.data)

    def test_detect_uses_arbitrary_selected_csv_columns(self):
        with app_module.get_db() as db:
            for record_id, employee_code in zip(self.record_ids, ("EMP-17", "EMP-17", "EMP-92")):
                row = db.execute("SELECT data_json FROM records WHERE id = ?", (record_id,)).fetchone()
                data = json.loads(row["data_json"])
                data["employee_code"] = employee_code
                db.execute("UPDATE records SET data_json = ? WHERE id = ?", (json.dumps(data), record_id))

        configuration = self.client.get(f"/dataset/{self.dataset_id}")
        self.assertIn(b'value="employee_code"', configuration.data)
        response = self.client.post(
            f"/dataset/{self.dataset_id}/detect",
            data={
                "method": "exact",
                "threshold": "100",
                "column_selection_submitted": "1",
                "selected_columns": ["employee_code"],
            },
        )
        self.assertEqual(response.status_code, 302)
        with app_module.get_db() as db:
            run = db.execute(
                "SELECT * FROM experiment_runs WHERE dataset_id = ? ORDER BY id DESC LIMIT 1",
                (self.dataset_id,),
            ).fetchone()
            candidates = db.execute(
                "SELECT left_record_id, right_record_id FROM candidates WHERE run_id = ?",
                (run["id"],),
            ).fetchall()
        self.assertEqual(json.loads(run["field_mapping_json"])["selected_columns"], ["employee_code"])
        self.assertEqual(
            [(row["left_record_id"], row["right_record_id"]) for row in candidates],
            [(self.record_ids[0], self.record_ids[1])],
        )

    def test_detection_rejects_empty_column_selection(self):
        response = self.client.post(
            f"/dataset/{self.dataset_id}/detect",
            data={
                "method": "fuzzy",
                "threshold": "80",
                "column_selection_submitted": "1",
            },
        )
        self.assertEqual(response.status_code, 302)
        with app_module.get_db() as db:
            count = db.execute(
                "SELECT COUNT(*) AS count FROM experiment_runs WHERE dataset_id = ?",
                (self.dataset_id,),
            ).fetchone()["count"]
        self.assertEqual(count, 0)

    def test_ground_truth_page_is_limited_and_labels_validate_dataset(self):
        with app_module.get_db() as db:
            for row_number in range(4, 13):
                db.execute(
                    "INSERT INTO records (dataset_id, row_number, data_json) VALUES (?, ?, ?)",
                    (self.dataset_id, row_number, json.dumps({"name": f"Person {row_number}"})),
                )
        response = self.client.get(f"/dataset/{self.dataset_id}/ground-truth")
        self.assertEqual(response.status_code, 200)
        self.assertIn(b"0 of 66 pairs labeled", response.data)
        self.assertEqual(response.data.count(b'<article class="candidate">'), 50)

        label_response = self.client.post(
            f"/dataset/{self.dataset_id}/ground-truth",
            data={
                "left_id": str(self.record_ids[0]),
                "right_id": str(self.record_ids[1]),
                "label": "duplicate",
                "offset": "0",
            },
        )
        self.assertEqual(label_response.status_code, 302)
        invalid_response = self.client.post(
            f"/dataset/{self.dataset_id}/ground-truth",
            data={
                "left_id": str(self.record_ids[0]),
                "right_id": "99999",
                "label": "duplicate",
            },
        )
        self.assertEqual(invalid_response.status_code, 302)
        with app_module.get_db() as db:
            count = db.execute("SELECT COUNT(*) AS count FROM ground_truth").fetchone()["count"]
        self.assertEqual(count, 1)

    def test_upload_and_review_routes_reject_invalid_requests(self):
        upload_response = self.client.post(
            "/upload",
            data={"csv_file": (io.BytesIO(b"x"), "not-a-csv.txt")},
            content_type="multipart/form-data",
        )
        self.assertEqual(upload_response.status_code, 302)
        valid_upload = self.client.post(
            "/upload",
            data={"csv_file": (io.BytesIO(b"name,email\nAna,ana@example.com\n"), "valid.csv")},
            content_type="multipart/form-data",
        )
        self.assertEqual(valid_upload.status_code, 302)
        self.assertEqual(len(list(app_module.UPLOAD_DIR.iterdir())), 1)

        self._run()
        with app_module.get_db() as db:
            candidate_id = db.execute(
                "SELECT id FROM candidates WHERE run_id = (SELECT last_run_id FROM datasets WHERE id = ?)",
                (self.dataset_id,),
            ).fetchone()["id"]
        invalid_review = self.client.post(
            f"/candidate/{candidate_id}/invalid",
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
        self.assertEqual(invalid_review.status_code, 400)
        valid_review = self.client.post(
            f"/candidate/{candidate_id}/duplicate",
            headers={"X-Requested-With": "XMLHttpRequest"},
        )
        self.assertEqual(valid_review.status_code, 200)


if __name__ == "__main__":
    unittest.main()
