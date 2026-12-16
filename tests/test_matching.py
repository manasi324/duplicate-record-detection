import importlib.util
import unittest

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


if __name__ == "__main__":
    unittest.main()
