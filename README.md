# Duplicate Record Detection

A Flask-based academic mini project for detecting duplicate records with exact, normalized, fuzzy, and hybrid matching techniques.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Research workflow

1. Upload the CSV dataset.
2. Label record pairs under **Label ground truth**.
3. Select a matching method and threshold.
4. Run duplicate detection.
5. Review candidate pairs.
6. Open the metrics page to calculate precision, recall, F1-score, and the confusion matrix.
7. Repeat experiments and record the last run's method, threshold, and processing time.

Ground-truth labels must cover both duplicate and non-duplicate pairs. Metrics only calculate over labeled pairs.

## License

MIT License
