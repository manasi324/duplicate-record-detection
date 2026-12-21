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

Set a private, random secret key before starting the app. In PowerShell, for example:

```powershell
$env:SECRET_KEY = "replace-with-a-random-secret"
python app.py
```

## Matching and evaluation

Exact and normalized matching compare equality; fuzzy matching averages per-column RapidFuzz similarities, while hybrid matching weights recognized name, email, phone, and address fields and gives other selected columns equal weight. Missing values are excluded as values (and never converted to the text `"None"`). Any column in the uploaded CSV can be selected or disabled.

Blocking takes the union of name n-grams, email-local-part keys, and phone prefix/suffix keys. This avoids comparing every possible pair, but blocking can still miss duplicates. Candidate recall reports the fraction of labeled duplicate pairs present before the matching threshold is applied.

Evaluation metrics use the labeled record pairs only. Predictions for unlabeled pairs are excluded from precision and recall, and each run records how many pairs were labeled. Label the same evaluation set before running methods you intend to compare; the experiment history and CSV export preserve each run's method, threshold, mapping, metrics, and processing time.

## Research workflow

1. Upload the CSV dataset.
2. The configuration page detects every CSV header and shows it as a selectable column. Common identity columns are preselected when recognized; otherwise all columns are selected by default. Choose the fields that should be compared.
3. Label the same record-pair evaluation set under **Label ground truth**.
4. Run duplicate detection.
5. Review candidate pairs.
6. Open the metrics page to calculate precision, recall, F1-score, and the confusion matrix.
7. Compare saved runs under **Experiment history** or export them as CSV.

Ground-truth pairs are paginated in groups of 50. Keep both duplicate and non-duplicate labels in the evaluation set for meaningful precision and recall.

## Deployment note

Debug mode is disabled and the app requires `SECRET_KEY` when started directly. The app is still intended for local/research use: authentication and CSRF protection are not implemented. Before public hosting, add both, and define an upload retention/deletion policy. Uploaded CSV copies remain in `uploads/`, in addition to the records stored in SQLite.

## License

MIT License
