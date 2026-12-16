# Duplicate Record Detection

A Flask-based academic mini project for detecting duplicate records with exact, normalized, fuzzy, and hybrid matching techniques.

## Features

- CSV upload and preview
- Automatic field identification for name, email, phone, and address
- Exact, normalized, fuzzy, and weighted hybrid matching
- Blocking to reduce unnecessary record comparisons
- Administrator candidate review
- Cleaned CSV export
- Experimental metrics dashboard

## Setup

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
pip install -r requirements.txt
python app.py
```

Open `http://127.0.0.1:5000`.

## Research methodology

1. Upload a labeled test dataset.
2. Select the matching columns and technique.
3. Run detection using several thresholds.
4. Manually confirm or reject candidate pairs.
5. Record precision, recall, F1-score, false positives, false negatives, and processing time.
6. Export the approved cleaned dataset.

The metrics page is an initial review summary. For statistically valid recall and false-negative results, use a manually labeled ground-truth dataset that also represents pairs the matching method misses.

## License

MIT License
