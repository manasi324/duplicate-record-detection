@app.route("/dataset/<int:dataset_id>/experiments")
def experiments(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        runs = db.execute("""
            SELECT * FROM experiments
            WHERE dataset_id = ?
            ORDER BY created_at DESC, id DESC
        """, (dataset_id,)).fetchall()

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    return render_template("experiments.html", dataset=dataset, runs=runs)


@app.route("/dataset/<int:dataset_id>/export-experiments")
def export_experiments(dataset_id):
    with get_db() as db:
        dataset = db.execute("SELECT * FROM datasets WHERE id = ?", (dataset_id,)).fetchone()
        runs = db.execute("""
            SELECT method, threshold, processing_time, candidate_count,
                   true_positive, false_positive, false_negative, true_negative,
                   precision, recall, f1_score, created_at
            FROM experiments WHERE dataset_id = ?
            ORDER BY id
        """, (dataset_id,)).fetchall()

    if not dataset:
        flash("Dataset not found.", "error")
        return redirect(url_for("index"))

    dataframe = pd.DataFrame([dict(row) for row in runs])
    output = io.StringIO()
    dataframe.to_csv(output, index=False)
    output.seek(0)

    return send_file(
        io.BytesIO(output.getvalue().encode("utf-8-sig")),
        mimetype="text/csv",
        as_attachment=True,
        download_name=f"experiment_results_{dataset['name']}.csv",
    )
