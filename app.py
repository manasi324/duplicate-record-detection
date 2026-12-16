    with get_db() as db:
        row = db.execute("SELECT dataset_id FROM candidates WHERE id = ?", (candidate_id,)).fetchone()
        db.execute("UPDATE candidates SET decision = ? WHERE id = ?", (decision, candidate_id))

    if request.headers.get("X-Requested-With") == "XMLHttpRequest":
        return jsonify({"success": True, "decision": decision, "candidate_id": candidate_id})

    if row:
        return redirect(url_for("candidates", dataset_id=row["dataset_id"]))
    return redirect(url_for("index"))
