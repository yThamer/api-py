import os
import tempfile
from flask import Flask, request, jsonify
from parser import extract_resume_text, calculate_ai_predictions

app = Flask(__name__)

@app.route("/health", methods=["GET"])
def health():
    return jsonify({"status": "ok"})

@app.route("/analyze", methods=["POST"])
def analyze():
    if "resume" not in request.files:
        return jsonify({"status": "error", "message": "لم يتم إرسال ملف السيرة الذاتية"}), 400

    resume_file = request.files["resume"]
    job_criteria = {
        "title": request.form.get("title", ""),
        "hard_skills": request.form.get("hard_skills", ""),
        "soft_skills": request.form.get("soft_skills", ""),
    }

    ext = os.path.splitext(resume_file.filename)[1].lower() or ".pdf"
    tmp_path = None
    try:
        with tempfile.NamedTemporaryFile(delete=False, suffix=ext) as tmp:
            resume_file.save(tmp.name)
            tmp_path = tmp.name

        text, file_error = extract_resume_text(tmp_path)
        result = calculate_ai_predictions(text, job_criteria, file_error)
        return jsonify(result)
    except Exception as e:
        return jsonify({"status": "error", "message": str(e)}), 500
    finally:
        if tmp_path and os.path.exists(tmp_path):
            try:
                os.remove(tmp_path)
            except Exception:
                pass

if __name__ == "__main__":
    port = int(os.environ.get("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
