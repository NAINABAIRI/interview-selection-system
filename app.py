from flask import Flask, render_template, request
import os
import re
from werkzeug.utils import secure_filename
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

app = Flask(__name__)

UPLOAD_FOLDER = "uploads"
app.config["UPLOAD_FOLDER"] = UPLOAD_FOLDER

if not os.path.exists(UPLOAD_FOLDER):
    os.makedirs(UPLOAD_FOLDER)


# ------------------------------
# Utility Functions
# ------------------------------

def extract_text(file_path):
    with open(file_path, "r", errors="ignore") as f:
        return f.read().lower()


def semantic_similarity(job_desc, resume_text):
    vectorizer = TfidfVectorizer(stop_words="english")
    vectors = vectorizer.fit_transform([job_desc, resume_text])
    similarity = cosine_similarity(vectors[0:1], vectors[1:2])[0][0]
    return round(similarity * 100, 2)


def extract_experience(text):
    matches = re.findall(r"(\d+)\s+years", text)
    if matches:
        return max([int(x) for x in matches])
    return 0


def weighted_skill_analysis(job_desc, resume_text):
    job_words = set(job_desc.lower().split())
    resume_words = set(resume_text.lower().split())

    matched = job_words.intersection(resume_words)
    missing = job_words - resume_words

    important_skills = {
        "python", "machine", "learning",
        "sql", "deep", "aws",
        "docker", "neural"
    }

    weight_score = 0
    total_weight = 0

    for skill in job_words:
        if skill in important_skills:
            total_weight += 2
            if skill in matched:
                weight_score += 2
        else:
            total_weight += 1
            if skill in matched:
                weight_score += 1

    if total_weight == 0:
        return 0, list(matched), list(missing)

    weighted_percentage = (weight_score / total_weight) * 100

    return round(weighted_percentage, 2), list(matched), list(missing)


def calculate_probability(semantic_score, weighted_score, experience):
    probability = (
        0.5 * semantic_score +
        0.3 * weighted_score +
        0.2 * (experience * 10)
    )

    if probability > 100:
        probability = 100

    return round(probability, 2)


def check_fit(probability):
    if probability >= 65:
        return "Fit"
    return "Not Fit"


# ------------------------------
# Routes
# ------------------------------

@app.route("/")
def index():
    return render_template("index.html")


@app.route("/upload", methods=["POST"])
def upload():
    job_desc = request.form["job_desc"]
    files = request.files.getlist("resumes")

    rankings = []

    for file in files:
        if file.filename == "":
            continue

        filename = secure_filename(file.filename)
        file_path = os.path.join(app.config["UPLOAD_FOLDER"], filename)
        file.save(file_path)

        resume_text = extract_text(file_path)

        semantic_score = semantic_similarity(job_desc, resume_text)
        weighted_score, matched_skills, missing_skills = weighted_skill_analysis(job_desc, resume_text)
        experience = extract_experience(resume_text)

        probability = calculate_probability(
            semantic_score,
            weighted_score,
            experience
        )

        fit_status = check_fit(probability)

        rankings.append({
            "name": filename,
            "semantic": semantic_score,
            "weighted": weighted_score,
            "experience": experience,
            "probability": probability,
            "matched_skills": matched_skills[:5],
            "missing_skills": missing_skills[:5],
            "fit": fit_status
        })

    rankings = sorted(rankings, key=lambda x: x["probability"], reverse=True)

    return render_template(
        "dashboard.html",
        rankings=rankings
    )


if __name__ == "__main__":
    app.run(debug=True)