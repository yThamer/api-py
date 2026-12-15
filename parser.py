import sys
import json
import re
import base64
import os
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

def clean_text(text):
    text = str(text).lower()
    text = re.sub(r'[^\w\s]', ' ', text)
    text = re.sub(r'\s+', ' ', text)
    return text.strip()

def extract_resume_text(file_path):
    text = ""
    error_msg = ""
    ext = os.path.splitext(file_path)[1].lower()
    try:
        if ext == '.pdf':
            import pypdf
            reader = pypdf.PdfReader(file_path)
            for page in reader.pages:
                t = page.extract_text()
                if t:
                    text += t + " "
        elif ext == '.docx':
            from docx import Document
            doc = Document(file_path)
            for para in doc.paragraphs:
                if para.text.strip():
                    text += para.text + " "
            for table in doc.tables:
                for row in table.rows:
                    row_text = " ".join(cell.text.strip() for cell in row.cells if cell.text.strip())
                    if row_text:
                        text += row_text + " "
        elif ext == '.doc':
            with open(file_path, 'rb') as f:
                raw = f.read()
            decoded = raw.decode('utf-8', errors='ignore')
            printable = re.findall(r'[A-Za-z0-9\u0600-\u06FF\s\.,\-\+\#]{4,}', decoded)
            text = " ".join(printable)
        else:
            error_msg = f"صيغة الملف غير مدعومة: {ext}"
    except Exception as e:
        error_msg = f"خطأ في قراءة الملف: {str(e)}"
    
    return text.strip(), error_msg

def calculate_ai_predictions(resume_text, job_criteria, file_error):
    cleaned_resume = clean_text(resume_text)
    words_count = len(cleaned_resume.split())

    if len(cleaned_resume) < 50 or words_count < 10:
        error_reason = file_error if file_error else "المحتوى قصير جداً أو غير صالح للتحليل."
        return {
            "status": "success",
            "ai_match_score": 0.0,
            "breakdown": {
                "hard_skills_score": 0.0,
                "soft_skills_score": 0.0,
                "title_score": 0.0
            },
            "advanced_predictions": {
                "creativity_index": 0.0,
                "leadership_potential": 0.0,
                "adaptability_score": 0.0,
                "ai_recommendation": f"⚠️ تنبيه النظام: المحتوى غير كافٍ للتقييم. السبب: ({error_reason}). يرجى التأكد من رفع سيرة ذاتية مكتملة."
            },
            "predicted_category": "غير كافٍ (Insufficient Content)"
        }

    model_path = os.path.join(os.path.dirname(__file__), 'trained_ai_model.pkl')
    predicted_category = "General Professional"
    
    if os.path.exists(model_path):
        try:
            model = joblib.load(model_path)
            predicted_category = model.predict([cleaned_resume])[0]
        except Exception:
            predicted_category = job_criteria.get('title', 'General')

    web_keywords = ['web developer', 'php', 'laravel', 'react', 'frontend', 'backend', 'html', 'css', 'javascript']
    web_count = sum(1 for w in web_keywords if w in cleaned_resume)
    if web_count >= 4:
        predicted_category = "Web Developer"

    data_keywords = ['data science', 'machine learning', 'artificial intelligence', 'pandas', 'scikit', 'numpy', 'matplotlib']
    data_count = sum(1 for w in data_keywords if w in cleaned_resume)
    if data_count >= 3 and predicted_category != "Data Science":
        predicted_category = "Data Scientist / AI"

    job_title = clean_text(job_criteria.get('title', ''))
    raw_hard_skills = job_criteria.get('hard_skills', '')
    raw_soft_skills = job_criteria.get('soft_skills', '')

    skills_list = [clean_text(s) for s in raw_hard_skills.split(',') if s.strip()]
    soft_list = [clean_text(s) for s in raw_soft_skills.split(',') if s.strip()]

    job_profile = f"{job_title} {raw_hard_skills} {raw_soft_skills}"

    try:
        vectorizer = TfidfVectorizer(stop_words='english', ngram_range=(1, 2))
        tfidf_matrix = vectorizer.fit_transform([cleaned_resume, job_profile])
        cosine_sim = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    except Exception:
        cosine_sim = 0.0

    skill_ratio = 0.0
    if skills_list:
        matched_skills = [s for s in skills_list if s in cleaned_resume]
        skill_ratio = len(matched_skills) / len(skills_list)
    else:
        skill_ratio = cosine_sim

    soft_ratio = 0.0
    if soft_list:
        matched_soft = [s for s in soft_list if s in cleaned_resume]
        soft_ratio = len(matched_soft) / len(soft_list)
    else:
        soft_ratio = cosine_sim

    hard_score = skill_ratio * 100
    soft_score = soft_ratio * 100
    semantic_score = cosine_sim * 100

    bonus_score = 0
    exp_years = 0
    exp_match = re.search(r'(\d+)\+?\s*(years|yrs)\s*(of)?\s*experience', cleaned_resume)
    if exp_match:
        exp_years = int(exp_match.group(1))
        bonus_score += 2.5

    education_detected = False
    if re.search(r'\b(phd|doctorate|master|msc|ms|mba|bachelor|bsc|bs|ba)\b', cleaned_resume):
        education_detected = True
        bonus_score += 2.5

    overall_score = (hard_score * 0.45) + (semantic_score * 0.35) + (soft_score * 0.15) + bonus_score
    overall_score = min(100.0, max(0.0, overall_score))

    creativity_keywords = ['design', 'create', 'innovat', 'build', 'architect', 'develop', 'solution', 'solve', 'tableau', 'power bi']
    creativity_score = min(98.0, sum(cleaned_resume.count(w) for w in creativity_keywords) * 6.0 + 20.0 if words_count > 20 else 0)

    leadership_keywords = ['lead', 'manage', 'direct', 'supervis', 'mentor', 'head', 'stakeholder', 'led', 'managed']
    leadership_score = min(98.0, sum(cleaned_resume.count(w) for w in leadership_keywords) * 7.0 + 25.0 if words_count > 20 else 0)

    adapt_keywords = ['adapt', 'agile', 'learn', 'transit', 'process', 'improvement', 'analysis']
    adapt_score = min(98.0, sum(cleaned_resume.count(w) for w in adapt_keywords) * 6.0 + 30.0 if words_count > 20 else 0)

    verdict_parts = []
    if overall_score >= 80:
        verdict_parts.append(f"مرشح استثنائي واعد جداً في مجال {predicted_category}.")
    elif overall_score >= 50:
        verdict_parts.append(f"مرشح يتمتع بأساسيات جيدة في {predicted_category}.")
    elif overall_score > 0:
        verdict_parts.append(f"متقدم يمتلك بعض المهارات في {predicted_category} ولكنها قد لا تتطابق بشكل كافٍ مع المتطلبات.")
    else:
        verdict_parts.append("البيانات المقدمة لا تسمح بتقييم دقيق للمرشح.")

    recommendation = " ".join(verdict_parts)

    return {
        "status": "success",
        "ai_match_score": round(overall_score, 2),
        "breakdown": {
            "hard_skills_score": round(hard_score, 2),
            "soft_skills_score": round(soft_score, 2),
            "title_score": round(semantic_score, 2)
        },
        "advanced_predictions": {
            "creativity_index": round(creativity_score, 2),
            "leadership_potential": round(leadership_score, 2),
            "adaptability_score": round(adapt_score, 2),
            "ai_recommendation": recommendation
        },
        "predicted_category": predicted_category
    }

def main():
    if len(sys.argv) < 3:
        return
    file_path = sys.argv[1]
    encoded_json = sys.argv[2]
    try:
        job_criteria = json.loads(base64.b64decode(encoded_json).decode('utf-8'))
        text, file_error = extract_resume_text(file_path)
        print(json.dumps(calculate_ai_predictions(text, job_criteria, file_error)))
    except Exception as e:
        print(json.dumps({"status": "error", "message": str(e)}))

if __name__ == "__main__":
    main()