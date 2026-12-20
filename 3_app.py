import csv
import os
import re
import pickle
import requests
from bs4 import BeautifulSoup
from flask import Flask, request, render_template_string
import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()

with open("model_svm.pkl", "rb") as f:
    model = pickle.load(f)
with open("vectorizer.pkl", "rb") as f:
    vectorizer = pickle.load(f)

app = Flask(__name__)

HTML_TEMPLATE = """
<!doctype html>
<html>
<head>
  <title>URL Detector</title>
  <style>
    body { font-family: Arial, sans-serif; background: #f4f6f9; display: flex; justify-content: center; padding-top: 60px; }
    .card { background: #fff; padding: 30px; border-radius: 10px; box-shadow: 0 2px 10px rgba(0,0,0,0.1); width: 460px; }
    h2 { text-align: center; color: #1976d2; margin-top: 0; }
    input[type=text] { width: 100%; padding: 10px; margin: 12px 0; border: 1px solid #ccc; border-radius: 6px; box-sizing: border-box; }
    button { width: 100%; padding: 10px; background: #1976d2; color: #fff; border: none; border-radius: 6px; cursor: pointer; font-size: 15px; }
    button:hover { background: #145ca8; }
    .result { background: #e3f2fd; padding: 15px; border-radius: 6px; margin-bottom: 16px; word-break: break-word; }
    .error { background: #ffebee; color: #c62828; padding: 12px; border-radius: 6px; margin-bottom: 16px; }
  </style>
</head>
<body>
  <div class="card">
    <h2>URL Detector</h2>
    {% if error %}
      <div class="error">{{ error }}</div>
    {% endif %}
    {% if result %}
      <div class="result">
        <strong>URL Name:</strong><br>{{ url }}<br><br>
        <strong>This website is included in the category:</strong><br>{{ result }}
      </div>
    {% endif %}
    <form method="post" action="/predict">
      <input type="text" name="url" placeholder="Enter URL (e.g. bunghatta.ac.id)" required>
      <button type="submit">Classificate!</button>
    </form>
  </div>
</body>
</html>
"""


def clean_text(text):
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = text.lower()
    tokens = [LEMMATIZER.lemmatize(w) for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


@app.route("/", methods=["GET"])
def home():
    return render_template_string(HTML_TEMPLATE)


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return render_template_string(HTML_TEMPLATE)

    raw_url = request.form.get("url", "").strip()
    url = raw_url if raw_url.startswith(("http://", "https://")) else "https://" + raw_url
    try:
        resp = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=8)
        soup = BeautifulSoup(resp.text, "html.parser")
        for tag in soup(["script", "style", "noscript"]):
            tag.decompose()
        title = soup.title.string.strip() if soup.title and soup.title.string else ""
        body = soup.body.get_text(separator=" ", strip=True) if soup.body else ""
        cleaned = clean_text(f"{title} {body}")
        if not cleaned:
            return render_template_string(HTML_TEMPLATE, error="Tidak ada teks yang bisa diekstrak dari URL tersebut.")
        vec = vectorizer.transform([cleaned])
        pred = model.predict(vec)[0]
        log_file = "history_prediksi.csv"
        file_exists = os.path.isfile(log_file)
        with open(log_file, "a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            if not file_exists:
              writer.writerow(["url", "predicted_category"])
            writer.writerow([raw_url, pred])
        return render_template_string(HTML_TEMPLATE, url=raw_url, result=pred)
    except Exception as e:
        return render_template_string(HTML_TEMPLATE, error=f"Gagal mengakses URL: {e}")


if __name__ == "__main__":
    app.run(debug=True)