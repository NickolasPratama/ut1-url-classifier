import re
import pickle
import nltk
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import LinearSVC
from sklearn.model_selection import cross_val_score, cross_val_predict, StratifiedKFold
from sklearn.metrics import classification_report, confusion_matrix

INPUT_CSV = "scraped_dataset.csv"
MODEL_OUT = "model_svm.pkl"
VEC_OUT = "vectorizer.pkl"

nltk.download("stopwords", quiet=True)
nltk.download("wordnet", quiet=True)

STOPWORDS = set(stopwords.words("english"))
LEMMATIZER = WordNetLemmatizer()


def clean_text(text):
    text = str(text)
    text = text.encode("ascii", "ignore").decode("ascii")
    text = re.sub(r"<[^>]+>", " ", text)
    text = re.sub(r"http\S+|www\.\S+", " ", text)
    text = re.sub(r"\d+", " ", text)
    text = re.sub(r"[^a-zA-Z\s]", " ", text)
    text = text.lower()
    tokens = [LEMMATIZER.lemmatize(w) for w in text.split() if w not in STOPWORDS and len(w) > 2]
    return " ".join(tokens)


def main():
    df = pd.read_csv(INPUT_CSV).dropna(subset=["content", "category"])
    print(f"Total data aktif dimuat: {len(df)}")
    print(df["category"].value_counts().to_string())

    print("\nMembersihkan teks...")
    df["clean_content"] = df["content"].apply(clean_text)
    df = df[df["clean_content"].str.len() > 10].copy()

    vectorizer = TfidfVectorizer(ngram_range=(1, 2), min_df=5)
    X = vectorizer.fit_transform(df["clean_content"])
    y = df["category"]
    print(f"Jumlah fitur TF-IDF (unigram & bigram): {X.shape[1]:,}")

    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    models = {
        "Multinomial Naive Bayes": MultinomialNB(),
        "KNN (k=2)": KNeighborsClassifier(n_neighbors=2),
        "SVM - LinearSVC": LinearSVC(random_state=42),
    }

    print("\n=== Hasil 5-Fold Cross-Validation ===")
    for name, model in models.items():
        scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy")
        print(f"{name:25s}: {scores.mean() * 100:.2f}% (+/- {scores.std() * 100:.2f}%)")

    best_model = LinearSVC(random_state=42)
    y_pred = cross_val_predict(best_model, X, y, cv=cv)

    print("\n=== Classification Report (LinearSVC) ===")
    print(classification_report(y, y_pred))

    labels = sorted(y.unique())
    cm = confusion_matrix(y, y_pred, labels=labels)
    plt.figure(figsize=(7, 5))
    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", xticklabels=labels, yticklabels=labels)
    plt.title("Confusion Matrix - LinearSVC")
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.tight_layout()
    plt.savefig("confusion_matrix_svm.png", dpi=150)
    print("Grafik confusion matrix disimpan ke: confusion_matrix_svm.png")

    best_model.fit(X, y)
    with open(MODEL_OUT, "wb") as f:
        pickle.dump(best_model, f)
    with open(VEC_OUT, "wb") as f:
        pickle.dump(vectorizer, f)
    print(f"Model disimpan ke {MODEL_OUT} dan vectorizer ke {VEC_OUT}")


if __name__ == "__main__":
    main()