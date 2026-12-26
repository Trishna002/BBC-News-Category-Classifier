"""Clean the data, compare models with cross-validation, save the final pipeline."""
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.naive_bayes import MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import make_pipeline
from sklearn.svm import LinearSVC
from sklearn.tree import DecisionTreeClassifier


def load_clean(path="bbc_news_text.csv"):
    """Drop empty rows and articles that share their first 200 characters."""
    df = pd.read_csv(path).dropna(subset=["text", "labels"])
    df["text"] = df["text"].str.strip()
    df = df[df["text"] != ""]
    return df[~df["text"].str[:200].duplicated()].reset_index(drop=True)


def build(model):
    # Inside a pipeline, TF-IDF is fitted on training folds only (no leakage).
    return make_pipeline(TfidfVectorizer(stop_words="english", max_features=5000), model)


MODELS = {
    "Logistic Regression": LogisticRegression(max_iter=2000),
    "Linear SVM": LinearSVC(),
    "Naive Bayes": MultinomialNB(),
    "KNN (cosine)": KNeighborsClassifier(n_neighbors=5, metric="cosine"),
    "Decision Tree": DecisionTreeClassifier(max_depth=30, random_state=42),
}

if __name__ == "__main__":
    df = load_clean()
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    rows = []
    for name, model in MODELS.items():
        s = cross_val_score(build(model), df["text"], df["labels"], cv=cv, scoring="f1_macro")
        rows.append({"model": name, "macro_f1": s.mean().round(4), "std": s.std().round(4)})
    results = pd.DataFrame(rows).sort_values("macro_f1", ascending=False)
    results.to_csv("results.csv", index=False)
    print(f"{len(df)} articles after cleaning\n{results.to_string(index=False)}")
    # Logistic Regression is used in the app because it gives class probabilities.
    joblib.dump(build(MODELS["Logistic Regression"]).fit(df["text"], df["labels"]), "model.joblib")
