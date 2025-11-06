#!/usr/bin/env python3
"""
SMS Spam Detection using Random Forest + TF-IDF
- Expects either:
  1) 'sms_spam.csv' with columns ['label','message'] in the working directory, OR
  2) The original UCI file 'SMSSpamCollection' (tab-separated 'label \t message').
- Saves model + vectorizer to artifacts/spam_model.joblib
- Saves evaluation plots to figures/
"""

import os
import sys
import numpy as np
import pandas as pd

# --- make matplotlib safe on any machine (no GUI required) ---
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    confusion_matrix, classification_report, roc_auc_score,
    precision_recall_curve, roc_curve, average_precision_score
)

import joblib

RANDOM_STATE = 42
MODEL_OUT = "artifacts/spam_model.joblib"
FIG_ROC_PR = "figures/roc_pr_curves.png"
FIG_CM = "figures/confusion_matrix.png"


def ensure_dirs():
    os.makedirs("artifacts", exist_ok=True)
    os.makedirs("figures", exist_ok=True)


def load_dataset():
    """
    Loads dataset from either sms_spam.csv or SMSSpamCollection.
    If neither exists, creates a tiny demo dataset so the script still runs.
    """
    if os.path.exists("sms_spam.csv"):
        df = pd.read_csv("sms_spam.csv")
        if not set(["label", "message"]).issubset(df.columns):
            raise ValueError("sms_spam.csv must contain 'label' and 'message' columns.")
        return df[["label", "message"]]

    if os.path.exists("SMSSpamCollection"):
        texts, labels = [], []
        with open("SMSSpamCollection", encoding="utf-8") as f:
            for line in f:
                parts = line.rstrip("\n").split("\t", 1)
                if len(parts) == 2:
                    labels.append(parts[0])
                    texts.append(parts[1])
        return pd.DataFrame({"label": labels, "message": texts})

    # Fallback demo dataset (very small) so the pipeline runs end-to-end
    print("WARNING: No dataset found. Using a tiny built-in demo dataset.")
    demo = pd.DataFrame({
        "label": ["ham","ham","ham","spam","spam","spam","ham","spam","ham","spam"],
        "message": [
            "Are we still meeting at 5?",
            "I'll call you later.",
            "Let’s have lunch tomorrow.",
            "Congratulations! You won a $500 gift card. Click here.",
            "URGENT! Your account is locked. Verify now.",
            "You have been selected for a prize, reply YES to claim.",
            "Bring notes for the test.",
            "Lowest price meds!!! visit http://example.com",
            "Can you send the file?",
            "Earn money fast!!! Click the link."
        ]
    })
    return demo


def preprocess(df: pd.DataFrame):
    df = df.copy()
    df["label"] = (
        df["label"]
        .astype(str).str.strip().str.lower()
        .map({"ham": 0, "spam": 1})
        .astype(int)
    )
    X_text = df["message"].astype(str)
    y = df["label"].astype(int)
    return X_text, y


def vectorize_train(X_text_train, X_text_test):
    tfidf = TfidfVectorizer(
        lowercase=True,
        stop_words="english",
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98
    )
    X_train = tfidf.fit_transform(X_text_train)
    X_test = tfidf.transform(X_text_test)
    return X_train, X_test, tfidf


def train_and_evaluate(X_train, X_test, y_train, y_test):
    clf = RandomForestClassifier(
        n_estimators=300,
        random_state=RANDOM_STATE,
        n_jobs=-1,
        class_weight="balanced_subsample"
    )
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # Probabilities for AUC/PR curves
    if hasattr(clf, "predict_proba"):
        y_proba = clf.predict_proba(X_test)[:, 1]
    else:
        # fallback (rare for RF): use decision_function if ever missing
        y_proba = clf.predict_proba(X_test)[:, 1]

    print("\nConfusion Matrix:")
    cm = confusion_matrix(y_test, y_pred)
    print(cm)

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, digits=4, target_names=["ham","spam"]))

    try:
        roc_auc = roc_auc_score(y_test, y_proba)
    except Exception:
        roc_auc = float("nan")

    pr_auc = average_precision_score(y_test, y_proba)
    print(f"ROC AUC: {roc_auc:.4f}")
    print(f"PR AUC (avg precision): {pr_auc:.4f}")

    # ---- plots ----
    fpr, tpr, _ = roc_curve(y_test, y_proba)
    precision, recall, _ = precision_recall_curve(y_test, y_proba)

    plt.figure(figsize=(10, 4))
    plt.subplot(1, 2, 1)
    plt.plot(fpr, tpr)
    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title(f"ROC Curve (AUC={roc_auc:.3f})")

    plt.subplot(1, 2, 2)
    plt.plot(recall, precision)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title(f"Precision-Recall (AP={pr_auc:.3f})")
    plt.tight_layout()
    plt.savefig(FIG_ROC_PR, dpi=150)

    plt.figure(figsize=(4, 4))
    plt.imshow(cm, interpolation="nearest")
    plt.title("Confusion Matrix")
    plt.colorbar()
    ticks = np.arange(2)
    plt.xticks(ticks, ["Ham", "Spam"])
    plt.yticks(ticks, ["Ham", "Spam"])
    for i in range(2):
        for j in range(2):
            plt.text(j, i, cm[i, j], ha="center", va="center")
    plt.xlabel("Predicted label")
    plt.ylabel("True label")
    plt.tight_layout()
    plt.savefig(FIG_CM, dpi=150)

    return clf


def main():
    ensure_dirs()
    print("Loading data...")
    df = load_dataset()
    print(f"Dataset shape: {df.shape}")
    print(df["label"].value_counts())

    print("Preprocessing...")
    X_text, y = preprocess(df)

    print("Train-test split...")
    X_text_train, X_text_test, y_train, y_test = train_test_split(
        X_text, y, test_size=0.2, stratify=y if y.nunique() == 2 and len(y) > 2 else None,
        random_state=RANDOM_STATE
    )

    print("Vectorizing with TF-IDF...")
    X_train, X_test, tfidf = vectorize_train(X_text_train, X_text_test)

    print("Training model...")
    model = train_and_evaluate(X_train, X_test, y_train, y_test)

    print("Persisting model + vectorizer...")
    joblib.dump({"model": model, "vectorizer": tfidf}, MODEL_OUT)
    print(f"Saved to {MODEL_OUT}")

    print("\nDone. Figures in 'figures/' and model in 'artifacts/'.")
    print("Tip: For best results, train with the full UCI dataset or your csv.\n")


if __name__ == "__main__":
    main()
