"""
Phishing Email Detection - Training & Evaluation

Pipeline:
1. Load dataset (generates a synthetic one if emails_dataset.csv is absent).
2. Extract features: TF-IDF text features + hand-crafted URL/keyword features.
3. Train/test split.
4. Train a classifier (Random Forest, compared against Logistic Regression
   and Naive Bayes).
5. Evaluate: accuracy, precision/recall/F1, confusion matrix (saved as PNG).
6. Save the trained model + vectorizers to disk with joblib for reuse.
7. Demo: classify a few brand-new example emails.
"""

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score, roc_curve,
)

from dataset_generator import generate_dataset
from feature_extraction import build_feature_pipeline, build_feature_matrix, get_all_feature_names

RANDOM_STATE = 42
OUTPUT_DIR = "outputs"
os.makedirs(OUTPUT_DIR, exist_ok=True)


def load_data():
    csv_path = "emails_dataset.csv"
    if os.path.exists(csv_path):
        df = pd.read_csv(csv_path)
    else:
        df = generate_dataset()
        df.to_csv(csv_path, index=False)
    return df


def evaluate_model(name, model, X_test, y_test):
    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, "predict_proba") else None

    acc = accuracy_score(y_test, y_pred)
    prec = precision_score(y_test, y_pred)
    rec = recall_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    auc = roc_auc_score(y_test, y_proba) if y_proba is not None else None

    print(f"\n--- {name} ---")
    print(f"Accuracy : {acc:.4f}")
    print(f"Precision: {prec:.4f}")
    print(f"Recall   : {rec:.4f}")
    print(f"F1-score : {f1:.4f}")
    if auc is not None:
        print(f"ROC-AUC  : {auc:.4f}")
    print(classification_report(y_test, y_pred, target_names=["Safe", "Phishing"]))

    return {
        "name": name, "accuracy": acc, "precision": prec,
        "recall": rec, "f1": f1, "auc": auc, "y_pred": y_pred, "y_proba": y_proba,
    }


def plot_confusion_matrix(y_test, y_pred, title, filename):
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(5.5, 4.5))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues",
        xticklabels=["Safe", "Phishing"], yticklabels=["Safe", "Phishing"],
        cbar=False,
    )
    plt.xlabel("Predicted Label")
    plt.ylabel("True Label")
    plt.title(title)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, filename), dpi=150)
    plt.close()
    return cm


def plot_model_comparison(results):
    names = [r["name"] for r in results]
    accs = [r["accuracy"] for r in results]
    f1s = [r["f1"] for r in results]

    x = np.arange(len(names))
    width = 0.35
    plt.figure(figsize=(7, 4.5))
    plt.bar(x - width / 2, accs, width, label="Accuracy", color="#4C72B0")
    plt.bar(x + width / 2, f1s, width, label="F1-score", color="#DD8452")
    plt.xticks(x, names)
    plt.ylim(0, 1.05)
    plt.ylabel("Score")
    plt.title("Model Comparison")
    plt.legend()
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "model_comparison.png"), dpi=150)
    plt.close()


def plot_feature_importance(model, feature_names, top_n=20):
    importances = model.feature_importances_
    idx = np.argsort(importances)[-top_n:]
    plt.figure(figsize=(8, 7))
    plt.barh(range(len(idx)), importances[idx], color="#55A868")
    plt.yticks(range(len(idx)), [feature_names[i] for i in idx])
    plt.xlabel("Importance")
    plt.title(f"Top {top_n} Most Important Features (Random Forest)")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, "feature_importance.png"), dpi=150)
    plt.close()


def main():
    print("Loading dataset...")
    df = load_data()
    print(f"Dataset size: {len(df)} emails "
          f"({(df.label == 1).sum()} phishing / {(df.label == 0).sum()} safe)")

    X_train_text, X_test_text, y_train, y_test = train_test_split(
        df["text"], df["label"], test_size=0.2, random_state=RANDOM_STATE, stratify=df["label"]
    )

    print("Extracting features (TF-IDF + hand-crafted heuristics)...")
    tfidf, hand_crafted = build_feature_pipeline(max_tfidf_features=500)
    X_train = build_feature_matrix(X_train_text, tfidf, hand_crafted, fit=True)
    X_test = build_feature_matrix(X_test_text, tfidf, hand_crafted, fit=False)
    feature_names = get_all_feature_names(tfidf, hand_crafted)
    print(f"Total feature dimensions: {X_train.shape[1]}")

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
        "Random Forest": RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    }

    results = []
    trained_models = {}
    for name, model in models.items():
        model.fit(X_train, y_train)
        trained_models[name] = model
        res = evaluate_model(name, model, X_test, y_test)
        results.append(res)
        plot_confusion_matrix(
            y_test, res["y_pred"], f"Confusion Matrix - {name}",
            f"confusion_matrix_{name.lower().replace(' ', '_')}.png"
        )

    plot_model_comparison(results)

    # Pick best model by F1 score as the final deployed model
    best = max(results, key=lambda r: r["f1"])
    best_model = trained_models[best["name"]]
    print(f"\n=== Best model: {best['name']} (F1={best['f1']:.4f}, Accuracy={best['accuracy']:.4f}) ===")

    if best["name"] == "Random Forest":
        plot_feature_importance(best_model, feature_names)

    # Persist model + vectorizer + feature extractor for reuse
    joblib.dump(best_model, os.path.join(OUTPUT_DIR, "best_model.joblib"))
    joblib.dump(tfidf, os.path.join(OUTPUT_DIR, "tfidf_vectorizer.joblib"))
    joblib.dump(hand_crafted, os.path.join(OUTPUT_DIR, "hand_crafted_extractor.joblib"))
    print(f"\nSaved best model and feature extractors to '{OUTPUT_DIR}/'")

    # ------------------------------------------------------------------
    # Demo on brand-new example emails
    # ------------------------------------------------------------------
    demo_emails = [
        "Urgent: Your Apple ID has been locked. Verify now at http://appleid-support-verify.xyz/login "
        "or your account will be permanently disabled within 24 hours.",
        "Hi Maria, attached is the revised budget spreadsheet for next quarter. Let me know if the "
        "numbers look right before I send it to finance. Thanks, Alex",
        "Congratulations! You've won a $1000 gift card. Click http://bit.ly/claim-prize-now and enter "
        "your card details to redeem your reward immediately!",
        "Reminder: the design review meeting is moved to 3pm today in Room B. See the updated calendar "
        "invite for details.",
    ]
    demo_X = build_feature_matrix(pd.Series(demo_emails), tfidf, hand_crafted, fit=False)
    demo_preds = best_model.predict(demo_X)
    demo_proba = best_model.predict_proba(demo_X)[:, 1] if hasattr(best_model, "predict_proba") else [None] * 4

    print("\n=== Demo predictions on new emails ===")
    for text, pred, proba in zip(demo_emails, demo_preds, demo_proba):
        label = "PHISHING" if pred == 1 else "SAFE"
        conf = f" (phishing probability: {proba:.2%})" if proba is not None else ""
        print(f"\n[{label}]{conf}\n{text[:90]}...")

    return results


if __name__ == "__main__":
    main()
