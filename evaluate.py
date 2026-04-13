"""
Model Evaluation & Metrics Generation
IIT Kottayam - ML DevOps Lab
Roll No: batch2_2022BCS0101
"""

import argparse
import pickle
import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
)

ROLL_NO = "batch2_2022BCS0101"


def evaluate(rollno=ROLL_NO):
    print(f"[{rollno}] Starting model evaluation...")

    # Load model and test data
    with open("model/model.pkl", "rb") as f:
        model = pickle.load(f)

    X_test = np.load("model/X_test.npy")
    y_test = np.load("model/y_test.npy")

    # Predictions
    y_pred = model.predict(X_test)

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    report = classification_report(y_test, y_pred,
                                   target_names=["setosa", "versicolor", "virginica"])
    cm = confusion_matrix(y_test, y_pred)

    # Build output
    output_lines = [
        "=" * 55,
        f"  ML Model Evaluation Metrics",
        f"  Roll No : {rollno}",
        "=" * 55,
        f"  Accuracy : {accuracy * 100:.2f}%",
        "-" * 55,
        "  Classification Report:",
        report,
        "-" * 55,
        "  Confusion Matrix:",
        str(cm),
        "=" * 55,
        f"  batch2_2022BCS0101",
        "=" * 55,
    ]

    metrics_text = "\n".join(output_lines)
    print(metrics_text)

    # Save metrics file (named with roll number as required)
    metrics_filename = f"metrics_{rollno}.txt"
    with open(metrics_filename, "w") as f:
        f.write(metrics_text)

    print(f"\n[{rollno}] Metrics saved to {metrics_filename}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollno", default=ROLL_NO)
    args = parser.parse_args()
    evaluate(args.rollno)