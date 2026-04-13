"""
Model Training Script
IIT Kottayam - ML DevOps Lab
Roll No: batch2_2022BCS0101
"""

import argparse
import os
import pickle
import json
import numpy as np
from sklearn.datasets import load_iris
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

ROLL_NO = "batch2_2022BCS0101"


def train(rollno=ROLL_NO):
    print(f"[{rollno}] Starting model training...")

    # Load dataset
    data = load_iris()
    X, y = data.data, data.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_train, y_train)

    # Save model
    os.makedirs("model", exist_ok=True)
    with open("model/model.pkl", "wb") as f:
        pickle.dump(model, f)

    # Save test data for evaluation
    np.save("model/X_test.npy", X_test)
    np.save("model/y_test.npy", y_test)

    print(f"[{rollno}] Model training complete. Saved to model/model.pkl")
    print(f"Output tag: {rollno}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--rollno", default=ROLL_NO)
    args = parser.parse_args()
    train(args.rollno)