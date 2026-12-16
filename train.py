import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

def load_data():
    # Load and prepare dataset
    df = pd.read_csv("data/ai4i2020.csv")

    # Your feature selection and target code
    # ...

    return X, y


def train_model(X_train, y_train):
    model = RandomForestClassifier(
        n_estimators=YOUR_BEST_N_ESTIMATORS,
        max_depth=YOUR_BEST_MAX_DEPTH,
        random_state=42
    )

    model.fit(X_train, y_train)

    return model

model = RandomForestClassifier(
    n_estimators=100,
    max_depth=6,
    random_state=42
)
