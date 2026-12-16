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
