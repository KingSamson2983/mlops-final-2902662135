
import pytest

from sklearn.model_selection import train_test_split
from sklearn.metrics import f1_score

from train import load_data, train_model


@pytest.fixture(scope="module")
def dataset():
    X, y = load_data()
    return X, y


@pytest.fixture(scope="module")
def trained_model(dataset):
    X, y = dataset

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        stratify=y,
        random_state=42
    )

    model = train_model(X_train, y_train)

    return model, X_test, y_test


def test_data_shape(dataset):
    X, y = dataset

    assert X.shape[1] == 5
    assert len(X) == 10000


def test_no_missing_values(dataset):
    X, y = dataset

    assert X.isnull().sum().sum() == 0
    assert y.isnull().sum() == 0


def test_predictions(trained_model):
    model, X_test, y_test = trained_model

    y_pred = model.predict(X_test)

    assert len(y_pred) == len(X_test)
    assert set(y_pred).issubset({0, 1})


def test_f1_score(trained_model):
    model, X_test, y_test = trained_model

    y_pred = model.predict(X_test)

    score = f1_score(y_test, y_pred)

    assert score >= 0.70, f"F1 score is too low: {score}"
