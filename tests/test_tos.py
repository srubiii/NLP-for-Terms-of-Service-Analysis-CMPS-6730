
import pytest
from nlp.data import map_to_single_label
from nlp.app import app
from unittest.mock import patch
from click import ClickException

from nlp.predict import (
    predict_clause,
    predict_logistic,
    predict_roberta,
    predict_deberta,
    LABELS,
)
# -------------------------
# Label Mapping Tests
# -------------------------

def test_arbitration_label():
    assert map_to_single_label([7]) == "ARBITRATION"


def test_liability_label():
    assert map_to_single_label([0]) == "LIABILITY"


def test_termination_label():
    assert map_to_single_label([1]) == "TERMINATION"


def test_modification_label():
    assert map_to_single_label([2]) == "MODIFICATION"


def test_neutral_label():
    assert map_to_single_label([3]) == "NEUTRAL"


def test_multiple_label_priority():
    assert map_to_single_label([0, 7]) == "ARBITRATION"


# -------------------------
# Flask Application Tests
# -------------------------

@pytest.fixture
def client():
    app.config["TESTING"] = True
    with app.test_client() as client:
        yield client


def test_homepage_loads(client):
    response = client.get("/")
    assert response.status_code == 200


def test_empty_clause_rejected(client):
    response = client.post(
        "/",
        data={"clause": "", "model": "roberta"}
    )
    assert response.status_code == 200
    assert b"Please enter a Terms of Service clause." in response.data

# -------------------------
# Prediction Tests
# -------------------------

def test_valid_prediction_labels():
    assert LABELS == [
        "ARBITRATION",
        "LIABILITY",
        "MODIFICATION",
        "NEUTRAL",
        "TERMINATION",
    ]


def test_empty_prediction_input():
    with pytest.raises(ClickException):
        predict_clause("")


def test_whitespace_prediction_input():
    with pytest.raises(ClickException):
        predict_clause("   ")


def test_invalid_model_name():
    with pytest.raises(ClickException):
        predict_clause("This is a test clause.", "invalid")


def test_logistic_model_selection():
    expected = {
        "model": "TF-IDF + Logistic Regression",
        "prediction": "LIABILITY",
        "confidence": 0.85,
        "scores": {"LIABILITY": 0.85},
    }

    with patch("nlp.predict.predict_logistic", return_value=expected):
        result = predict_clause("We limit our liability.", "logistic")

    assert result["model"] == "TF-IDF + Logistic Regression"
    assert result["prediction"] == "LIABILITY"


def test_roberta_model_selection():
    expected = {
        "model": "Fine-tuned RoBERTa",
        "prediction": "ARBITRATION",
        "confidence": 0.90,
        "scores": {"ARBITRATION": 0.90},
    }

    with patch("nlp.predict.predict_roberta", return_value=expected):
        result = predict_clause("All disputes require arbitration.", "roberta")

    assert result["model"] == "Fine-tuned RoBERTa"
    assert result["prediction"] == "ARBITRATION"


def test_deberta_model_selection():
    expected = {
        "model": "Zero-shot DeBERTa",
        "prediction": "MODIFICATION",
        "confidence": 0.80,
        "scores": {"MODIFICATION": 0.80},
    }

    with patch("nlp.predict.predict_deberta", return_value=expected):
        result = predict_clause("We may change these terms.", "deberta")

    assert result["model"] == "Zero-shot DeBERTa"
    assert result["prediction"] == "MODIFICATION"


def test_prediction_confidence_range():
    expected = {
        "model": "Fine-tuned RoBERTa",
        "prediction": "LIABILITY",
        "confidence": 0.85,
        "scores": {"LIABILITY": 0.85},
    }

    with patch("nlp.predict.predict_roberta", return_value=expected):
        result = predict_clause("We limit our liability.", "roberta")

    assert 0 <= result["confidence"] <= 1


def test_prediction_returns_valid_category():
    expected = {
        "model": "Fine-tuned RoBERTa",
        "prediction": "TERMINATION",
        "confidence": 0.92,
        "scores": {"TERMINATION": 0.92},
    }

    with patch("nlp.predict.predict_roberta", return_value=expected):
        result = predict_clause("We may terminate your account.", "roberta")

    assert result["prediction"] in LABELS
