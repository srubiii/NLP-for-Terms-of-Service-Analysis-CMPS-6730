
from pathlib import Path

import click
import joblib
import torch

from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    pipeline,
)

LABELS = [
    "ARBITRATION",
    "LIABILITY",
    "TERMINATION",
    "MODIFICATION",
    "NEUTRAL",
]

# Project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent

LOGISTIC_DIR = PROJECT_ROOT / "artifacts" / "logistic_regression"
ROBERTA_DIR = PROJECT_ROOT / "notebooks" / "roberta_unfair_tos"/ "checkpoint-692"

DEBERTA_NAME = "MoritzLaurer/DeBERTa-v3-base-mnli-fever-anli"

MAX_LENGTH = 128

# Zero-shot descriptions from your experiment
HYPOTHESIS_MAP = {
    "ARBITRATION": (
        "mandatory binding arbitration or waiving the right "
        "to sue in court or a class action"
    ),
    "LIABILITY": (
        "limiting the company's legal liability, capping damages, "
        "or disclaiming warranties"
    ),
    "TERMINATION": (
        "unilaterally terminating, suspending, or deleting a user "
        "account at the company's sole discretion"
    ),
    "MODIFICATION": (
        "unilaterally changing or updating the terms of service "
        "or features without user consent"
    ),
    "NEUTRAL": (
        "routine informational terms, definitions, copyright, "
        "or general rules that do not restrict user rights"
    ),
}

DESCRIPTION_TO_LABEL = {
    description: label
    for label, description in HYPOTHESIS_MAP.items()
}

# Cached model objects
_logistic_vectorizer = None
_logistic_model = None

_roberta_tokenizer = None
_roberta_model = None

_deberta_pipeline = None


def load_logistic():
    """Load the saved TF-IDF and Logistic Regression models."""

    global _logistic_vectorizer, _logistic_model

    if _logistic_model is None:
        vectorizer_path = LOGISTIC_DIR / "tfidf_vectorizer.joblib"
        model_path = LOGISTIC_DIR / "logistic_regression.joblib"

        if not vectorizer_path.exists() or not model_path.exists():
            raise click.ClickException(
                "Logistic Regression model files were not found. "
                "Save the trained vectorizer and classifier from "
                "your analysis.ipynb first."
            )

        _logistic_vectorizer = joblib.load(vectorizer_path)
        _logistic_model = joblib.load(model_path)

    return _logistic_vectorizer, _logistic_model


def load_roberta():
    """Load your fine-tuned RoBERTa model."""

    global _roberta_tokenizer, _roberta_model

    if _roberta_model is None:
        if not ROBERTA_DIR.exists():
            raise click.ClickException(
                f"RoBERTa model directory not found: {ROBERTA_DIR}"
            )

        _roberta_tokenizer = AutoTokenizer.from_pretrained(
            str(ROBERTA_DIR)
        )

        _roberta_model = AutoModelForSequenceClassification.from_pretrained(
            str(ROBERTA_DIR)
        )

        _roberta_model.to("cpu")
        _roberta_model.eval()

    return _roberta_tokenizer, _roberta_model


def load_deberta():
    """Load the pretrained zero-shot DeBERTa model."""

    global _deberta_pipeline

    if _deberta_pipeline is None:
        _deberta_pipeline = pipeline(
            "zero-shot-classification",
            model=DEBERTA_NAME,
            tokenizer=DEBERTA_NAME,
            device=-1,
        )

    return _deberta_pipeline


def predict_logistic(text):
    """Predict a category using TF-IDF and Logistic Regression."""

    vectorizer, model = load_logistic()

    features = vectorizer.transform([text])

    probabilities = model.predict_proba(features)[0]

    predicted_index = probabilities.argmax()
    predicted_label = str(model.classes_[predicted_index])

    scores = {
        str(class_label): float(probability)
        for class_label, probability in zip(
            model.classes_,
            probabilities,
        )
    }

    return {
        "model": "TF-IDF + Logistic Regression",
        "prediction": predicted_label,
        "confidence": float(probabilities[predicted_index]),
        "scores": scores,
    }


def predict_roberta(text):
    """Predict a category using fine-tuned RoBERTa."""

    tokenizer, model = load_roberta()

    inputs = tokenizer(
        text,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )

    with torch.no_grad():
        outputs = model(**inputs)

    probabilities = torch.softmax(outputs.logits, dim=-1)[0]

    predicted_index = int(torch.argmax(probabilities))

    scores = {
        LABELS[i]: float(probabilities[i])
        for i in range(len(LABELS))
    }

    return {
        "model": "Fine-tuned RoBERTa",
        "prediction": LABELS[predicted_index],
        "confidence": float(probabilities[predicted_index]),
        "scores": scores,
    }


def predict_deberta(text):
    """Predict a category using zero-shot DeBERTa."""

    classifier = load_deberta()

    descriptions = list(HYPOTHESIS_MAP.values())

    result = classifier(
        text,
        candidate_labels=descriptions,
        hypothesis_template="This contract clause is about {}.",
        multi_label=False,
        truncation=True,
    )

    scores = {
        DESCRIPTION_TO_LABEL[label]: float(score)
        for label, score in zip(
            result["labels"],
            result["scores"],
        )
    }

    predicted_label = DESCRIPTION_TO_LABEL[result["labels"][0]]

    return {
        "model": "Zero-shot DeBERTa",
        "prediction": predicted_label,
        "confidence": float(result["scores"][0]),
        "scores": scores,
    }


def predict_clause(text, model_name="roberta"):
    """Predict the category of a Terms of Service clause."""

    if not isinstance(text, str) or not text.strip():
        raise click.ClickException(
            "Please provide a non-empty Terms of Service clause."
        )

    model_name = model_name.lower()

    if model_name in ["logistic", "tfidf"]:
        return predict_logistic(text)

    elif model_name == "roberta":
        return predict_roberta(text)

    elif model_name in ["deberta", "zero-shot", "zeroshot"]:
        return predict_deberta(text)

    else:
        raise click.ClickException(
            "Unknown model. Choose logistic, roberta, or deberta."
        )
