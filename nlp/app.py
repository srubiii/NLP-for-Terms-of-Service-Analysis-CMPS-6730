
from flask import Flask, render_template, request
from nlp.predict import predict_clause

app = Flask(__name__)


@app.route("/", methods=["GET", "POST"])
def home():
    prediction = None
    error = None
    clause = ""
    model_name = "roberta"

    if request.method == "POST":
        clause = request.form.get("clause", "").strip()
        model_name = request.form.get("model", "roberta")

        if not clause:
            error = "Please enter a Terms of Service clause."
        else:
            try:
                prediction = predict_clause(clause, model_name)
            except Exception as exc:
                error = str(exc)

    return render_template(
        "index.html",
        prediction=prediction,
        error=error,
        clause=clause,
        model_name=model_name,
    )


def run_app():
    app.run(host="127.0.0.1", port=5000, debug=False)


if __name__ == "__main__":
    run_app()
