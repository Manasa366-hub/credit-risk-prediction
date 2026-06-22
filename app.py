from flask import Flask, render_template, request
import joblib
import numpy as np

app = Flask(__name__)

model = joblib.load("models/best_model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():

    age = int(request.form["age"])
    income = float(request.form["income"])
    loan = float(request.form["loan"])
    score = int(request.form["score"])

    data = np.array([
        [age, income, loan, score]
    ])

    prediction = model.predict(data)[0]
    probability = model.predict_proba(data)[0][1]

    if prediction == 1:
        result = "🔴 High Risk"
    else:
        result = "🟢 Low Risk"

    return render_template(
        "index.html",
        prediction=result,
        probability=round(probability * 100, 2)
    )

if __name__ == "__main__":
    app.run(debug=True)