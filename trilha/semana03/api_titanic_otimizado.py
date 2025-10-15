from flask import Flask, request, jsonify
import joblib
import pandas as pd

app = Flask(__name__)

pipeline = joblib.load("../../dados/titanic_pipeline_otimizado.pkl")

@app.route("/")
def home():
    return jsonify({"mensagem": "API Titanic otimizada está no ar 🚀"})

@app.route("/predict", methods=["POST"])
def predict():
    try:
        data = request.get_json()
        df_input = pd.DataFrame([data])
        pred = pipeline.predict(df_input)[0]
        prob = pipeline.predict_proba(df_input)[0][1]

        resultado = {
            "sobreviveu": bool(pred),
            "probabilidade": round(float(prob), 4)
        }
        return jsonify(resultado)

    except Exception as e:
        return jsonify({"erro": str(e)}), 400

if __name__ == "__main__":
    app.run(debug=True)
