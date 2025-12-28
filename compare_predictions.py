import pickle
import numpy as np
import onnxruntime as ort

# Charger modèle sklearn
model = pickle.load(open("model.pkl", "rb"))
vectorizer = pickle.load(open("vectorizer.pkl", "rb"))

# Charger modèle ONNX
session = ort.InferenceSession("spam_model.onnx", providers=["CPUExecutionProvider"])
input_name = session.get_inputs()[0].name
output_name = session.get_outputs()[0].name

# Jeu de test simple
texts = [
    "You won free money",
    "Hello how are you",
    "Claim your prize now",
    "See you tomorrow"
]

# Prédictions sklearn
X = vectorizer.transform(texts)
sk_preds = model.predict(X)

# Prédictions ONNX
onnx_preds = []
for t in texts:
    res = session.run(
        [output_name],
        {input_name: np.array([[t]], dtype=object)}
    )
    onnx_preds.append(int(res[0][0]))

# Comparaison
print("Sklearn :", sk_preds)
print("ONNX    :", onnx_preds)
print("Identiques :", np.array_equal(sk_preds, onnx_preds))
