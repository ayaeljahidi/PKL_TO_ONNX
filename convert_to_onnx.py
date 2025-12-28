# ===============================
# Convertir un modèle scikit-learn + vectorizer en ONNX
# ===============================

import pickle
from skl2onnx import convert_sklearn
from skl2onnx.common.data_types import StringTensorType
from sklearn.pipeline import Pipeline

# -------------------------------
# 1️⃣ Charger le modèle et le vectorizer
# -------------------------------
model_path = "model.pkl"
vectorizer_path = "vectorizer.pkl"

with open(model_path, "rb") as f:
    model = pickle.load(f)

with open(vectorizer_path, "rb") as f:
    vectorizer = pickle.load(f)

# -------------------------------
# 2️⃣ Créer une pipeline si ce n'est pas déjà une pipeline
# -------------------------------
from sklearn.pipeline import Pipeline

if not isinstance(model, Pipeline):
    pipeline = Pipeline([
        ("vectorizer", vectorizer),
        ("classifier", model)
    ])
else:
    pipeline = model

# -------------------------------
# 3️⃣ Définir l'entrée pour ONNX
# -------------------------------
# Ici on suppose une seule feature texte : "text"
initial_type = [('text', StringTensorType([None, 1]))]

# -------------------------------
# 4️⃣ Convertir la pipeline en ONNX
# -------------------------------
onnx_model = convert_sklearn(pipeline, initial_types=initial_type)

# -------------------------------
# 5️⃣ Sauvegarder le modèle ONNX
# -------------------------------
onnx_filename = "spam_model.onnx"
with open(onnx_filename, "wb") as f:
    f.write(onnx_model.SerializeToString())

print(f"✅ Modèle ONNX généré avec succès : {onnx_filename}")
