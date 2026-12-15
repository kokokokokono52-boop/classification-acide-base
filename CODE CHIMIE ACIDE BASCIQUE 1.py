import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ==========================================
# 1. Chargement des données depuis Excel
# ==========================================
fichier_excel = "acidite_basicite_classification_60.xlsx"
df = pd.read_excel(fichier_excel)

features = ["Masse_Molaire", "Concentration_M", "pKa", "pH", "Donneurs_H"]
classes = ["Acide", "Neutre", "Base"]
label_to_idx = {c: i for i, c in enumerate(classes)}

X = df[features].to_numpy(dtype=float)
y = df["Classe"].map(label_to_idx).to_numpy(dtype=int)

# ==========================================
# 2. Séparation Train (80%) et Test (20%)
# ==========================================
rng = np.random.default_rng(seed=42)
indices = np.arange(len(df))
rng.shuffle(indices)

split = int(0.8 * len(df))
idx_train, idx_test = indices[:split], indices[split:]

X_train, y_train = X[idx_train], y[idx_train]
X_test, y_test = X[idx_test], y[idx_test]

# Normalisation (Standardisation)
mean = X_train.mean(axis=0)
std = X_train.std(axis=0) + 1e-8

X_train_scaled = np.column_stack(
    [np.ones(len(X_train)), (X_train - mean) / std]
)
X_test_scaled = np.column_stack([np.ones(len(X_test)), (X_test - mean) / std])

# ==========================================
# 3. Entraînement du modèle (Softmax Regression)
# ==========================================
W = np.zeros((X_train_scaled.shape[1], len(classes)))
Y_onehot = np.eye(len(classes))[y_train]

taux_apprentissage = 0.1
iterations = 1500

for _ in range(iterations):
  logits = X_train_scaled @ W
  exp_logits = np.exp(logits - np.max(logits, axis=1, keepdims=True))
  probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
  grad = (X_train_scaled.T @ (probs - Y_onehot)) / len(X_train_scaled)
  W -= taux_apprentissage * grad

# ==========================================
# 4. Évaluation du modèle (Accuracy)
# ==========================================
test_logits = X_test_scaled @ W
y_pred = np.argmax(test_logits, axis=1)
accuracy = np.mean(y_pred == y_test) * 100

print(f"Précision du modèle (Accuracy) sur le test : {accuracy:.2f}%")

# ==========================================
# 5. Graphique (pH en fonction de pKa)
# ==========================================
plt.figure(figsize=(7, 5))
colors = {"Acide": "crimson", "Neutre": "seagreen", "Base": "royalblue"}

for c in classes:
  subset = df[df["Classe"] == c]
  plt.scatter(
      subset["pH"],
      subset["pKa"],
      label=c,
      color=colors[c],
      edgecolors="black",
      s=60,
  )

plt.title("Classification : Acide / Neutre / Base")
plt.xlabel("pH")
plt.ylabel("pKa")
plt.legend()
plt.grid(True, linestyle="--", alpha=0.5)
plt.tight_layout()
plt.figure()
classes_list = df["Classe"].unique()
data_by_class = [df[df["Classe"] == c]["pH"].dropna() for c in classes_list]
plt.boxplot(data_by_class, tick_labels=classes_list)

plt.title("Distribution du pH par classe")
plt.xlabel("Classe")
plt.ylabel("pH")
plt.tight_layout()
plt.figure()
counts = df["Classe"].value_counts()

plt.bar(counts.index, counts.values)
plt.title("Nombre de composés par classe")
plt.xlabel("Classe")
plt.ylabel("Nombre")
plt.tight_layout()
plt.show()

# ==========================================
# 6. Prédiction d'un nouveau composé
# ==========================================
print("\n--- Prédiction d'un nouveau composé ---")
valeurs = []
for col in features:
  val = float(input(f"Entrez {col} : "))
  valeurs.append(val)

x_nouveau = np.concatenate([[1.0], (np.array(valeurs, dtype=float) - mean) / std])
pred_idx = int(np.argmax(x_nouveau @ W))
print(f"\nClasse prédite : {classes[pred_idx]}")