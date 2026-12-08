from pathlib import Path
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import r2_score, root_mean_squared_error
from sklearn.model_selection import train_test_split

# 1. Charger le fichier CSV depuis le meme dossier que ce script
dossier = Path(__file__).resolve().parent
fichier_csv = dossier / "delaney-processed.csv"
df = pd.read_csv(fichier_csv)

# 2. Definir la colonne cible (la solubilite mesuree)
colonne_cible = "measured log solubility in mols per litre"

# 3. Choisir les variables explicatives numeriques (X) et la cible (y)
# Remarque : on retire ici 'ESOL predicted log solubility in mols per litre'
# pour tester une prediction basee uniquement sur les descripteurs physico-chimiques
colonnes_a_exclure = [
    colonne_cible,
    "ESOL predicted log solubility in mols per litre",
]
X = (
    df.drop(columns=colonnes_a_exclure, errors="ignore")
    .select_dtypes(include=["number"])
    .copy()
)
y = pd.to_numeric(df[colonne_cible], errors="coerce")

donnees = pd.concat([X, y], axis=1).dropna()
X = donnees[X.columns]
y = donnees[colonne_cible]

print("Variables utilisees pour predire :", list(X.columns))

# 4. Diviser les donnees : 80 % entrainement et 20 % test
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# 5. Entrainer le modele Random Forest et evaluer
modele = RandomForestRegressor(n_estimators=100, random_state=42)
modele.fit(X_train, y_train)

predictions_test = modele.predict(X_test)
print("R^2 (test) :", round(r2_score(y_test, predictions_test), 4))
print("RMSE (test) :", round(root_mean_squared_error(y_test, predictions_test), 4))
# 6. Predire la solubilite d'une nouvelle molecule via le Shell
print("\n--- Entrez les descripteurs de la molecule ---")

nouvelle_molecule = pd.DataFrame([
    {
        "Minimum Degree": float(input("Minimum Degree : ")),
        "Molecular Weight": float(input("Molecular Weight : ")),
        "Number of H-Bond Donors": float(input("Number of H-Bond Donors : ")),
        "Number of Rings": float(input("Number of Rings : ")),
        "Number of Rotatable Bonds": float(
            input("Number of Rotatable Bonds : ")
        ),
        "Polar Surface Area": float(input("Polar Surface Area : ")),
    }
])

# Garder exactement l'ordre des colonnes de X
nouvelle_molecule = nouvelle_molecule[X.columns]
solubilite_predite = modele.predict(nouvelle_molecule)[0]

print(f"\nSolubilite predite (log mol/L) : {solubilite_predite:.3f}")
