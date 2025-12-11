import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, OneHotEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, accuracy_score, confusion_matrix
import matplotlib.pyplot as plt
import seaborn as sns
import numpy as np
import joblib 

# 1. Chargement des données
try:
    df = pd.read_csv('./data.csv', sep=';')
    print("Données chargées avec succès. Aperçu des 5 premières lignes :")
    print(df.head())
    print("\nInformations sur les colonnes et types de données :")
    print(df.info())
except FileNotFoundError:
    print("Erreur: Le fichier 'data.csv' n'a pas été trouvé. Assurez-vous qu'il est dans le même répertoire ou spécifiez le chemin complet.")
    exit()
except Exception as e:
    print(f"Une erreur est survenue lors du chargement des données : {e}")
    exit()


TARGET_COLUMN = 'Target'

# Vérifier si les catégories attendues sont présentes
expected_categories = ['Dropout', 'Graduate', 'Enrolled']
if not all(cat in df[TARGET_COLUMN].unique() for cat in expected_categories):
    print(f"\nAvertissement: Les catégories attendues ({expected_categories}) ne sont pas toutes présentes dans la colonne '{TARGET_COLUMN}'.")
    print("Le modèle sera entraîné sur les catégories trouvées.")

# 2. Séparation des caractéristiques (X) et de la cible (y)
X = df.drop(TARGET_COLUMN, axis=1)
y = df[TARGET_COLUMN]

# 3. Séparation des données en ensembles d'entraînement et de test
# stratify=y assure que la proportion de chaque catégorie de la cible est la même dans les ensembles d'entraînement et de test
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

print(f"\nDimensions de l'ensemble d'entraînement : {X_train.shape}")
print(f"Dimensions de l'ensemble de test : {X_test.shape}")
print(f"Distribution des catégories dans y_train :\n{y_train.value_counts(normalize=True)}")
print(f"Distribution des catégories dans y_test :\n{y_test.value_counts(normalize=True)}")

# 4. Prétraitement des données
# Identifier les colonnes numériques et catégorielles
numerical_features = X.select_dtypes(include=np.number).columns.tolist()
categorical_features = X.select_dtypes(include='object').columns.tolist()

print(f"\nCaractéristiques numériques détectées : {numerical_features}")
print(f"Caractéristiques catégorielles détectées : {categorical_features}")

# Création des transformateurs pour le prétraitement
# StandardScaler pour les caractéristiques numériques (mise à l'échelle)
# OneHotEncoder pour les caractéristiques catégorielles (conversion en numérique)
preprocessor = ColumnTransformer(
    transformers=[
        ('num', StandardScaler(), numerical_features),
        ('cat', OneHotEncoder(handle_unknown='ignore'), categorical_features)
    ],
    remainder='passthrough' # Conserve les colonnes non spécifiées (si elles existent)
)

# 5. Choix et création du pipeline du modèle
# Un pipeline combine le prétraitement et le modèle en une seule étape
model = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('classifier', RandomForestClassifier(n_estimators=100, random_state=42, class_weight='balanced'))
    # RandomForestClassifier est un bon choix pour commencer.
    # 'class_weight='balanced'' peut aider si les classes sont déséquilibrées.
    # D'autres modèles populaires incluent LogisticRegression, GradientBoostingClassifier, SVC.
])

print("\nPipeline du modèle créé :")
print(model)

# 6. Entraînement du modèle
print("\nEntraînement du modèle en cours...")
model.fit(X_train, y_train)
print("Modèle entraîné avec succès.")

# 7. Évaluation du modèle
print("\nÉvaluation du modèle sur l'ensemble de test...")
y_pred = model.predict(X_test)

# Calcul de la précision
accuracy = accuracy_score(y_test, y_pred)
print(f"\nPrécision (Accuracy) sur l'ensemble de test : {accuracy:.4f}")

# Rapport de classification détaillé (précision, rappel, F1-score par classe)
print("\nRapport de classification :")
print(classification_report(y_test, y_pred))

# Matrice de confusion
cm = confusion_matrix(y_test, y_pred, labels=model.classes_) # Spécifiez les labels pour un ordre cohérent
print("\nMatrice de confusion :")
print(cm)

# Visualisation de la matrice de confusion
plt.figure(figsize=(8, 6))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=model.classes_, yticklabels=model.classes_)
plt.xlabel('Prédiction')
plt.ylabel('Vraie Valeur')
plt.title('Matrice de Confusion')
plt.show()

# 8. Sauvegarde du modèle entraîné
model_filename = 'classification_model.joblib'
joblib.dump(model, model_filename)
print(f"\nModèle sauvegardé sous '{model_filename}'")

