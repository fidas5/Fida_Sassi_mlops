import os
import subprocess
from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

import joblib
import mlflow
import mlflow.sklearn
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd

from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    classification_report,
)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

DATA_PATH = BASE_DIR / "Churn_Modelling.csv"
MODEL_PATH = BASE_DIR / "model.pkl"
SCALER_PATH = BASE_DIR / "scaler.pkl"
PREDICTIONS_PATH = BASE_DIR / "predictions.csv"

ARTIFACTS_DIR = BASE_DIR / "artifacts"
ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

EXPERIMENT_NAME = "MLops_projet"

# Configuration du tracking uniquement.
# Ne pas appeler mlflow.set_experiment() ici :
# cela provoquerait une connexion au serveur dès l'import du module.
mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)


# ============================================================
# MLFLOW
# ============================================================

def check_mlflow_server():
    """
    Vérifie que le serveur MLflow est disponible.
    """

    health_url = f"{MLFLOW_TRACKING_URI.rstrip('/')}/health"

    try:
        with urlopen(health_url, timeout=5) as response:
            return response.status == 200

    except (URLError, TimeoutError, OSError):
        return False


def configure_mlflow():
    """
    Configure MLflow uniquement lorsque le serveur est disponible.
    """

    if not check_mlflow_server():
        raise ConnectionError(
            f"Le serveur MLflow n'est pas accessible : {MLFLOW_TRACKING_URI}\n"
            "Démarre-le avec : python3 pipeline_prefect.py --flow mlflow-start"
        )

    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)


# ============================================================
# DATA LOADING
# ============================================================

def load_data():
    """
    Charge le dataset Churn_Modelling.csv.
    """

    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {DATA_PATH}"
        )

    df = pd.read_csv(DATA_PATH)

    print(f"Dataset chargé : {df.shape[0]} lignes, {df.shape[1]} colonnes")

    return df


# ============================================================
# DATA PREPARATION
# ============================================================

def prepare_data(df):
    """
    Prépare les données pour l'entraînement.

    - Suppression de Surname et Geography.
    - Encodage de Gender.
    - Suppression des valeurs manquantes.
    - Séparation X / y.
    - Train/test split.
    - Standardisation.
    """

    data = df.copy()

    # Suppression des colonnes non utilisées
    columns_to_drop = [
        column
        for column in ["Surname", "Geography"]
        if column in data.columns
    ]

    data.drop(columns=columns_to_drop, inplace=True)

    # Encodage de Gender
    if "Gender" in data.columns:
        data["Gender"] = data["Gender"].map({
            "Female": 0,
            "Male": 1
        })

    # Suppression des lignes incomplètes
    data.dropna(inplace=True)

    # Vérification de la cible
    if "Exited" not in data.columns:
        raise ValueError(
            "La colonne cible 'Exited' est absente du dataset."
        )

    # Colonnes inutiles pour la prédiction
    columns_to_remove = [
        column
        for column in ["Exited", "RowNumber", "CustomerId"]
        if column in data.columns
    ]

    X = data.drop(columns=columns_to_remove)
    y = data["Exited"]

    # Vérification des colonnes numériques
    non_numeric_columns = X.select_dtypes(
        exclude=["number"]
    ).columns.tolist()

    if non_numeric_columns:
        raise ValueError(
            f"Colonnes non numériques restantes : {non_numeric_columns}"
        )

    # Séparation train/test
    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=1,
        stratify=y
    )

    # Standardisation
    scaler = StandardScaler()

    X_train_scaled = scaler.fit_transform(X_train)
    X_test_scaled = scaler.transform(X_test)

    # Sauvegarde du scaler
    joblib.dump(scaler, SCALER_PATH)

    print("Préparation des données terminée.")
    print(f"X_train : {X_train_scaled.shape}")
    print(f"X_test  : {X_test_scaled.shape}")

    return (
        X_train_scaled,
        X_test_scaled,
        y_train,
        y_test
    )


# ============================================================
# GIT
# ============================================================

def get_git_commit():
    """
    Récupère le hash du dernier commit Git.
    """

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=BASE_DIR,
            capture_output=True,
            text=True,
            check=True
        )

        return result.stdout.strip()

    except (subprocess.CalledProcessError, FileNotFoundError):
        return "unknown"


# ============================================================
# MODEL TRAINING
# ============================================================

def train_model(
    x_train,
    y_train,
    n_estimators=100,
    max_depth=None,
    random_state=1
):
    """
    Entraîne un Random Forest et enregistre le run dans MLflow.

    Retourne :
        model, run_id
    """

    configure_mlflow()

    model = RandomForestClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state,
        n_jobs=-1
    )

    with mlflow.start_run(
        run_name=f"rf-{n_estimators}-trees"
    ) as run:

        run_id = run.info.run_id

        # Paramètres
        mlflow.log_param("model_type", "RandomForestClassifier")
        mlflow.log_param("n_estimators", n_estimators)
        mlflow.log_param("max_depth", max_depth)
        mlflow.log_param("random_state", random_state)

        # Tags
        mlflow.set_tag("project", "MLops_projet")
        mlflow.set_tag("model", "RandomForest")
        mlflow.set_tag("git_commit", get_git_commit())

        # Entraînement
        model.fit(x_train, y_train)

        # Enregistrement du modèle dans MLflow.
        # Pickle évite l'erreur skops liée à sklearn.tree._tree.Tree.
        # Ne charge pas de modèles Pickle provenant de sources non fiables.
        mlflow.sklearn.log_model(
            sk_model=model,
            name="model",
            input_example=x_train[:5],
            serialization_format="pickle"
        )

        print(f"Modèle entraîné. Run ID : {run_id}")

    return model, run_id


# ============================================================
# MODEL EVALUATION
# ============================================================

def evaluate_model(
    model,
    x_test,
    y_test,
    run_id=None
):
    """
    Évalue le modèle et enregistre les métriques et artefacts MLflow.

    Retourne un dictionnaire contenant les métriques.
    """

    configure_mlflow()

    predictions = model.predict(x_test)

    accuracy = accuracy_score(y_test, predictions)
    precision = precision_score(
        y_test,
        predictions,
        zero_division=0
    )
    recall = recall_score(
        y_test,
        predictions,
        zero_division=0
    )
    f1 = f1_score(
        y_test,
        predictions,
        zero_division=0
    )

    metrics = {
        "accuracy": accuracy,
        "precision": precision,
        "recall": recall,
        "f1_score": f1
    }

    print("\n========== MODEL EVALUATION ==========")

    for metric_name, value in metrics.items():
        print(f"{metric_name}: {value:.4f}")

    # Rapport de classification
    report = classification_report(
        y_test,
        predictions,
        zero_division=0
    )

    report_path = ARTIFACTS_DIR / "classification_report.txt"

    with open(report_path, "w", encoding="utf-8") as file:
        file.write(report)

    # Matrice de confusion
    cm = confusion_matrix(y_test, predictions)

    plt.figure(figsize=(7, 5))
    plt.imshow(cm)
    plt.title("Confusion Matrix")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.xticks([0, 1], ["Not Exited", "Exited"])
    plt.yticks([0, 1], ["Not Exited", "Exited"])

    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            plt.text(
                j,
                i,
                str(cm[i, j]),
                ha="center",
                va="center"
            )

    plt.tight_layout()

    confusion_matrix_path = ARTIFACTS_DIR / "confusion_matrix.png"

    plt.savefig(confusion_matrix_path)
    plt.close()

    # Enregistrement dans le run d'entraînement
    if run_id:
        with mlflow.start_run(run_id=run_id):

            mlflow.log_metrics(metrics)

            mlflow.log_artifact(
                str(report_path)
            )

            mlflow.log_artifact(
                str(confusion_matrix_path)
            )

    else:
        with mlflow.start_run(
            run_name="evaluation"
        ):

            mlflow.log_metrics(metrics)

            mlflow.log_artifact(
                str(report_path)
            )

            mlflow.log_artifact(
                str(confusion_matrix_path)
            )

    print("\nRapport et matrice de confusion enregistrés.")

    return metrics


# ============================================================
# MODEL SAVING / LOADING
# ============================================================

def save_model(model, path=MODEL_PATH):
    """
    Sauvegarde le modèle localement.
    """

    path = Path(path)

    joblib.dump(model, path)

    print(f"Modèle sauvegardé : {path}")

    return str(path)


def load_model(path=MODEL_PATH):
    """
    Charge un modèle sauvegardé localement.
    """

    path = Path(path)

    if not path.exists():
        raise FileNotFoundError(
            f"Modèle introuvable : {path}"
        )

    return joblib.load(path)


# ============================================================
# PREDICTION ON DATASET
# ============================================================

def predict_data(data_path=None):
    """
    Effectue des prédictions sur un dataset.

    Le modèle et le scaler doivent déjà exister.
    """

    data_path = Path(data_path) if data_path else DATA_PATH

    if not data_path.exists():
        raise FileNotFoundError(
            f"Dataset introuvable : {data_path}"
        )

    if not SCALER_PATH.exists():
        raise FileNotFoundError(
            "Scaler introuvable. Exécute d'abord le flow train."
        )

    df = pd.read_csv(data_path)

    data = df.copy()

    # Conserver les colonnes d'origine pour le résultat
    result = df.copy()

    # Même prétraitement que pendant l'entraînement
    columns_to_drop = [
        column
        for column in ["Surname", "Geography", "Exited",
                       "RowNumber", "CustomerId"]
        if column in data.columns
    ]

    data.drop(columns=columns_to_drop, inplace=True)

    if "Gender" in data.columns:
        data["Gender"] = data["Gender"].map({
            "Female": 0,
            "Male": 1
        })

    data.dropna(inplace=True)

    scaler = joblib.load(SCALER_PATH)
    model = load_model()

    # Respecter exactement l'ordre des colonnes d'entraînement
    expected_features = list(scaler.feature_names_in_)

    data = data.reindex(columns=expected_features)

    if data.isnull().any().any():
        raise ValueError(
            "Certaines colonnes nécessaires sont absentes "
            "ou contiennent des valeurs manquantes."
        )

    X_scaled = scaler.transform(data)

    predictions = model.predict(X_scaled)

    result = result.loc[data.index].copy()
    result["Prediction"] = predictions

    result.to_csv(
        PREDICTIONS_PATH,
        index=False
    )

    print(f"Prédictions enregistrées : {PREDICTIONS_PATH}")

    return result


# ============================================================
# SINGLE PREDICTION
# ============================================================

def predict_one(input_data):
    """
    Prédit le churn pour un seul client.

    input_data doit être un dictionnaire contenant les variables
    utilisées pendant l'entraînement.
    """

    if not SCALER_PATH.exists():
        raise FileNotFoundError("Scaler introuvable.")

    scaler = joblib.load(SCALER_PATH)
    model = load_model()

    data = pd.DataFrame([input_data])

    if "Gender" in data.columns:
        data["Gender"] = data["Gender"].map({
            "Female": 0,
            "Male": 1
        })

    expected_features = list(scaler.feature_names_in_)

    data = data.reindex(columns=expected_features)

    if data.isnull().any().any():
        raise ValueError(
            "Les données fournies sont incomplètes ou contiennent "
            "des colonnes manquantes."
        )

    scaled_data = scaler.transform(data)

    prediction = model.predict(scaled_data)[0]

    return int(prediction)
