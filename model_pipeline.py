import pandas as pd

from sklearn.model_selection import train_test_split

from sklearn.ensemble import RandomForestClassifier

from sklearn.metrics import accuracy_score

from sklearn.preprocessing import StandardScaler, LabelEncoder

import joblib


def load_data(data_path="Churn_Modelling.csv"):

    data = pd.read_csv(data_path)

    return data


def prepare_data(data):

    data = data.drop(["Surname", "Geography"], axis=1)

    encoder = LabelEncoder()
    data["Gender"] = encoder.fit_transform(data["Gender"])

    data = data.dropna()

    X = data.drop(["Exited", "RowNumber", "CustomerId"], axis=1)
    y = data["Exited"]

    x_train, x_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=1
    )

    scaler = StandardScaler()

    x_train_scaled = scaler.fit_transform(x_train)
    x_test_scaled = scaler.transform(x_test)

    joblib.dump(scaler, "scaler.joblib")

    return x_train_scaled, x_test_scaled, y_train, y_test


def train_model(x_train, y_train):

    model = RandomForestClassifier(n_estimators=100, random_state=1)

    model.fit(x_train, y_train)

    return model


def evaluate_model(model, x_test, y_test):

    y_pred = model.predict(x_test)

    accuracy = accuracy_score(y_test, y_pred)

    print(f"Accuracy: {accuracy}")

    return accuracy


def save_model(model, model_path="model.joblib"):

    joblib.dump(model, model_path)

    print(f"Model saved to {model_path}")


def load_model(model_path="model.joblib"):

    model = joblib.load(model_path)

    print(f"Model loaded from {model_path}")

    return model


def predict_data(data_path="Churn_Modelling.csv"):
    # Charger les données à prédire
    data = load_data(data_path)

    # Conserver uniquement les variables utilisées à l'entraînement
    features = data.drop(
        columns=[
            "Surname",
            "Geography",
            "Exited",
            "RowNumber",
            "CustomerId",
        ],
        errors="ignore",
    ).copy()

    # Reproduire l'encodage utilisé pendant l'entraînement
    features["Gender"] = features["Gender"].map({"Female": 0, "Male": 1})

    # Vérifier les valeurs manquantes ou inconnues
    if features.isna().any().any():
        raise ValueError("Missing or invalid values in prediction data")

    if features.empty:
        raise ValueError("No observations available for prediction")

    # Charger le modèle et le scaler existants
    model = load_model()
    scaler = joblib.load("scaler.joblib")

    # Appliquer le même scaler que pendant l'entraînement
    features_scaled = scaler.transform(features)

    # Effectuer les prédictions
    predictions = model.predict(features_scaled)

    # Construire et sauvegarder les résultats
    results = data.copy()
    results["Prediction"] = predictions

    results.to_csv("predictions.csv", index=False)

    print("Predictions saved to predictions.csv")

    return results


def predict_one(model, features):
    # Charger le scaler utilisé pendant l'entraînement
    scaler = joblib.load("scaler.joblib")

    # Récupérer les colonnes dans l'ordre de l'entraînement
    columns = list(scaler.feature_names_in_)

    # Transformer les caractéristiques en DataFrame
    data = pd.DataFrame([features], columns=columns)

    # Encoder Gender comme pendant l'entraînement
    data["Gender"] = data["Gender"].map({"Female": 0, "Male": 1})

    # Appliquer la normalisation
    data_scaled = scaler.transform(data)

    # Effectuer la prédiction
    prediction = model.predict(data_scaled)

    return int(prediction[0])
