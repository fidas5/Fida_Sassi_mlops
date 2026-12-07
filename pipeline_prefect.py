import argparse
import os
import signal
import subprocess
import sys
import time

from pathlib import Path
from urllib.request import urlopen
from urllib.error import URLError

from prefect import flow, task

from model_pipeline import (
    load_data,
    prepare_data,
    train_model,
    evaluate_model,
    save_model,
    load_model,
    predict_data,
    check_mlflow_server,
)


# ============================================================
# CONFIGURATION
# ============================================================

BASE_DIR = Path(__file__).resolve().parent

MLFLOW_TRACKING_URI = os.getenv(
    "MLFLOW_TRACKING_URI",
    "http://127.0.0.1:5000"
)

MLFLOW_HOST = "0.0.0.0"
MLFLOW_PORT = 5000

MLFLOW_PID_FILE = BASE_DIR / ".mlflow_server.pid"
MLFLOW_LOG_FILE = BASE_DIR / "mlflow.log"

API_HOST = "0.0.0.0"
API_PORT = 8000


# ============================================================
# UTILITAIRES
# ============================================================

def is_mlflow_healthy():
    """
    Vérifie la disponibilité du serveur MLflow.
    """

    try:
        with urlopen(
            f"{MLFLOW_TRACKING_URI.rstrip('/')}/health",
            timeout=3
        ) as response:
            return response.status == 200

    except (URLError, TimeoutError, OSError):
        return False


def process_exists(pid):
    """
    Vérifie si un processus existe.
    """

    try:
        os.kill(pid, 0)
        return True

    except ProcessLookupError:
        return False

    except PermissionError:
        return True


def is_mlflow_process(pid):
    """
    Vérifie que le PID correspond bien à un processus MLflow.
    Évite de tuer un processus sans rapport.
    """

    cmdline_path = Path(f"/proc/{pid}/cmdline")

    if not cmdline_path.exists():
        return False

    try:
        cmdline = cmdline_path.read_bytes().decode(
            errors="ignore"
        )

        return "mlflow" in cmdline.lower()

    except OSError:
        return False


# ============================================================
# MLFLOW SERVER START
# ============================================================

@task(name="start-mlflow-server")
def task_mlflow_start():
    """
    Démarre le serveur MLflow en arrière-plan.

    Configuration :
    - Backend : SQLite
    - Host : 0.0.0.0
    - Port : 5000
    - Log : mlflow.log
    - PID : .mlflow_server.pid
    """

    print("\n========== STARTING MLFLOW SERVER ==========")

    # Si le serveur fonctionne déjà, ne pas le redémarrer
    if is_mlflow_healthy():
        print("Le serveur MLflow fonctionne déjà.")
        print(f"Interface : {MLFLOW_TRACKING_URI}")
        return True

    # Supprimer un ancien fichier PID si le processus n'existe plus
    if MLFLOW_PID_FILE.exists():

        try:
            old_pid = int(
                MLFLOW_PID_FILE.read_text().strip()
            )

            if process_exists(old_pid):
                if is_mlflow_process(old_pid):
                    print(
                        f"Un processus MLflow existe déjà : PID {old_pid}"
                    )
                    print(
                        "Mais le serveur ne répond pas encore sur /health."
                    )
                else:
                    print(
                        "Le PID enregistré ne correspond pas à MLflow."
                    )

                    MLFLOW_PID_FILE.unlink(missing_ok=True)

            else:
                MLFLOW_PID_FILE.unlink(missing_ok=True)

        except (ValueError, OSError):
            MLFLOW_PID_FILE.unlink(missing_ok=True)

    # Démarrage du serveur
    command = [
        sys.executable,
        "-m",
        "mlflow",
        "server",
        "--backend-store-uri",
        "sqlite:///mlflow.db",
        "--host",
        MLFLOW_HOST,
        "--port",
        str(MLFLOW_PORT),
    ]

    print("Commande :", " ".join(command))

    with open(
        MLFLOW_LOG_FILE,
        "a",
        encoding="utf-8"
    ) as log_file:

        process = subprocess.Popen(
            command,
            cwd=BASE_DIR,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )

    # Enregistrement du PID
    MLFLOW_PID_FILE.write_text(
        str(process.pid),
        encoding="utf-8"
    )

    print(f"MLflow lancé avec le PID : {process.pid}")

    # Attendre que le serveur soit disponible
    timeout = 40
    start_time = time.time()

    while time.time() - start_time < timeout:

        if is_mlflow_healthy():
            print("\nMLflow démarré avec succès.")
            print(f"Interface : {MLFLOW_TRACKING_URI}")
            print(
                f"Vérification : curl {MLFLOW_TRACKING_URI}/health"
            )
            return True

        # Vérifier si le processus est toujours vivant
        if process.poll() is not None:
            MLFLOW_PID_FILE.unlink(missing_ok=True)

            raise RuntimeError(
                "Le serveur MLflow s'est arrêté pendant son démarrage. "
                f"Consulte le fichier : {MLFLOW_LOG_FILE}"
            )

        time.sleep(1)

    # Timeout
    if process.poll() is None:
        process.terminate()

    MLFLOW_PID_FILE.unlink(missing_ok=True)

    raise TimeoutError(
        "Le serveur MLflow n'a pas répondu après 40 secondes. "
        f"Consulte : {MLFLOW_LOG_FILE}"
    )


# ============================================================
# MLFLOW SERVER STOP
# ============================================================

@task(name="stop-mlflow-server")
def task_mlflow_stop():
    """
    Arrête le serveur MLflow lancé par task_mlflow_start().
    """

    print("\n========== STOPPING MLFLOW SERVER ==========")

    if not MLFLOW_PID_FILE.exists():

        if is_mlflow_healthy():
            print(
                "Le serveur MLflow répond, mais aucun PID géré par "
                "ce script n'a été trouvé."
            )
            print(
                "Il n'a pas été arrêté pour éviter de tuer un "
                "processus non géré."
            )
        else:
            print("Aucun serveur MLflow actif détecté.")

        return True

    try:
        pid = int(
            MLFLOW_PID_FILE.read_text().strip()
        )

    except (ValueError, OSError):
        MLFLOW_PID_FILE.unlink(missing_ok=True)

        print("Fichier PID invalide. Nettoyage effectué.")

        return True

    if not process_exists(pid):
        MLFLOW_PID_FILE.unlink(missing_ok=True)

        print("Le processus MLflow est déjà arrêté.")

        return True

    if not is_mlflow_process(pid):
        raise RuntimeError(
            f"Le PID {pid} ne correspond pas à un processus MLflow. "
            "Arrêt annulé par sécurité."
        )

    print(f"Arrêt du processus MLflow : PID {pid}")

    os.kill(pid, signal.SIGTERM)

    # Attendre l'arrêt du processus
    timeout = 15
    start_time = time.time()

    while time.time() - start_time < timeout:

        if not process_exists(pid):
            break

        time.sleep(0.5)

    # Si nécessaire, forcer l'arrêt
    if process_exists(pid):
        print("Le processus ne répond pas. Arrêt forcé.")

        os.kill(pid, signal.SIGKILL)

    MLFLOW_PID_FILE.unlink(missing_ok=True)

    print("Serveur MLflow arrêté.")

    return True


# ============================================================
# DATA TASKS
# ============================================================

@task(name="load-dataset")
def task_load_data():
    return load_data()


@task(name="prepare-dataset")
def task_prepare_data(df):
    return prepare_data(df)


# ============================================================
# MODEL TASKS
# ============================================================

@task(name="train-random-forest")
def task_train_model(
    x_train,
    y_train,
    n_estimators=100,
    max_depth=None,
    random_state=1
):
    return train_model(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state
    )


@task(name="save-model")
def task_save_model(model):
    return save_model(model)


@task(name="load-model")
def task_load_model():
    return load_model()


@task(name="evaluate-model")
def task_evaluate_model(
    model,
    x_test,
    y_test,
    run_id=None
):
    return evaluate_model(
        model,
        x_test,
        y_test,
        run_id=run_id
    )


@task(name="predict-dataset")
def task_predict_data():
    return predict_data()


# ============================================================
# CODE QUALITY TASKS
# ============================================================

def run_command(command, description):
    """
    Exécute une commande et affiche son résultat.
    """

    print(f"\n========== {description} ==========")

    if isinstance(command, str):
        command = command.split()

    executable = command[0]

    if not (
        Path(executable).exists()
        or subprocess.run(
            ["which", executable],
            capture_output=True
        ).returncode == 0
    ):
        print(
            f"Outil non installé : {executable}. "
            "Étape ignorée."
        )
        return False

    result = subprocess.run(
        command,
        cwd=BASE_DIR,
        text=True
    )

    if result.returncode != 0:
        print(f"Échec : {description}")
        return False

    print(f"Succès : {description}")

    return True


@task(name="format-code-black")
def task_black():
    return run_command(
        [
            sys.executable,
            "-m",
            "black",
            "model_pipeline.py",
            "pipeline_prefect.py"
        ],
        "BLACK FORMAT"
    )


@task(name="lint-code-flake8")
def task_flake8():
    return run_command(
        [
            sys.executable,
            "-m",
            "flake8",
            "model_pipeline.py",
            "pipeline_prefect.py"
        ],
        "FLAKE8"
    )


@task(name="security-bandit")
def task_bandit():
    return run_command(
        [
            sys.executable,
            "-m",
            "bandit",
            "-r",
            "model_pipeline.py",
            "pipeline_prefect.py"
        ],
        "BANDIT SECURITY CHECK"
    )


@task(name="run-tests")
def task_pytest():
    return run_command(
        [
            sys.executable,
            "-m",
            "pytest"
        ],
        "PYTEST"
    )


# ============================================================
# DEPENDENCIES
# ============================================================

@task(name="install-dependencies")
def task_install_dependencies():
    requirements_path = BASE_DIR / "requirements.txt"

    if not requirements_path.exists():
        print("requirements.txt introuvable.")
        return False

    return run_command(
        [
            sys.executable,
            "-m",
            "pip",
            "install",
            "-r",
            str(requirements_path)
        ],
        "INSTALL DEPENDENCIES"
    )


# ============================================================
# CLEAN PROJECT
# ============================================================

@task(name="clean-project")
def task_clean_project():

    print("\n========== CLEAN PROJECT ==========")

    folders_to_clean = [
        BASE_DIR / "__pycache__",
        BASE_DIR / ".pytest_cache",
        BASE_DIR / ".mypy_cache",
    ]

    for folder in folders_to_clean:
        if folder.exists():
            import shutil
            shutil.rmtree(folder)
            print(f"Supprimé : {folder}")

    for pyc_file in BASE_DIR.rglob("*.pyc"):
        pyc_file.unlink(missing_ok=True)

    print("Nettoyage terminé.")

    return True


# ============================================================
# GIT TASK
# ============================================================

@task(name="git-status")
def task_git_sync():

    print("\n========== GIT STATUS ==========")

    result = subprocess.run(
        ["git", "status", "--short"],
        cwd=BASE_DIR,
        capture_output=True,
        text=True
    )

    if result.returncode != 0:
        print("Git n'est pas disponible ou le dossier n'est pas un dépôt.")
        return False

    print(result.stdout if result.stdout else "Aucune modification.")

    return True


# ============================================================
# FASTAPI TASK
# ============================================================

@task(name="start-fastapi")
def task_start_api():

    print("\n========== START FASTAPI ==========")

    # Le module peut être défini dans une variable d'environnement.
    # Par défaut, on utilise main:app.
    app_target = os.getenv(
        "FASTAPI_APP",
        "main:app"
    )

    command = [
        sys.executable,
        "-m",
        "uvicorn",
        app_target,
        "--host",
        API_HOST,
        "--port",
        str(API_PORT)
    ]

    print("Commande :", " ".join(command))

    process = subprocess.Popen(
        command,
        cwd=BASE_DIR
    )

    print(f"FastAPI démarré. PID : {process.pid}")
    print(f"URL : http://127.0.0.1:{API_PORT}")

    return process.pid


# ============================================================
# PREFECT FLOWS
# ============================================================

@flow(name="mlflow-start")
def mlflow_start_flow():
    """
    Démarre le serveur MLflow.
    """

    return task_mlflow_start()


@flow(name="mlflow-stop")
def mlflow_stop_flow():
    """
    Arrête le serveur MLflow.
    """

    return task_mlflow_stop()


# ------------------------------------------------------------
# TRAIN FLOW
# ------------------------------------------------------------

@flow(name="train")
def train_flow(
    n_estimators=100,
    max_depth=None,
    random_state=1
):
    """
    Charge les données, les prépare, entraîne le modèle,
    l'évalue et sauvegarde le modèle.
    """

    # S'assurer que MLflow est disponible avant l'entraînement
    task_mlflow_start()

    df = task_load_data()

    (
        x_train,
        x_test,
        y_train,
        y_test
    ) = task_prepare_data(df)

    model, run_id = task_train_model(
        x_train,
        y_train,
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state
    )

    task_save_model(model)

    metrics = task_evaluate_model(
        model,
        x_test,
        y_test,
        run_id
    )

    print("\n========== TRAIN FLOW COMPLETED ==========")
    print("Run ID :", run_id)
    print("Metrics :", metrics)

    return {
        "run_id": run_id,
        "metrics": metrics
    }


# ------------------------------------------------------------
# EVALUATE FLOW
# ------------------------------------------------------------

@flow(name="evaluate")
def evaluate_flow():

    task_mlflow_start()

    df = task_load_data()

    (
        x_train,
        x_test,
        y_train,
        y_test
    ) = task_prepare_data(df)

    model = task_load_model()

    metrics = task_evaluate_model(
        model,
        x_test,
        y_test
    )

    print("\nEvaluation terminée.")

    return metrics


# ------------------------------------------------------------
# PREDICT FLOW
# ------------------------------------------------------------

@flow(name="predict")
def predict_flow():

    result = task_predict_data()

    print("\nPrédictions terminées.")

    return result


# ------------------------------------------------------------
# CODE QUALITY FLOW
# ------------------------------------------------------------

@flow(name="code")
def code_flow():

    black_result = task_black()
    flake8_result = task_flake8()
    bandit_result = task_bandit()
    pytest_result = task_pytest()

    return {
        "black": black_result,
        "flake8": flake8_result,
        "bandit": bandit_result,
        "pytest": pytest_result
    }


# ------------------------------------------------------------
# COMPLETE FLOW
# ------------------------------------------------------------

@flow(name="all")
def all_flow(
    n_estimators=100,
    max_depth=None,
    random_state=1
):

    print("\n========== COMPLETE MLOPS PIPELINE ==========")

    training_result = train_flow(
        n_estimators=n_estimators,
        max_depth=max_depth,
        random_state=random_state
    )

    code_result = code_flow()

    return {
        "training": training_result,
        "code_quality": code_result
    }


# ------------------------------------------------------------
# INSTALL FLOW
# ------------------------------------------------------------

@flow(name="install")
def install_flow():

    return task_install_dependencies()


# ------------------------------------------------------------
# CLEAN FLOW
# ------------------------------------------------------------

@flow(name="clean")
def clean_flow():

    return task_clean_project()


# ------------------------------------------------------------
# API FLOW
# ------------------------------------------------------------

@flow(name="api")
def api_flow():

    return task_start_api()


# ============================================================
# COMMAND LINE INTERFACE
# ============================================================

def main():

    parser = argparse.ArgumentParser(
        description="MLOps project - Prefect orchestration"
    )

    parser.add_argument(
        "--flow",
        type=str,
        required=True,
        choices=[
            "train",
            "evaluate",
            "code",
            "all",
            "predict",
            "install",
            "clean",
            "api",
            "mlflow-start",
            "mlflow-stop"
        ],
        help="Flow Prefect à exécuter"
    )

    parser.add_argument(
        "--n-estimators",
        type=int,
        default=100,
        help="Nombre d'arbres Random Forest"
    )

    parser.add_argument(
        "--max-depth",
        type=int,
        default=None,
        help="Profondeur maximale des arbres"
    )

    parser.add_argument(
        "--random-state",
        type=int,
        default=1,
        help="Random state"
    )

    args = parser.parse_args()

    flows = {
        "train": lambda: train_flow(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state
        ),

        "evaluate": evaluate_flow,
        "code": code_flow,

        "all": lambda: all_flow(
            n_estimators=args.n_estimators,
            max_depth=args.max_depth,
            random_state=args.random_state
        ),

        "predict": predict_flow,
        "install": install_flow,
        "clean": clean_flow,
        "api": api_flow,
        "mlflow-start": mlflow_start_flow,
        "mlflow-stop": mlflow_stop_flow
    }

    flows[args.flow]()


if __name__ == "__main__":
    main()
