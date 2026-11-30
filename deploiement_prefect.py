from prefect import serve
from prefect.schedules import Cron

from pipeline_prefect import (
    all_flow,
    train_flow,
    evaluate_flow,
    code_flow,
    predict_flow,
    install_flow,
    clean_flow,
    api_flow,
)


# =====================================================
# PREFECT DEPLOYMENTS CONFIGURATION
# =====================================================

TIMEZONE = "Africa/Tunis"


if __name__ == "__main__":

    serve(

        # =================================================
        # 1. ALL FLOW - DAILY AT 02:00
        # =================================================

        all_flow.to_deployment(
            name="ml-pipeline-all",
            schedules=[
                Cron(
                    "0 2 * * *",
                    timezone=TIMEZONE,
                )
            ],
            tags=["mlops", "all"],
        ),

        # =================================================
        # 2. TRAIN FLOW - EVERY MONDAY AT 03:00
        # =================================================

        train_flow.to_deployment(
            name="ml-pipeline-train",
            schedules=[
                Cron(
                    "0 3 * * 1",
                    timezone=TIMEZONE,
                )
            ],
            tags=["mlops", "train"],
        ),

        # =================================================
        # 3. EVALUATE FLOW - MANUAL
        # =================================================

        evaluate_flow.to_deployment(
            name="ml-pipeline-evaluate",
            tags=["mlops", "evaluate"],
        ),

        # =================================================
        # 4. CODE FLOW - MANUAL
        # =================================================

        code_flow.to_deployment(
            name="ml-pipeline-code",
            tags=["mlops", "code"],
        ),

        # =================================================
        # 5. PREDICT FLOW - EVERY HOUR
        # =================================================

        predict_flow.to_deployment(
            name="ml-pipeline-predict",
            schedules=[
                Cron(
                    "0 * * * *",
                    timezone=TIMEZONE,
                )
            ],
            tags=["mlops", "predict"],
        ),

        # =================================================
        # 6. INSTALL FLOW - MANUAL
        # =================================================

        install_flow.to_deployment(
            name="ml-pipeline-install",
            tags=["mlops", "install"],
        ),

        # =================================================
        # 7. CLEAN FLOW - MANUAL
        # =================================================

        clean_flow.to_deployment(
            name="ml-pipeline-clean",
            tags=["mlops", "clean"],
        ),

        # =================================================
        # 8. API FLOW - MANUAL (ATELIER 4)
        # =================================================

        api_flow.to_deployment(
            name="ml-pipeline-api",
            tags=["mlops", "api", "fastapi"],
        ),

    )
