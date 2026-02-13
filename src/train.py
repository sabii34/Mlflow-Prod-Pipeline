import yaml
import pandas as pd
import mlflow
import mlflow.sklearn

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from sklearn.ensemble import RandomForestRegressor

from mlflow.models import infer_signature

from src.config import MLFLOW_TRACKING_URI, EXPERIMENT_NAME
from src.utils import get_git_commit, get_dvc_data_version


def load_params():
    with open("params.yaml", "r") as f:
        return yaml.safe_load(f)


def main():
    params = load_params()

    data_path = params["data"]["path"]
    target_col = params["data"]["target"]

    # 1) Setup MLflow
    mlflow.set_tracking_uri(MLFLOW_TRACKING_URI)
    mlflow.set_experiment(EXPERIMENT_NAME)

    # 2) Load data
    df = pd.read_csv(data_path)

    if target_col not in df.columns:
        raise ValueError(
            f"Target column '{target_col}' not found. Available columns: {list(df.columns)}"
        )

    X = df.drop(columns=[target_col])
    y = df[target_col]

    # Handle non-numeric columns quickly (simple baseline)
    # For advanced later, we will build a proper preprocessing pipeline.
    X = pd.get_dummies(X, drop_first=True)

    X_train, X_val, y_train, y_val = train_test_split(
        X,
        y,
        test_size=params["train"]["test_size"],
        random_state=params["train"]["random_state"]
    )

    # 3) Train and log everything
    with mlflow.start_run() as run:
        # Tags = lineage
        mlflow.set_tag("git_commit", get_git_commit())
        mlflow.set_tag("dvc_data_version", get_dvc_data_version())

        # Log params
        for k, v in params["train"].items():
            mlflow.log_param(f"train_{k}", v)
        for k, v in params["model"].items():
            mlflow.log_param(f"model_{k}", v)

        model = RandomForestRegressor(
            n_estimators=params["model"]["n_estimators"],
            max_depth=params["model"]["max_depth"],
            random_state=params["train"]["random_state"],
            n_jobs=-1
        )
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        rmse = mean_squared_error(y_val, preds, squared=False)

        mlflow.log_metric("rmse", rmse)

        # Signature & input example are very useful in production
        signature = infer_signature(X_val, preds)

        mlflow.sklearn.log_model(
            sk_model=model,
            artifact_path="model",
            signature=signature,
            input_example=X_val.head(3)
        )

        print("✅ Training complete")
        print("Run ID:", run.info.run_id)
        print("RMSE:", rmse)


if __name__ == "__main__":
    main()
