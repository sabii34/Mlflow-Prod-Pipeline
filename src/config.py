import os

MLFLOW_TRACKING_URI = os.getenv("MLFLOW_TRACKING_URI", "http://127.0.0.1:5000")
EXPERIMENT_NAME = os.getenv("MLFLOW_EXPERIMENT", "house-price-experiments")
REGISTERED_MODEL_NAME = os.getenv("REGISTERED_MODEL_NAME", "mlflow_prod_model")
