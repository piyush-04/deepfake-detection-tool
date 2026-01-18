import os
import joblib
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from src.config import config
from src.dataset.data_loader import load_csv_data
from src.dataset.data_splitter import split_data
from src.models.bayesian import BayesianModel
from src.utils.helpers import create_directory
from src.utils.logger import setup_logger
from src.utils.metrics import calculate_metrics, log_metrics, plot_confusion_matrix

def train_bayesian():
    logger = setup_logger(__name__, os.path.join(config.LOG_DIR, 'bayesian_training.log'))
    logger.info("Starting Bayesian model training...")
    
    create_directory(config.MODEL_DIR)

    # Audio features for bayesian
    X = np.load(config.PROCESSED_AUDIO_X)
    y = np.load(config.PROCESSED_AUDIO_Y)

    # To split data into training and validation sets (split_data expects df/numpy)
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

    model = BayesianModel(prior_mean=config.BAYESIAN_PARAMS['prior_mean'], prior_std=config.BAYESIAN_PARAMS['prior_std'])
    model.fit(X_train, y_train)

    model_path = os.path.join(config.MODEL_DIR, 'bayesian_model.pkl')
    joblib.dump(model, model_path)
    logger.info(f"Bayesian model saved at {model_path}")

    y_pred = model.predict(X_val)
    metrics = calculate_metrics(y_val, y_pred)
    log_metrics(metrics, log_file=os.path.join(config.LOG_DIR, 'bayesian_metrics.log'))
    plot_confusion_matrix(y_val, y_pred, labels=[0, 1], output_dir=config.LOG_DIR, filename='bayesian_confusion_matrix.png')

    logger.info("Bayesian model training and evaluation completed.")

if __name__ == "__main__":
    train_bayesian()
