import os
import joblib
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import logging
import pandas as pd
from src.config import config
from src.utils.logger import setup_logger
from sklearn.model_selection import train_test_split

def evaluate_bayesian():
    """
    Self-contained evaluation of Bayesian model.
    """
    logger = setup_logger('evaluation_logger', os.path.join(config.LOG_DIR, 'bayesian_evaluation.log'))
    
    try:
        model_path = os.path.join(config.MODEL_DIR, 'bayesian_model.pkl')
        if not os.path.exists(model_path):
            logger.error(f"Model not found at {model_path}")
            return
        
        logger.info(f"Loading Bayesian model from {model_path}...")
        model = joblib.load(model_path)
        
        logger.info("Loading test data...")
        X = np.load(config.PROCESSED_AUDIO_X)
        y = np.load(config.PROCESSED_AUDIO_Y)

        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

        logger.info("Predicting test data with Bayesian model...")
        y_pred = model.predict(X_test)
        
        # To calculate evaluation metrics
        logger.info("Calculating evaluation metrics...")
        accuracy = accuracy_score(y_test, y_pred)
        report = classification_report(y_test, y_pred)
        
        logger.info(f"Bayesian Model Accuracy: {accuracy}")
        logger.info(f"Classification Report:\n{report}")

        os.makedirs(config.REPORT_DIR, exist_ok=True)
        report_path = os.path.join(config.REPORT_DIR, 'bayesian_classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Classification report saved to {report_path}")
        
        return accuracy
    
    except Exception as e:
        logger.error(f"Error during Bayesian model evaluation: {e}", exc_info=True)
        raise
