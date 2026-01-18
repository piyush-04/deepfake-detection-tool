import os
import joblib
import numpy as np
import pandas as pd
from sklearn.svm import SVC
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from src.config import config
from src.utils.helpers import create_directory
from src.utils.logger import setup_logger
from src.utils.metrics import calculate_metrics, log_metrics, plot_confusion_matrix

def train_text_model():
    logger = setup_logger(__name__, os.path.join(config.LOG_DIR, 'text_training.log'))
    logger.info("Starting Text model training...")
    
    create_directory(config.MODEL_DIR)

    # Load text features (RAW)
    if not os.path.exists(config.PROCESSED_TEXT_X):
        logger.error(f"Processed text data not found at {config.PROCESSED_TEXT_X}")
        return

    X = np.load(config.PROCESSED_TEXT_X, allow_pickle=True)
    y = np.load(config.PROCESSED_TEXT_Y)
    
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

    # Pipeline with TF-IDF and SVM
    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(max_features=100)),
        ('scaler', StandardScaler(with_mean=False)), # Sparse input support
        ('svm', SVC(kernel=config.SVM_PARAMS['kernel'], C=config.SVM_PARAMS['C'], probability=True))
    ])

    pipeline.fit(X_train, y_train)

    model_path = os.path.join(config.MODEL_DIR, 'text_model.pkl')
    joblib.dump(pipeline, model_path)
    logger.info(f"Text model saved at {model_path}")

    y_pred = pipeline.predict(X_val)
    metrics = calculate_metrics(y_val, y_pred)
    log_metrics(metrics, log_file=os.path.join(config.LOG_DIR, 'text_metrics.log'))
    plot_confusion_matrix(y_val, y_pred, labels=[0, 1], output_dir=config.LOG_DIR, filename='text_confusion_matrix.png')

    logger.info("Text model training and evaluation completed.")

if __name__ == "__main__":
    train_text_model()
