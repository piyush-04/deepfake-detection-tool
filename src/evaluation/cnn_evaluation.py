import os
import numpy as np
import tensorflow as tf
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
import logging
import pandas as pd
from src.config import config
from src.utils.logger import setup_logger

def evaluate_cnn():
    """
    Self-contained evaluation of CNN model.
    """
    logger = setup_logger('evaluation_logger', os.path.join(config.LOG_DIR, 'cnn_evaluation.log'))
    
    try:
        model_path = os.path.join(config.MODEL_DIR, 'cnn_model.h5')
        if not os.path.exists(model_path):
            logger.error(f"Model not found at {model_path}")
            return
        
        logger.info(f"Loading CNN model from {model_path}...")
        model = tf.keras.models.load_model(model_path)
        
        logger.info("Loading test data...")
        X = np.load(config.PROCESSED_IMAGE_X)
        y = np.load(config.PROCESSED_IMAGE_Y)
        
        # Reshape if necessary
        if len(X.shape) == 3:
            X = X.reshape(-1, 64, 64, 3)

        # For evaluation, let's just use the whole set or a split (keeping it simple for now)
        from sklearn.model_selection import train_test_split
        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

        logger.info("Predicting test data with CNN model...")
        y_pred_probs = model.predict(X_test)
        y_pred_classes = (y_pred_probs > 0.5).astype("int32").flatten()
        y_true_classes = y_test.flatten()
        
        # To calculate evaluation metrics
        logger.info("Calculating evaluation metrics...")
        accuracy = accuracy_score(y_true_classes, y_pred_classes)
        f1 = f1_score(y_true_classes, y_pred_classes, average='weighted')
        report = classification_report(y_true_classes, y_pred_classes)
        conf_matrix = confusion_matrix(y_true_classes, y_pred_classes)
        
        logger.info(f"CNN Model Accuracy: {accuracy}")
        logger.info(f"CNN Model F1 Score: {f1}")
        logger.info(f"Classification Report:\n{report}")
        
        os.makedirs(config.REPORT_DIR, exist_ok=True)
        report_path = os.path.join(config.REPORT_DIR, 'cnn_classification_report.txt')
        
        with open(report_path, 'w') as f:
            f.write(report)
        
        logger.info(f"Classification report saved to {report_path}")
        
        return accuracy
    
    except Exception as e:
        logger.error(f"Error during CNN model evaluation: {e}", exc_info=True)
        raise
