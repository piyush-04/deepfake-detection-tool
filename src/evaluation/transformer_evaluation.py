import os
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import logging
import pandas as pd
from src.config import config
from src.models.transformer import TransformerModel
from src.utils.logger import setup_logger

def evaluate_transformer():
    """
    Self-contained evaluation of Transformer model.
    """
    logger = setup_logger('evaluation_logger', os.path.join(config.LOG_DIR, 'transformer_evaluation.log'))
    
    try:
        # Audio features for transformer
        X_np = np.load(config.PROCESSED_AUDIO_X)
        y_np = np.load(config.PROCESSED_AUDIO_Y)

        if len(X_np.shape) == 2:
            X_np = X_np[:, np.newaxis, :]

        X = torch.tensor(X_np, dtype=torch.float32)
        y = torch.tensor(y_np, dtype=torch.long)

        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

        model = TransformerModel(
            input_dim=X_test.shape[2],
            model_dim=config.TRANSFORMER_PARAMS['model_dim'],
            num_heads=config.TRANSFORMER_PARAMS['num_heads'],
            num_layers=config.TRANSFORMER_PARAMS['num_layers'],
            output_dim=2  
        )
        
        model_path = os.path.join(config.MODEL_DIR, 'transformer_model.pth')
        if not os.path.exists(model_path):
            logger.error(f"Model not found at {model_path}")
            return

        model.load_state_dict(torch.load(model_path))
        model.eval()

        with torch.no_grad():
            outputs = model(X_test)
            _, y_pred = torch.max(outputs, 1)
        
        accuracy = accuracy_score(y_test.numpy(), y_pred.numpy())
        report = classification_report(y_test.numpy(), y_pred.numpy())
        
        logger.info(f"Transformer Model Accuracy: {accuracy}")
        logger.info(f"Classification Report:\n{report}")

        os.makedirs(config.REPORT_DIR, exist_ok=True)
        report_path = os.path.join(config.REPORT_DIR, 'transformer_classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        
        return accuracy

    except Exception as e:
        logger.error(f"Error during Transformer model evaluation: {e}", exc_info=True)
        raise

from sklearn.model_selection import train_test_split
