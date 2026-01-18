import os
import torch
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score
import logging
import pandas as pd
from src.config import config
from src.models.vision_transformer import VisionTransformer
from src.utils.logger import setup_logger
from sklearn.model_selection import train_test_split

def evaluate_vision_transformer():
    """
    Self-contained evaluation of Vision Transformer model.
    """
    logger = setup_logger('evaluation_logger', os.path.join(config.LOG_DIR, 'vision_transformer_evaluation.log'))
    
    try:
        # Load and transpose images
        X_np = np.load(config.PROCESSED_IMAGE_X)
        y_np = np.load(config.PROCESSED_IMAGE_Y)

        if X_np.shape[-1] == 3:
            X_np = X_np.transpose(0, 3, 1, 2)
        
        X = torch.tensor(X_np, dtype=torch.float32)
        y = torch.tensor(y_np, dtype=torch.long)

        _, X_test, _, y_test = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

        model = VisionTransformer(
            img_size=64,
            patch_size=config.VISION_TRANSFORMER_PARAMS['patch_size'],
            num_classes=2,  
            dim=config.VISION_TRANSFORMER_PARAMS['dim'],
            depth=config.VISION_TRANSFORMER_PARAMS['depth'],
            heads=config.VISION_TRANSFORMER_PARAMS['heads'],
            mlp_dim=config.VISION_TRANSFORMER_PARAMS['mlp_dim']
        )
        
        model_path = os.path.join(config.MODEL_DIR, 'vision_transformer_model.pth')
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
        
        logger.info(f"Vision Transformer Model Accuracy: {accuracy}")
        logger.info(f"Classification Report:\n{report}")

        os.makedirs(config.REPORT_DIR, exist_ok=True)
        report_path = os.path.join(config.REPORT_DIR, 'vision_transformer_classification_report.txt')
        with open(report_path, 'w') as f:
            f.write(report)
        
        return accuracy

    except Exception as e:
        logger.error(f"Error during Vision Transformer model evaluation: {e}", exc_info=True)
        raise
