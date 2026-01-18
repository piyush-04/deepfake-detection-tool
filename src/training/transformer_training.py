import os
import torch
import numpy as np
from torch import nn
from torch.optim import Adam
from sklearn.model_selection import train_test_split
import pandas as pd
from src.config import config
from src.dataset.data_loader import load_csv_data
from src.models.transformer import TransformerModel
from src.utils.helpers import create_directory
from src.utils.logger import setup_logger
from src.utils.metrics import calculate_metrics, log_metrics, plot_confusion_matrix, plot_metrics

def train_transformer():
    logger = setup_logger(__name__, os.path.join(config.LOG_DIR, 'transformer_training.log'))
    logger.info("Starting Transformer model training...")
    
    create_directory(config.MODEL_DIR)

    # Audio features for transformer
    X_np = np.load(config.PROCESSED_AUDIO_X)
    y_np = np.load(config.PROCESSED_AUDIO_Y)

    # Transformer expects [batch, sequence, features]
    # For now, let's treat the flat vector as a sequence of length 1 or just reshape
    if len(X_np.shape) == 2:
        X_np = X_np[:, np.newaxis, :]  # Add sequence dimension: [batch, 1, features]

    X = torch.tensor(X_np, dtype=torch.float32)
    y = torch.tensor(y_np, dtype=torch.long)

    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=config.RANDOM_SEED)

    model = TransformerModel(
        input_dim=X_train.shape[2],  # Features dim
        model_dim=config.TRANSFORMER_PARAMS['model_dim'],
        num_heads=config.TRANSFORMER_PARAMS['num_heads'],
        num_layers=config.TRANSFORMER_PARAMS['num_layers'],
        output_dim=2  
    )

    optimizer = Adam(model.parameters(), lr=config.TRANSFORMER_PARAMS['learning_rate'])
    criterion = nn.CrossEntropyLoss()

    # Training loop
    for epoch in range(config.TRANSFORMER_PARAMS['epochs']):
        model.train()
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = criterion(outputs, y_train)
        loss.backward()
        optimizer.step()
        if (epoch + 1) % 10 == 0:
            logger.info(f"Epoch [{epoch+1}/{config.TRANSFORMER_PARAMS['epochs']}], Loss: {loss.item()}")

    model_path = os.path.join(config.MODEL_DIR, 'transformer_model.pth')
    torch.save(model.state_dict(), model_path)
    logger.info(f"Transformer model saved at {model_path}")

    model.eval()
    with torch.no_grad():
        outputs = model(X_val)
        _, y_pred = torch.max(outputs, 1)
    metrics = calculate_metrics(y_val.numpy(), y_pred.numpy())
    log_metrics(metrics, log_file=os.path.join(config.LOG_DIR, 'transformer_metrics.log'))
    plot_confusion_matrix(y_val.numpy(), y_pred.numpy(), labels=[0, 1], output_dir=config.LOG_DIR, filename='transformer_confusion_matrix.png')

    logger.info("Transformer model training and evaluation completed.")

if __name__ == "__main__":
    train_transformer()
