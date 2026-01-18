import os

preprocess_content = r'''import os
import pandas as pd
import numpy as np
import cv2
import logging
from src.config import config
from src.utils.logger import setup_logger
from src.processing.image_processing import process_image
from src.processing.audio_processing import process_audio
from src.processing.video_processing import process_video
from src.processing.text_processing import clean_text

def preprocess_data():
    logger = setup_logger('preprocess_data_logger', os.path.join(config.LOG_DIR, 'data_preprocessing.log'))
    logger.info("Starting data preprocessing...")

    config.ensure_directories()

    # --- IMAGES ---
    if config.PROCESS_IMAGES:
        if os.path.exists(config.RAW_IMAGE_FILE):
             logger.info(f"Preprocessing images from {config.RAW_IMAGE_FILE}")
             try:
                 df_images = pd.read_csv(config.RAW_IMAGE_FILE)
                 X_images = []
                 y_images = []
                 
                 for index, row in df_images.iterrows():
                     image_path = row.get('image_path', row.get('filename'))
                     label = row['label']
                     
                     if not os.path.isabs(image_path):
                         image_path = os.path.join(config.RAW_IMAGE_DIR, image_path)

                     if os.path.exists(image_path):
                         try:
                             features = process_image(image_path)
                             X_images.append(features)
                             y_images.append(label)
                         except Exception as e:
                             logger.error(f"Failed to process image {image_path}: {e}")
                     else:
                         logger.warning(f"Image not found: {image_path}")

                 if X_images:
                     np.save(config.PROCESSED_IMAGE_X, np.array(X_images))
                     np.save(config.PROCESSED_IMAGE_Y, np.array(y_images))
             except Exception as e:
                 logger.error(f"Error processing images: {e}")
        else:
             logger.warning(f"Metadata file not found: {config.RAW_IMAGE_FILE}")

    # --- AUDIOS ---
    if config.PROCESS_AUDIOS:
        if os.path.exists(config.RAW_AUDIO_FILE):
             logger.info(f"Preprocessing audios from {config.RAW_AUDIO_FILE}")
             try:
                 df_audios = pd.read_csv(config.RAW_AUDIO_FILE)
                 X_audios = []
                 y_audios = []
                 
                 for index, row in df_audios.iterrows():
                     audio_path = row.get('audio_path', row.get('filename'))
                     label = row['label']
                     
                     if not os.path.isabs(audio_path):
                         audio_path = os.path.join(config.RAW_AUDIO_DIR, audio_path)

                     if os.path.exists(audio_path):
                         try:
                             features = process_audio(audio_path)
                             X_audios.append(features)
                             y_audios.append(label)
                         except Exception as e:
                             logger.error(f"Failed to process audio {audio_path}: {e}")
                     else:
                         logger.warning(f"Audio not found: {audio_path}")

                 if X_audios:
                     np.save(config.PROCESSED_AUDIO_X, np.array(X_audios))
                     np.save(config.PROCESSED_AUDIO_Y, np.array(y_audios))
             except Exception as e:
                 logger.error(f"Error processing audios: {e}")
        else:
             logger.warning(f"Metadata file not found: {config.RAW_AUDIO_FILE}")

    # --- VIDEOS ---
    if config.PROCESS_VIDEOS:
        if os.path.exists(config.RAW_VIDEO_FILE):
             logger.info(f"Preprocessing videos from {config.RAW_VIDEO_FILE}")
             try:
                 df_videos = pd.read_csv(config.RAW_VIDEO_FILE)
                 X_videos = []
                 y_videos = []
                 
                 for index, row in df_videos.iterrows():
                     video_path = row.get('video_path', row.get('filename'))
                     label = row['label']
                     
                     if not os.path.isabs(video_path):
                         video_path = os.path.join(config.RAW_VIDEO_DIR, video_path)

                     if os.path.exists(video_path):
                         try:
                             features = process_video(video_path)
                             X_videos.append(features)
                             y_videos.append(label)
                         except Exception as e:
                             logger.error(f"Failed to process video {video_path}: {e}")
                     else:
                         logger.warning(f"Video not found: {video_path}")

                 if X_videos:
                     np.save(config.PROCESSED_VIDEO_X, np.array(X_videos))
                     np.save(config.PROCESSED_VIDEO_Y, np.array(y_videos))
             except Exception as e:
                 logger.error(f"Error processing videos: {e}")
        else:
             logger.warning(f"Metadata file not found: {config.RAW_VIDEO_FILE}")

    # --- TEXTS ---
    raw_text_file = os.path.join(config.RAW_DATA_DIR, 'metadata_texts.csv')
    if os.path.exists(raw_text_file):
         logger.info(f"Preprocessing texts from {raw_text_file}")
         try:
             df_texts = pd.read_csv(raw_text_file)
             X_texts = []
             y_texts = []
             
             for index, row in df_texts.iterrows():
                 text = row.get('text')
                 label = row['label']
                 
                 if isinstance(text, str):
                     # Just append raw text, pipeline will handle cleaning/vectorization
                     X_texts.append(text)
                     y_texts.append(label)
                 else:
                     logger.warning(f"Invalid text at index {index}")

             if X_texts:
                 np.save(config.PROCESSED_TEXT_X, np.array(X_texts, dtype=object))
                 np.save(config.PROCESSED_TEXT_Y, np.array(y_texts))
         except Exception as e:
             logger.error(f"Error processing texts: {e}")
    else:
         logger.warning(f"Metadata file not found: {raw_text_file}")

    logger.info("Preprocessing complete.")

if __name__ == "__main__":
    preprocess_data()
'''

train_content = r'''import logging
import os
from src.config import config
from src.training.cnn_training import train_cnn
from src.training.transformer_training import train_transformer
from src.training.svm_training import train_svm
from src.training.bayesian_training import train_bayesian
from src.training.vision_transformer_training import train_vision_transformer
from src.training.text_training import train_text_model

def run_training():
    logger = logging.getLogger(__name__)
    logging.basicConfig(level=logging.INFO)
    
    logger.info("Starting training of all models...")

    try:
        train_cnn()
    except Exception as e:
        logger.error(f"CNN training failed: {e}")

    try:
        train_svm()
    except Exception as e:
        logger.error(f"SVM training failed: {e}")

    try:
        train_transformer()
    except Exception as e:
        logger.error(f"Transformer training failed: {e}")
        
    try:
        train_bayesian()
    except Exception as e:
        logger.error(f"Bayesian training failed: {e}")

    try:
        train_vision_transformer()
    except Exception as e:
        logger.error(f"Vision Transformer training failed: {e}")

    try:
        train_text_model()
    except Exception as e:
        logger.error(f"Text Model training failed: {e}")

    logger.info("All model training attempts completed.")

if __name__ == "__main__":
    run_training()
'''

text_training_content = r'''import os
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
'''

with open('scripts/preprocess_data.py', 'w') as f:
    f.write(preprocess_content)

with open('scripts/train_all_models.py', 'w') as f:
    f.write(train_content)
    
with open('src/training/text_training.py', 'w') as f:
    f.write(text_training_content)

print("Files updated successfully.")
