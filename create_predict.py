import os

predict_content = r'''import argparse
import logging
import os
import joblib
import numpy as np
import pandas as pd
import torch
import cv2
from src.config import config
from src.utils.logger import setup_logger

def setup_prediction_logger():
    return setup_logger('prediction_logger', os.path.join(config.LOG_DIR, 'prediction.log'))

def predict_text(text, logger):
    logger.info(f"Predicting for text: {text}")
    model_path = os.path.join(config.MODEL_DIR, 'text_model.pkl')
    if not os.path.exists(model_path):
        logger.error("Text model not found.")
        return "Model Unavailable"

    try:
        model = joblib.load(model_path)
        prediction = model.predict([text])[0]
        try:
            probabilities = model.predict_proba([text])[0]
            confidence = max(probabilities)
        except:
            confidence = 1.0
        label = "FAKE" if prediction == 1 else "REAL"
        return f"{label} (Confidence: {confidence:.2f})"
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return f"Error: {e}"

def predict_audio(file_path, logger):
    try:
        from src.processing.audio_processing import process_audio
    except ImportError as e:
        return f"Error importing audio processing: {e}"

    logger.info(f"Predicting for audio: {file_path}")
    model_path = os.path.join(config.MODEL_DIR, 'svm_model.pkl')
    if not os.path.exists(model_path):
        logger.error("Audio model not found.")
        return "Model Unavailable"

    try:
        features = process_audio(file_path)
        features = features.reshape(1, -1)
        model = joblib.load(model_path)
        prediction = model.predict(features)[0]
        
        try:
            probabilities = model.predict_proba(features)[0]
            confidence = max(probabilities)
        except:
            confidence = 1.0
            
        label = "FAKE" if prediction == 1 else "REAL"
        return f"{label} (Confidence: {confidence:.2f})"
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return f"Error: {e}"

def predict_image(file_path, logger):
    try:
        import tensorflow as tf
        import cv2
    except ImportError as e:
        return f"Error importing image libraries: {e}"

    logger.info(f"Predicting for image: {file_path}")
    model_path = os.path.join(config.MODEL_DIR, 'cnn_model.h5')
    if not os.path.exists(model_path):
        # Fallback to Vision Transformer if CNN not found? 
        # But let's stick to CNN as primary for Image.
        logger.error("Image model (CNN) not found.")
        return "Model Unavailable"

    try:
        # Load CNN model
        model = tf.keras.models.load_model(model_path)
        
        image = cv2.imread(file_path)
        if image is None:
            return "Error: Could not read image"
        image = cv2.resize(image, (64, 64))
        image = image / 255.0
        image = np.expand_dims(image, axis=0)
        
        prediction = model.predict(image)[0][0]
        label = "FAKE" if prediction > 0.5 else "REAL"
        confidence = prediction if prediction > 0.5 else 1 - prediction
        return f"{label} (Confidence: {confidence:.2f})"
    except Exception as e:
        logger.error(f"Prediction failed: {e}")
        return f"Error: {e}"

def predict_video(file_path, logger):
    logger.info(f"Predicting for video: {file_path}")
    try:
        from src.models.vision_transformer import VisionTransformer
    except ImportError as e:
        return f"Error importing VisionTransformer: {e}"

    model_path = os.path.join(config.MODEL_DIR, 'vision_transformer_model.pth')
    if not os.path.exists(model_path):
        logger.error("Video model (ViT) not found.")
        return "Model Unavailable"

    try:
        # Load ViT model
        model = VisionTransformer(
            img_size=64,
            patch_size=config.VISION_TRANSFORMER_PARAMS['patch_size'],
            num_classes=2,  
            dim=config.VISION_TRANSFORMER_PARAMS['dim'],
            depth=config.VISION_TRANSFORMER_PARAMS['depth'],
            heads=config.VISION_TRANSFORMER_PARAMS['heads'],
            mlp_dim=config.VISION_TRANSFORMER_PARAMS['mlp_dim']
        )
        model.load_state_dict(torch.load(model_path))
        model.eval()
        
        # Process Video
        cap = cv2.VideoCapture(file_path)
        if not cap.isOpened():
            return "Error: Could not open video"
            
        frames = []
        frame_count = 0
        skip_rate = 10 # Process every 10th frame
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % skip_rate == 0:
                frame = cv2.resize(frame, (64, 64))
                frame = frame.transpose(2, 0, 1) # HWC -> CHW for PyTorch
                frames.append(frame)
            frame_count += 1
        cap.release()
        
        if not frames:
            return "Error: No frames extracted"
            
        frames_np = np.array(frames)
        frames_tensor = torch.tensor(frames_np, dtype=torch.float32)
        
        with torch.no_grad():
            outputs = model(frames_tensor)
            _, y_pred = torch.max(outputs, 1)
            
        # Majority voting
        fake_count = (y_pred == 1).sum().item()
        real_count = (y_pred == 0).sum().item()
        total_frames = len(y_pred)
        
        confidence = max(fake_count, real_count) / total_frames
        label = "FAKE" if fake_count > real_count else "REAL"
        
        return f"{label} (Confidence: {confidence:.2f}, Frames Processed: {total_frames})"

    except Exception as e:
        logger.error(f"Video Prediction failed: {e}")
        return f"Error: {e}"

def main():
    parser = argparse.ArgumentParser(description="Deepfake Detection Inference")
    parser.add_argument('--type', type=str, required=True, choices=['text', 'audio', 'image', 'video'], help='Modality type')
    parser.add_argument('--input', type=str, required=True, help='Path to input file or text string')
    
    args = parser.parse_args()
    logger = setup_prediction_logger()
    
    print(f"\n--- Analyzing {args.type.upper()} ---")
    print(f"Input: {args.input}")
    
    result = "Unknown"
    if args.type == 'text':
        result = predict_text(args.input, logger)
    elif args.type == 'audio':
        if os.path.exists(args.input):
            result = predict_audio(args.input, logger)
        else:
            result = "Error: File not found"
    elif args.type == 'image':
        if os.path.exists(args.input):
            result = predict_image(args.input, logger)
        else:
            result = "Error: File not found"
    elif args.type == 'video':
        if os.path.exists(args.input):
            result = predict_video(args.input, logger)
        else:
            result = "Error: File not found"
            
    print(f"Result: {result}\n")

if __name__ == "__main__":
    main()
'''

with open('scripts/predict.py', 'w') as f:
    f.write(predict_content)

print("Created scripts/predict.py")
