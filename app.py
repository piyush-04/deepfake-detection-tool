import os
# Suppress TensorFlow oneDNN warning
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'

import warnings
# Suppress warnings
warnings.filterwarnings("ignore")

import gradio as gr
import joblib
import numpy as np
import logging
from src.config import config
from src.utils.logger import setup_logger

# Setup Logging
logger = setup_logger('gradio_ui', os.path.join(config.LOG_DIR, 'gradio_ui.log'))

# --- Prediction Functions (Mirrors predict.py logic) ---

def predict_text(text):
    if not text:
        return "Please enter some text."
    
    logger.info(f"Analyzing text: {text[:50]}...")
    model_path = os.path.join(config.MODEL_DIR, 'text_model.pkl')
    
    if not os.path.exists(model_path):
        return "Error: Text Model not found."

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
        logger.error(f"Text prediction failed: {e}")
        return f"Error: {str(e)}"

def predict_audio(file_path):
    if file_path is None:
        return "Please upload an audio file."
        
    logger.info(f"Analyzing audio: {file_path}")
    try:
        from src.processing.audio_processing import process_audio
    except ImportError as e:
        return f"Error importing audio processing: {e}"

    model_path = os.path.join(config.MODEL_DIR, 'svm_model.pkl')
    if not os.path.exists(model_path):
        return "Error: Audio Model not found."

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
        logger.error(f"Audio prediction failed: {e}")
        return f"Error: {str(e)}"

def predict_image(image_input):
    if image_input is None:
        return "Please upload an image."

    logger.info("Analyzing image...")
    
    try:
        import tensorflow as tf
        import cv2
    except ImportError as e:
        return f"Error importing image libraries: {e}"
        
    file_path = image_input # Assuming type='filepath'
    
    model_path = os.path.join(config.MODEL_DIR, 'cnn_model.h5')
    if not os.path.exists(model_path):
        return "Error: Image Model (CNN) not found."

    try:
        # Load CNN model
        model = tf.keras.models.load_model(model_path)
        
        # Preprocess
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
        logger.error(f"Image prediction failed: {e}")
        return f"Error: {str(e)}"

def predict_video(video_input):
    if video_input is None:
        return "Please upload a video."
        
    logger.info(f"Analyzing video: {video_input}")
    
    try:
        import torch
        import cv2
        from src.models.vision_transformer import VisionTransformer
    except ImportError as e:
        return f"Error importing video libraries: {e}"

    model_path = os.path.join(config.MODEL_DIR, 'vision_transformer_model.pth')
    if not os.path.exists(model_path):
        return "Error: Video Model (ViT) not found."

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
        cap = cv2.VideoCapture(video_input)
        if not cap.isOpened():
            return "Error: Could not open video"
            
        frames = []
        frame_count = 0
        skip_rate = 10 
        
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            if frame_count % skip_rate == 0:
                frame = cv2.resize(frame, (64, 64))
                frame = frame.transpose(2, 0, 1) # HWC -> CHW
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
        
        confidence = max(fake_count, real_count) / total_frames if total_frames > 0 else 0
        label = "FAKE" if fake_count > real_count else "REAL"
        
        return f"{label} (Confidence: {confidence:.2f}, Frames Processed: {total_frames})"

    except Exception as e:
        logger.error(f"Video prediction failed: {e}")
        return f"Error: {str(e)}"

# --- Gradio UI Layout ---

with gr.Blocks(title="Deepfake Detection System") as demo:
    gr.Markdown(
        """
        # 🕵️‍♂️ Multidisciplinary Deepfake Detection
        Select a modality below to analyze content.
        """
    )
    
    with gr.Tabs():
        # Text Tab
        with gr.TabItem("Text Analysis"):
            with gr.Row():
                with gr.Column():
                    text_input = gr.Textbox(label="Enter Text to Analyze", placeholder="Type or paste text here...", lines=5)
                    text_btn = gr.Button("Analyze Text", variant="primary")
                with gr.Column():
                    text_output = gr.Label(label="Prediction Result")
            text_btn.click(predict_text, inputs=text_input, outputs=text_output)

        # Audio Tab
        with gr.TabItem("Audio Analysis"):
            with gr.Row():
                with gr.Column():
                    audio_input = gr.Audio(label="Upload Audio File", type="filepath")
                    audio_btn = gr.Button("Analyze Audio", variant="primary")
                with gr.Column():
                    audio_output = gr.Label(label="Prediction Result")
            audio_btn.click(predict_audio, inputs=audio_input, outputs=audio_output)

        # Image Tab
        with gr.TabItem("Image Analysis"):
            with gr.Row():
                with gr.Column():
                    image_input = gr.Image(label="Upload Image", type="filepath")
                    image_btn = gr.Button("Analyze Image", variant="primary")
                with gr.Column():
                    image_output = gr.Label(label="Prediction Result")
            image_btn.click(predict_image, inputs=image_input, outputs=image_output)

        # Video Tab
        with gr.TabItem("Video Analysis"):
            with gr.Row():
                with gr.Column():
                    video_input = gr.Video(label="Upload Video", format="mp4")
                    video_btn = gr.Button("Analyze Video", variant="primary")
                with gr.Column():
                    video_output = gr.Label(label="Prediction Result")
            video_btn.click(predict_video, inputs=video_input, outputs=video_output)

if __name__ == "__main__":
    demo.launch(share=False, inbrowser=True)
