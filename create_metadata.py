import os
import pandas as pd
from src.config import config

def create_text_metadata():
    config.ensure_directories()
    
    data = {
        'text': [
            "This is a real news article about the election.",
            "Shocking revelation! Aliens found in backyard!",
            "The scientific study confirms the results.",
            "You won't believe what this celebrity did!",
            "The stock market saw a slight increase today.",
            "Free money! Click here to claim your prize.",
            "A profound analysis of the socio-economic factors.",
            "Deep state conspiracy revealed in secret documents!",
            "The weather forecast predicts rain tomorrow.",
            "Miracle cure for all diseases discovered by mom!"
        ],
        'label': [0, 1, 0, 1, 0, 1, 0, 1, 0, 1]
    }
    
    df = pd.DataFrame(data)
    target_file = os.path.join(config.RAW_DATA_DIR, 'metadata_texts.csv')
    df.to_csv(target_file, index=False)
    print(f"Created {target_file}")

if __name__ == "__main__":
    create_text_metadata()
