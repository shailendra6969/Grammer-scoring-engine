import sys
import os
import torch
import streamlit as st
import numpy as np

# Add parent directory to path to import src
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), '..')))

from src.feature_extractor import FeatureExtractor
from src.model import HybridModel

@st.cache_resource
def load_resources():
    """
    Loads the model and feature extractor.
    """
    extractor = FeatureExtractor()
    
    model_path = 'models/hybrid_model.pth'
    model = None
    
    if os.path.exists(model_path):
        try:
            checkpoint = torch.load(model_path, map_location=torch.device('cpu'))
            
            # Initialize model with saved dimensions
            audio_dim = checkpoint.get('audio_dim', 40) # Default fallback if not saved
            text_dim = checkpoint.get('text_dim', 2)
            
            model = HybridModel(audio_dim, text_dim)
            model.load_state_dict(checkpoint['model_state_dict'])
            model.eval() # Set to evaluation mode
        except Exception as e:
            st.error(f"Error loading model: {e}")
            model = None
        
    return extractor, model

def predict_score(extractor, model, audio_path):
    """
    Predicts the grammar score for a given audio file.
    """
    if model is None:
        return 0.0, "Model not found. Please train the model first."
        
    # Extract features
    audio_feat = extractor.extract_audio_features(audio_path)
    text = extractor.transcribe_audio(audio_path)
    text_feat = extractor.extract_text_features(text)
    
    if audio_feat is None:
        return 0.0, "Error processing audio."
        
    # Predict
    # Convert to tensors
    audio_input = torch.FloatTensor(audio_feat).unsqueeze(0) # Add batch dim
    text_input = torch.FloatTensor(text_feat).unsqueeze(0)
    
    with torch.no_grad():
        prediction = model(audio_input, text_input)
        score = float(prediction.item())
    
    # Clip score to 0-5 range
    score = max(0.0, min(5.0, score))
    
    return score, text
