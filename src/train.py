import os
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader as TorchDataLoader
from tqdm import tqdm
from src.data_loader import DataLoader
from src.feature_extractor import FeatureExtractor
from src.model import HybridModel

class GrammarDataset(Dataset):
    def __init__(self, X_audio, X_text, y):
        self.X_audio = torch.FloatTensor(X_audio)
        self.X_text = torch.FloatTensor(X_text)
        self.y = torch.FloatTensor(y)
        
    def __len__(self):
        return len(self.y)
    
    def __getitem__(self, idx):
        return self.X_audio[idx], self.X_text[idx], self.y[idx]

def main():
    print("Initializing Training Pipeline (PyTorch)...")
    
    # Initialize components
    loader = DataLoader()
    extractor = FeatureExtractor()
    
    # Load Data
    try:
        train_df, _ = loader.load_data()
    except FileNotFoundError as e:
        print(f"Error: {e}")
        print("Please ensure 'data/train.csv' exists.")
        return

    # Check for audio directory
    if not os.path.exists(loader.train_audio_dir):
        print(f"Error: Audio directory '{loader.train_audio_dir}' not found.")
        print("Cannot proceed with training without audio files.")
        return

    print(f"Found {len(train_df)} training samples.")
    
    # Feature Extraction
    print("Extracting features (this may take a while)...")
    X_audio = []
    X_text = []
    y = []
    
    # Create cache directory
    os.makedirs('cache', exist_ok=True)
    
    for idx, row in tqdm(train_df.iterrows(), total=len(train_df)):
        file_path = row['path']
        label = row['label']
        
        if not os.path.exists(file_path):
            continue
            
        # Audio Features
        audio_feat = extractor.extract_audio_features(file_path)
        if audio_feat is None:
            continue
            
        # Text Features
        text = extractor.transcribe_audio(file_path)
        text_feat = extractor.extract_text_features(text)
        
        X_audio.append(audio_feat)
        X_text.append(text_feat)
        y.append(label)
        
    if not X_audio:
        print("No valid data processed. Exiting.")
        return
        
    X_audio = np.array(X_audio)
    X_text = np.array(X_text)
    y = np.array(y)
    
    print(f"Processed {len(X_audio)} samples.")
    
    # Create Dataset and Loader
    dataset = GrammarDataset(X_audio, X_text, y)
    train_loader = TorchDataLoader(dataset, batch_size=16, shuffle=True)
    
    # Create Model
    audio_dim = X_audio.shape[1]
    text_dim = X_text.shape[1]
    
    model = HybridModel(audio_dim, text_dim)
    criterion = nn.MSELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)
    
    # Train
    print("Starting training...")
    model.train()
    epochs = 50
    
    for epoch in range(epochs):
        total_loss = 0
        for audio_batch, text_batch, label_batch in train_loader:
            optimizer.zero_grad()
            
            outputs = model(audio_batch, text_batch)
            loss = criterion(outputs.squeeze(), label_batch)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        avg_loss = total_loss / len(train_loader)
        if (epoch + 1) % 5 == 0:
            print(f"Epoch [{epoch+1}/{epochs}], Loss: {avg_loss:.4f}")
    
    # Save Model
    os.makedirs('models', exist_ok=True)
    
    # Save model state dict and dimensions for inference
    torch.save({
        'model_state_dict': model.state_dict(),
        'audio_dim': audio_dim,
        'text_dim': text_dim
    }, 'models/hybrid_model.pth')
    
    print("Model saved to 'models/hybrid_model.pth'")

if __name__ == "__main__":
    main()
