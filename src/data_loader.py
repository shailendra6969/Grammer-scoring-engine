import pandas as pd
import numpy as np
import os
from sklearn.model_selection import train_test_split

class DataLoader:
    def __init__(self, data_dir='data'):
        self.data_dir = data_dir
        self.train_csv_path = os.path.join(data_dir, 'train.csv')
        self.test_csv_path = os.path.join(data_dir, 'test.csv')
        self.train_audio_dir = os.path.join(data_dir, 'audios_train')
        self.test_audio_dir = os.path.join(data_dir, 'audios_test')

    def load_data(self):
        """
        Loads train and test CSVs.
        """
        if not os.path.exists(self.train_csv_path):
            raise FileNotFoundError(f"Train CSV not found at {self.train_csv_path}")
            
        train_df = pd.read_csv(self.train_csv_path)
        
        # Add full paths
        train_df['path'] = train_df['filename'].apply(lambda x: os.path.join(self.train_audio_dir, x))
        
        if os.path.exists(self.test_csv_path):
            test_df = pd.read_csv(self.test_csv_path)
            test_df['path'] = test_df['filename'].apply(lambda x: os.path.join(self.test_audio_dir, x))
        else:
            test_df = None
            
        return train_df, test_df

    def split_data(self, df, test_size=0.2):
        """
        Splits the training data into train and validation sets.
        """
        return train_test_split(df, test_size=test_size, random_state=42)
