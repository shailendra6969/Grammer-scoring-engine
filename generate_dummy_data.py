import numpy as np
import scipy.io.wavfile as wav
import os
import pandas as pd

def generate_dummy_audio(filename, duration=1.0, sr=16000):
    t = np.linspace(0, duration, int(sr * duration), endpoint=False)
    # Generate a simple sine wave
    audio = 0.5 * np.sin(2 * np.pi * 440 * t)
    wav.write(filename, sr, (audio * 32767).astype(np.int16))

def main():
    print("Generating dummy audio files...")
    
    # Read train.csv to get filenames
    if os.path.exists('data/train.csv'):
        df = pd.read_csv('data/train.csv')
        # Generate for first 5 files only to save time/space for testing
        for i, row in df.head(5).iterrows():
            fname = row['filename']
            path = os.path.join('data/audios_train', fname)
            generate_dummy_audio(path)
            print(f"Generated {path}")
    else:
        print("data/train.csv not found")

if __name__ == "__main__":
    main()
