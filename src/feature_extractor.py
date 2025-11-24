import librosa
import numpy as np
import language_tool_python
from transformers import pipeline
import torch
import os

class FeatureExtractor:
    def __init__(self):
        try:
            self.grammar_tool = language_tool_python.LanguageTool('en-US')
        except Exception as e:
            print(f"Warning: Could not initialize LanguageTool (Java missing?): {e}")
            self.grammar_tool = None

        self.asr_pipe = pipeline(
            "automatic-speech-recognition",
            model="openai/whisper-small", # Using small for speed/memory balance
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

    def extract_audio_features(self, file_path):
        """
        Extracts MFCC, Chroma, and Spectral Contrast features from an audio file.
        Returns a dictionary of mean feature values.
        """
        try:
            y, sr = librosa.load(file_path, sr=16000)
            features = {
                'mfcc': librosa.feature.mfcc(y=y, sr=sr, n_mfcc=40),
                'chroma': librosa.feature.chroma_stft(y=y, sr=sr),
                'contrast': librosa.feature.spectral_contrast(y=y, sr=sr)
            }
            # Return mean of features
            return np.concatenate([np.mean(v, axis=1) for v in features.values()])
        except Exception as e:
            print(f"Error processing audio {file_path}: {e}")
            return None

    def transcribe_audio(self, file_path):
        """
        Transcribes audio file to text using Whisper.
        """
        try:
            result = self.asr_pipe(file_path)
            return result["text"]
        except Exception as e:
            print(f"Error transcribing {file_path}: {e}")
            return ""

    def analyze_grammar(self, text):
        """
        Analyzes text for grammar errors.
        Returns error count and a vector of error types (simplified).
        """
        if not text:
            return {'error_count': 0, 'matches': []}
            
        if self.grammar_tool is None:
            return {'error_count': 0, 'matches': []}
        
        try:
            matches = self.grammar_tool.check(text)
            return {
                'error_count': len(matches),
                'matches': matches
            }
        except Exception as e:
            print(f"Error checking grammar: {e}")
            return {'error_count': 0, 'matches': []}

    def extract_text_features(self, text):
        """
        Extracts numerical features from text for the model.
        Currently returns [error_count, word_count].
        """
        grammar_stats = self.analyze_grammar(text)
        word_count = len(text.split())
        return np.array([grammar_stats['error_count'], word_count])
