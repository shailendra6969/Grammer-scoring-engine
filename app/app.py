import streamlit as st
import os
import sys

# Trigger FFmpeg setup
try:
    import src
except ImportError:
    pass # Might fail if run directly, but utils imports it anyway
import tempfile
import matplotlib.pyplot as plt
import librosa
import numpy as np
from utils import load_resources, predict_score

def plot_waveform(audio_path):
    y, sr = librosa.load(audio_path)
    fig, ax = plt.subplots(figsize=(10, 3))
    librosa.display.waveshow(y, sr=sr, ax=ax)
    ax.set_title("Waveform")
    return fig

def main():
    st.set_page_config(page_title="Grammar Scoring Engine", page_icon="🎙️")
    
    st.title("🎙️ Grammar Scoring Engine")
    st.markdown("Upload a voice sample to evaluate grammar proficiency.")
    
    # Load resources
    with st.spinner("Loading resources..."):
        extractor, model = load_resources()
        
    if model is None:
        st.warning("⚠️ Model not found. Please run `python src/train.py` to train the model first.")
    
    uploaded_file = st.file_uploader("Upload Audio (WAV/MP3)", type=["wav", "mp3"])
    
    if uploaded_file:
        # Save to temp file
        with tempfile.NamedTemporaryFile(delete=False, suffix=os.path.splitext(uploaded_file.name)[1]) as tmp_file:
            tmp_file.write(uploaded_file.getvalue())
            tmp_path = tmp_file.name
            
        st.audio(tmp_path)
        
        # Display Waveform
        st.pyplot(plot_waveform(tmp_path))
        
        if st.button("Analyze & Score"):
            with st.spinner("Analyzing..."):
                score, result = predict_score(extractor, model, tmp_path)
                
                if isinstance(result, str) and "Error" in result: # Handle error message
                     st.error(result)
                else:
                    transcription = result
                    
                    # Display Results
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.metric("Predicted Score", f"{score:.2f} / 5.0")
                        st.progress(score / 5.0)
                        
                    with col2:
                        grammar_stats = extractor.analyze_grammar(transcription)
                        st.metric("Grammar Errors", grammar_stats['error_count'])
                        
                    st.subheader("Transcription")
                    st.info(transcription)
                    
                    if grammar_stats['error_count'] > 0:
                        st.subheader("Grammar Issues")
                        for match in grammar_stats['matches']:
                            st.write(f"- {match.message}")
                            st.caption(f"Context: ...{match.context}...")

        # Cleanup
        os.unlink(tmp_path)

if __name__ == "__main__":
    main()
