# Grammar Scoring Engine Walkthrough

I have implemented the Grammar Scoring Engine with a modular architecture. Here is how to set it up and run it.

## 1. Environment Setup

First, ensure you have the required dependencies installed. You can install them using `pip`:

```bash
pip install -r requirements.txt
```

> [!NOTE]
> The project requires `tensorflow`, `librosa`, `transformers`, `language-tool-python`, and `streamlit`.
> **Important**: For audio processing (Whisper), you need `ffmpeg`.
> I have included a setup script to handle this automatically without admin rights:
> ```bash
> python3 setup_ffmpeg.py
> ```

## 2. Project Structure

The project is organized as follows:

- `src/`: Core logic modules.
    - `feature_extractor.py`: Handles audio feature extraction (MFCC) and text processing (Whisper + Grammar).
    - `data_loader.py`: Loads and prepares the dataset from CSVs.
    - `model.py`: Defines the Hybrid Neural Network (Audio + Text branches).
    - `train.py`: Main training script.
- `app/`: Streamlit application.
    - `app.py`: Main app entry point.
    - `utils.py`: Helper functions for the app.
- `models/`: Directory where the trained model `hybrid_model.pth` will be saved.

## 3. Training the Model

To train the model, run the training script from the root directory:

```bash
python3 -m src.train
```

> [!IMPORTANT]
> **Missing Data**: The training script requires the `data/audios_train` directory to exist and contain the audio files listed in `train.csv`. Currently, these files are missing from the workspace. The script will check for them and exit gracefully if not found.

## 4. Running the Application

To start the web interface, use Streamlit:

```bash
streamlit run app/app.py
```

The app allows you to:
1.  Upload an audio file (WAV/MP3).
2.  View the waveform.
3.  See the transcription and grammar analysis.
4.  Get a predicted score (0-5) based on the trained model.

## 5. Troubleshooting

### "Audio directory not found"
This is expected if you haven't added the audio files yet. The script checks for `data/audios_train` and exits if missing.

### "Could not initialize LanguageTool"
This warning appears if Java is not installed. The engine will still work but will skip grammar checking (grammar error count will be 0).
- **Fix**: Install Java (JRE/JDK) on your system.

### Streamlit Warnings
If you see "missing ScriptRunContext", ensure you are running the app with `streamlit run`, NOT `python`:
```bash
# Correct
streamlit run app/app.py

# Incorrect
python app/app.py
```
