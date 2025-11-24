# Deploying to Streamlit Cloud

Your app is ready for deployment! Streamlit Cloud is a free platform to host Streamlit apps.

## 1. Prerequisites

I have already created the necessary configuration files for you:
- `packages.txt`: Tells Streamlit to install `ffmpeg` and `java` (for grammar checking).
- `requirements.txt`: Lists Python dependencies.

## 2. Prepare Your Repository

You need to push this code to GitHub.
1.  **Create a new repository** on GitHub.
2.  **Upload files**:
    - `app/` folder
    - `src/` folder
    - `models/` folder (Make sure `hybrid_model.pth` is inside!)
    - `packages.txt`
    - `requirements.txt`
    - `.streamlit/config.toml` (Optional, but good for stability)

> [!IMPORTANT]
> **Model File**: You MUST upload the trained model (`models/hybrid_model.pth`) to the repository. The app needs it to make predictions.
> **Data**: You do NOT need to upload the `data/` folder or audio files unless you want to re-train on the cloud (not recommended).

## 3. Deploy

1.  Go to [share.streamlit.io](https://share.streamlit.io/).
2.  Log in with GitHub.
3.  Click **"New app"**.
4.  Select your repository, branch (usually `main`), and the main file path:
    - Main file path: `app/app.py`
5.  Click **"Deploy!"**.

## 4. Troubleshooting Cloud Deployment

- **"FileNotFoundError: models/hybrid_model.pth"**: You forgot to upload the model file.
- **"ffmpeg not found"**: Ensure `packages.txt` is in the root of your repository.
- **"Java not found"**: Ensure `packages.txt` contains `default-jre`.
