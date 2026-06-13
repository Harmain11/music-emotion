# music emotion

A Streamlit-based application for predicting speech emotion, gender, and intensity from audio recordings or uploaded voice files using machine learning models.

## Overview

This project provides an interactive web interface that enables users to record their voice in real-time or upload audio files to predict emotional state, gender, or vocal intensity. It leverages pre-trained machine learning models that analyze audio features such as MFCC, chroma, and spectral contrast to classify the input speech.

## Features

- Real-time voice recording through the web interface.
- Upload support for WAV and MP3 audio files.
- Predict speech emotion, gender, or intensity based on user selection.
- Multiple machine learning models selectable for each prediction type.
- Extraction of advanced audio features for robust prediction.
- Results presented clearly in the UI with model and label information.

## Tech Stack

- Python
- Streamlit (for web interface)
- scikit-learn / joblib (for loading pre-trained models)
- librosa (audio analysis and feature extraction)
- sounddevice and soundfile (audio recording and file handling)
- NumPy (numerical computation)

## Folder Structure

- `app.py` — Main Streamlit application script containing the UI and prediction logic.
- `models/` — Directory storing pre-trained machine learning models and label encoders (in `.joblib` format).
- `Audio/` — Folder dynamically created to save recorded audio files during runtime.

## Setup

1. Clone the repository:
   ```bash
   git clone <repository_url>
   cd music-emotion
   ```
2. Install required dependencies:
   ```bash
   pip install -r requirements.txt
   ```
3. Ensure the `models` folder contains the trained `.joblib` model files and corresponding label encoders.
4. Run the app:
   ```bash
   streamlit run app.py
   ```

## Usage

- Launch the application by running `streamlit run app.py`.
- Select the prediction type: Emotion, Gender, or Intensity.
- Choose a specific model corresponding to the selected prediction type.
- Record your voice in real-time by clicking the "Start Recording" button or upload an audio file in WAV or MP3 format.
- View the predicted label result directly in the app interface.

## Status

This project is under active development.