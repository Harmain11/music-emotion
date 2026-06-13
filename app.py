import streamlit as st
import joblib
import librosa
import numpy as np
import os
import soundfile as sf
import io
import sounddevice as sd

# Load the saved models from files
models_folder = 'models'  # Update this with the actual path
model_files = [f for f in os.listdir(models_folder) if f.endswith('.joblib')]  # Assumes models are saved as .joblib

models = {}
for model_file in model_files:
    model_name = model_file.split('.')[0]  # Get model name from filename
    model_path = os.path.join(models_folder, model_file)
    models[model_name] = joblib.load(model_path)

# Define function to extract features from audio (MFCC, Chroma, Spectral Contrast, and Duration)
def extract_features(audio_file):
    # Load audio file
    audio, sr = librosa.load(audio_file, sr=None)
    
    # Extract features (MFCC, Chroma, Spectral Contrast)
    mfcc = np.mean(librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=13).T, axis=0)  # MFCC
    chroma = np.mean(librosa.feature.chroma_stft(y=audio, sr=sr).T, axis=0)  # Chroma
    spectral_contrast = np.mean(librosa.feature.spectral_contrast(y=audio, sr=sr).T, axis=0)  # Spectral Contrast
    
    # Extract the duration of the audio (in seconds)
    duration = librosa.get_duration(y=audio, sr=sr)
    
    # Combine all features into one array, adding the duration as the last feature
    return np.hstack([mfcc, chroma, spectral_contrast, duration])

# Streamlit UI
st.title("Speech Emotion, Gender, and Intensity Prediction")

# Step 1: Select what to predict (Emotion, Gender, or Intensity)
prediction_type = st.radio("Select what to predict:", ("Emotion", "Gender", "Intensity"))

# Step 2: Show available models based on prediction type
if prediction_type == "Emotion":
    available_models = [model for model in models if "emotion" in model.lower()]
elif prediction_type == "Gender":
    available_models = [model for model in models if "gender" in model.lower()]
elif prediction_type == "Intensity":
    available_models = [model for model in models if "intensity" in model.lower()]

# Let the user select a model from the available models
selected_model = st.selectbox("Select a model for prediction", available_models)

# Load the corresponding LabelEncoder
label_encoder_path = os.path.join(models_folder, f"{prediction_type.lower()}_label_encoder.joblib")
label_encoder = joblib.load(label_encoder_path)  # Load the encoder specific to the prediction type

# Step 3: Audio recording section
st.subheader("Record your voice in real-time")

# Button to start recording
if st.button("Start Recording"):
    # Set the parameters for the recording
    samplerate = 16000  # Sample rate (Hz)
    duration = 5  # Duration of the recording in seconds
    channels = 1  # Mono recording

    # Create "Audio" folder if it doesn't exist
    if not os.path.exists("Audio"):
        os.makedirs("Audio")

    # Inform the user that recording is starting
    st.write("Recording started...")

    # Record the audio using sounddevice
    audio_data = sd.rec(int(samplerate * duration), samplerate=samplerate, channels=channels, dtype='float32')
    sd.wait()  # Wait until the recording is finished
    
    # Save the recorded audio to the "Audio" folder
    audio_filename = os.path.join("Audio", "recorded_audio.wav")
    sf.write(audio_filename, audio_data, samplerate)

    # Inform the user that the recording has been saved
    st.write(f"Recording saved as {audio_filename}")

    # Convert the numpy array to a BytesIO object for librosa
    audio_file = io.BytesIO()
    sf.write(audio_file, audio_data, samplerate, format='WAV')
    audio_file.seek(0)  # Reset file pointer to the start

    # Extract features from the recorded audio
    features = extract_features(audio_file)
    features = features.reshape(1, -1)

    # Make the prediction using the selected model
    model = models[selected_model]
    prediction = model.predict(features)
    
    # Decode the prediction to get the original label
    predicted_label = label_encoder.inverse_transform(prediction)
    
    st.write(f"Prediction from the {selected_model} model:")
    st.write(f"Predicted Label: {predicted_label[0]}")

else:
    st.write("Click 'Start Recording' to begin.")

# Step 4: Upload voice file section
st.subheader("Or Upload a Voice File")

# Provide an option to upload an audio file
uploaded_file = st.file_uploader("Choose a WAV or MP3 file", type=["wav", "mp3"])

if uploaded_file is not None:
    # Convert the uploaded file to a BytesIO object
    audio_file = io.BytesIO(uploaded_file.read())

    # Extract features from the uploaded audio
    features = extract_features(audio_file)
    features = features.reshape(1, -1)

    # Make the prediction using the selected model
    model = models[selected_model]
    prediction = model.predict(features)
    
    # Decode the prediction to get the original label
    predicted_label = label_encoder.inverse_transform(prediction)
    
    st.write(f"Prediction from the {selected_model} model:")
    st.write(f"Predicted Label: {predicted_label[0]}")
