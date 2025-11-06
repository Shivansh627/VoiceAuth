import os
import numpy as np
import librosa
from sklearn.preprocessing import StandardScaler
from sklearn.ensemble import RandomForestClassifier
import joblib

# ------------------ Feature Extraction ------------------ #
def extract_features(file_path, duration=5.0):
    """Extract audio features from a file."""
    try:
        # Load audio file
        y, sr = librosa.load(file_path, duration=duration)
        
        # Extract features
        mfcc = librosa.feature.mfcc(y=y, sr=sr, n_mfcc=13)
        chroma = librosa.feature.chroma_stft(y=y, sr=sr)
        mel = librosa.feature.melspectrogram(y=y, sr=sr)
        
        # Compute statistics
        features = []
        for feat in [mfcc, chroma, mel]:
            features.extend([
                np.mean(feat, axis=1),
                np.std(feat, axis=1),
                np.max(feat, axis=1),
                np.min(feat, axis=1)
            ])
        
        return np.concatenate(features)
    except Exception as e:
        print(f"Error extracting features: {str(e)}")
        return None

# ------------------ Model Training ------------------ #
def train_model(real_dir, fake_dir):
    """Train a model on the audio data."""
    features = []
    labels = []
    
    # Load real audio files
    for file in os.listdir(real_dir):
        if file.endswith('.wav'):
            feat = extract_features(os.path.join(real_dir, file))
            if feat is not None:
                features.append(feat)
                labels.append(0)  # 0 for real
    
    # Load fake audio files
    for file in os.listdir(fake_dir):
        if file.endswith('.wav'):
            feat = extract_features(os.path.join(fake_dir, file))
            if feat is not None:
                features.append(feat)
                labels.append(1)  # 1 for fake
    
    # Convert to numpy arrays
    X = np.array(features)
    y = np.array(labels)
    
    # Scale features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train model
    model = RandomForestClassifier(n_estimators=100, random_state=42)
    model.fit(X_scaled, y)
    
    # Save model and scaler
    joblib.dump(model, 'voice_model.joblib')
    joblib.dump(scaler, 'voice_scaler.joblib')
    
    return model, scaler

# ------------------ Prediction ------------------ #
def analyze_audio(file_path):
    """Analyze a single audio file."""
    try:
        # Load model and scaler
        model = joblib.load('voice_model.joblib')
        scaler = joblib.load('voice_scaler.joblib')
        
        # Extract features
        features = extract_features(file_path)
        if features is None:
            raise ValueError("Failed to extract features from audio file")
        
        # Scale features
        features_scaled = scaler.transform(features.reshape(1, -1))
        
        # Get prediction
        prediction = model.predict_proba(features_scaled)[0]
        
        return {
            "is_fake": bool(prediction[1] > 0.5),
            "fake_probability": float(prediction[1]),
            "real_probability": float(prediction[0])
        }
    except Exception as e:
        raise Exception(f"Error analyzing audio: {str(e)}")

if __name__ == "__main__":
    # Set up paths
    data_dir = os.path.join(os.path.dirname(__file__), "kagglehub", "datasets", "birdy654", 
                           "deep-voice-deepfake-voice-recognition", "versions", "2", "KAGGLE", "AUDIO")
    real_dir = os.path.join(data_dir, "REAL")
    fake_dir = os.path.join(data_dir, "FAKE")
    
    # Train model
    print("Training model...")
    train_model(real_dir, fake_dir)
    print("Model training completed!")