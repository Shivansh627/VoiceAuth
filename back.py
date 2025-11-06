import os
import numpy as np
import librosa
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks, utils
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from tqdm import tqdm
import matplotlib.pyplot as plt

# Disable TensorFlow warnings
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

# ------------------ Path Setup ------------------ #
DATA_DIR = os.path.join(os.path.dirname(__file__), "kagglehub", "datasets", "birdy654", "deep-voice-deepfake-voice-recognition", "versions", "2", "KAGGLE", "AUDIO")
REAL_DIR = os.path.join(DATA_DIR, "REAL")
FAKE_DIR = os.path.join(DATA_DIR, "FAKE")

# Verify paths
assert os.path.exists(REAL_DIR), f"Real audio directory not found: {REAL_DIR}"
assert os.path.exists(FAKE_DIR), f"Fake audio directory not found: {FAKE_DIR}"

# ------------------ Res2Net Block ------------------ #
def res2net_block(x, filters, scales=4):
    split_channels = filters // scales
    branches = []
    
    # First branch (1x1 conv)
    branches.append(layers.Conv2D(split_channels, 1, padding="same", activation="relu")(x))
    
    # Subsequent branches (3x3 conv)
    for _ in range(1, scales):
        branches.append(layers.Conv2D(split_channels, 3, padding="same", activation="relu")(branches[-1]))
    
    # Concatenate and fuse
    out = layers.Concatenate(axis=-1)(branches)
    out = layers.Conv2D(filters, 1, padding="same")(out)
    out = layers.BatchNormalization()(out)
    return layers.Activation("relu")(out)

# ------------------ Model Architecture ------------------ #
def build_res2net(input_shape, num_classes):
    inputs = layers.Input(shape=input_shape)
    x = layers.Conv2D(32, 3, padding="same", activation="relu")(inputs)
    x = res2net_block(x, 64)
    x = res2net_block(x, 128)
    x = res2net_block(x, 256)
    x = layers.GlobalAveragePooling2D()(x)
    x = layers.Dense(128, activation="relu")(x)
    outputs = layers.Dense(num_classes, activation="softmax", dtype="float32")(x)  # Ensure softmax in float32
    
    model = models.Model(inputs, outputs)
    model.compile(optimizer="adam", loss="sparse_categorical_crossentropy", metrics=["accuracy"])
    return model

# ------------------ Data Loading ------------------ #
def load_audio_files(file_dir, label, max_files=20, max_duration=3.0):
    features, labels = [], []
    files = [f for f in os.listdir(file_dir) if f.endswith(".wav")][:max_files]
    
    # Create temporary directory for processing
    temp_dir = os.path.join(os.path.dirname(__file__), "temp_audio")
    os.makedirs(temp_dir, exist_ok=True)
    
    for file in tqdm(files, desc=f"Loading {label}"):
        file_path = os.path.join(file_dir, file)
        try:
            # Process one file at a time and clean up immediately
            temp_file = os.path.join(temp_dir, "temp.npy")
            
            # Load and process audio with reduced duration
            audio, sr = librosa.load(file_path, duration=max_duration, mono=True)
            mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
            
            # Save features temporarily
            np.save(temp_file, mfcc)
            
            # Load back and append
            features.append(np.load(temp_file))
            labels.append(label)
            
            # Clean up
            os.remove(temp_file)
            
        except Exception as e:
            print(f"Error extracting features: {e}")
            continue
    
    # Clean up temp directory
    try:
        os.rmdir(temp_dir)
    except:
        pass
    
    return features, labels

# Load real and fake audio
real_features, real_labels = load_audio_files(REAL_DIR, label=0)
fake_features, fake_labels = load_audio_files(FAKE_DIR, label=1)

# Combine and pad MFCCs
max_length = max(mfcc.shape[1] for mfcc in real_features + fake_features)
X = np.array([np.pad(mfcc, ((0, 0), (0, max_length - mfcc.shape[1]))) for mfcc in real_features + fake_features])
y = np.array(real_labels + fake_labels)

# Reshape for CNN (add channel dimension)
X = np.expand_dims(X, axis=-1)  # Shape: (N, 40, max_length, 1)

# ------------------ Model Functions ------------------ #
def train_model():
    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Training
    model = build_res2net(input_shape=X_train.shape[1:], num_classes=2)
    
    # Callbacks
    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=3)
    checkpoint = callbacks.ModelCheckpoint("best_res2net_model.keras", save_best_only=True)
    
    history = model.fit(
        X_train, y_train,
        validation_data=(X_test, y_test),
        batch_size=8,
        epochs=10,
        callbacks=[early_stop, checkpoint]
    )
    
    return model, history

def analyze_audio_file(file_path, model=None):
    """Analyze a single audio file and return the prediction."""
    try:
        # Load and preprocess the audio file
        audio, sr = librosa.load(file_path, duration=5.0)
        mfcc = librosa.feature.mfcc(y=audio, sr=sr, n_mfcc=40)
        
        # Pad the MFCC to match training dimensions
        max_length = X.shape[2]  # Use the same padding as training data
        padded_mfcc = np.pad(mfcc, ((0, 0), (0, max_length - mfcc.shape[1])))
        
        # Reshape for model input
        input_data = np.expand_dims(np.expand_dims(padded_mfcc, axis=0), axis=-1)
        
        # Load model if not provided
        if model is None:
            model = models.load_model("best_res2net_model.keras")
        
        # Get prediction
        prediction = model.predict(input_data)
        probability = float(prediction[0][1])  # Probability of being fake
        
        return {
            "is_fake": probability > 0.5,
            "fake_probability": probability,
            "real_probability": 1 - probability
        }
        
    except Exception as e:
        raise Exception(f"Error analyzing audio file: {str(e)}")

if __name__ == "__main__":
    # Train the model if running as main script
    model, history = train_model()
    
    # Plot training history
    plt.plot(history.history["accuracy"], label="Train Accuracy")
    plt.plot(history.history["val_accuracy"], label="Val Accuracy")
    plt.legend()
    plt.show()