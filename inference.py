import torch
import numpy as np
import pandas as pd
from pathlib import Path
import os
from scripts.model_training import ImprovedModel, SynapseDataset
from scripts.data_process import process_pipeline
from scripts.data_loading import WINDOW_SIZE, STEP_SIZE

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')

# Class labels mapping (adjust based on your dataset)
CLASS_LABELS = {
    0: "Class 0",
    1: "Class 1",
    2: "Class 2",
    3: "Class 3",
    4: "Class 4"
}


def load_model(model_path, num_channels=8, num_classes=5):
    """Load trained model from checkpoint"""
    model = ImprovedModel(num_channels=num_channels, num_classes=num_classes).to(device)
    model.load_state_dict(torch.load(model_path, map_location=device))
    model.eval()
    
    print(f"Model loaded from {model_path}")
    return model


def create_windows(signal, window_size=WINDOW_SIZE, step_size=STEP_SIZE):
    windows = []
    for start in range(0, len(signal) - window_size + 1, step_size):
        end = start + window_size
        window = signal[start:end, :]
        windows.append(window)
    return np.array(windows)


def inference(model, data_path):
    
    model.eval()

    print(f"Loading signal from: {data_path}")
    df = pd.read_csv(data_path)
    signal = df.values
    print(f"Signal shape: {signal.shape}")

    print("Preprocessing signal...")
    processed_signal = process_pipeline(signal)
    print(f"Processed signal shape: {processed_signal.shape}")

    print("Creating windows...")
    windows = create_windows(processed_signal)
    print(f"Number of windows: {len(windows)}")
    
    if len(windows) == 0:
        raise ValueError(f"Signal too short. Need at least {WINDOW_SIZE} samples.")
    
    # Convert to tensor: (num_windows, channels, time)
    windows_tensor = torch.tensor(windows, dtype=torch.float32)
    windows_tensor = windows_tensor.permute(0, 2, 1)  # (N, time, channels) -> (N, channels, time)
    windows_tensor = windows_tensor.to(device)
    
    # Inference
    print("Running inference...")
    with torch.no_grad():
        outputs = model(windows_tensor)
        probs = torch.softmax(outputs, dim=1)
        predictions = torch.argmax(probs, dim=1)
    
    # Aggregate predictions using majority voting
    predictions_np = predictions.cpu().numpy()
    probs_np = probs.cpu().numpy()
    
    # Majority voting
    predicted_class = int(np.bincount(predictions_np).argmax())
    
    # Average probabilities for final confidence
    avg_probs = np.mean(probs_np, axis=0)
    confidence = float(avg_probs[predicted_class])
    
    class_name = CLASS_LABELS.get(predicted_class, f"Class {predicted_class}")
    
    return predicted_class, class_name, confidence, avg_probs


if __name__ == "__main__":
    # Path to trained model
    MODEL_PATH = "model/best_model_improved.pth"
    
    # Path to signal file for inference
    SIGNAL_PATH = "Synapse_Dataset/Session1/session1_subject_1/gesture00_trial01.csv"
    
    # Load model
    print("=" * 50)
    print("Loading model...")
    print("=" * 50)
    model = load_model(MODEL_PATH)
    
    # Run inference
    print("\n" + "=" * 50)
    print("Running inference on single signal...")
    print("=" * 50)
    
    predicted_class, class_name, confidence, probabilities = inference(model, SIGNAL_PATH)
    
    # Print results
    print("\n" + "=" * 50)
    print("RESULTS")
    print("=" * 50)
    print(f"Predicted Class: {predicted_class}")
    print(f"Class Name: {class_name}")
    print(f"Confidence: {confidence:.2%}")
    print("\nClass Probabilities:")
    for i, prob in enumerate(probabilities):
        print(f"  {CLASS_LABELS.get(i, f'Class {i}')}: {prob:.4f}")