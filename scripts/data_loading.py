import os
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from scripts.data_process import process_pipeline

DATASET_PATH = 'Synapse_Dataset'
WINDOW_SIZE = 256
STEP_SIZE = 32

def load_data(dataset_path=DATASET_PATH):
    local_data = []
    local_labels = []
    for root, _, files in os.walk(dataset_path):
        for file in files:
            if file.endswith('.csv'):
                label = int(file.split('_')[0][-2:])
                file_path = os.path.join(root, file)
                df = pd.read_csv(file_path)
                signal = df.values
                local_data.append(signal)
                local_labels.append(label)
    
    return np.array(local_data), np.array(local_labels)

def preprocess_data(X_files):
    processed_signals = []
    for signal in X_files:
        processed_signal = process_pipeline(signal)
        processed_signals.append(processed_signal)
    return np.array(processed_signals)

def create_windows(X_files, y_files):
    all_windows = []
    all_labels = []
    
    for i in range(len(X_files)):
        signal = X_files[i]
        label = y_files[i]

        for start in range(0, len(signal) - WINDOW_SIZE + 1, STEP_SIZE):
            end = start + WINDOW_SIZE
            window = signal[start:end, :]
            
            all_windows.append(window)
            all_labels.append(label)
    
    return np.array(all_windows), np.array(all_labels)

def loading_pipeline():
    print("Loading data...")
    X_files, y_files = load_data()
    
    print(f"Total files loaded: {len(X_files)}")
    
    print("Preprocessing signals...")
    X_processed = preprocess_data(X_files)
    
    print("Splitting files into train/val/test...")
    X_train_files, X_temp, y_train_files, y_temp = train_test_split(X_processed, y_files, test_size=0.2, stratify=y_files, random_state=42)
    X_test_files, X_val_files, y_test_files, y_val_files = train_test_split(X_temp, y_temp, test_size=0.5, stratify=y_temp, random_state=42)
    
    print(f"Train files: {len(X_train_files)}, Val files: {len(X_val_files)}, Test files: {len(X_test_files)}")
    
    print("Creating windows from train files...")
    X_train, y_train = create_windows(X_train_files, y_train_files)
    
    print("Creating windows from validation files...")
    X_val, y_val = create_windows(X_val_files, y_val_files)
    
    print("Creating windows from test files...")
    X_test, y_test = create_windows(X_test_files, y_test_files)
    
    print(f"\nFinal window counts:")
    print(f"Train windows: {len(X_train)}, Val windows: {len(X_val)}, Test windows: {len(X_test)}")
    
    return X_train, X_val, X_test, y_train, y_val, y_test

if __name__ == "__main__":
    X_train, X_val, X_test, y_train, y_val, y_test = loading_pipeline()
    print(f'\nLoading Pipeline Complete!')
    print(f'Train shape: {X_train.shape}, Train labels shape: {y_train.shape}')
    print(f'Val shape: {X_val.shape}, Val labels shape: {y_val.shape}')
    print(f'Test shape: {X_test.shape}, Test labels shape: {y_test.shape}')