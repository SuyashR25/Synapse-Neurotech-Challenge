# Synapse: EMG Signal Classification for Gesture Recognition

A deep learning pipeline for classifying hand gestures from multi-channel Surface Electromyography (sEMG) signals using a hybrid CNN-LSTM architecture with attention mechanisms.

## Overview

This project implements an end-to-end solution for EMG signal classification, including:
- **Signal Processing Pipeline**: Noise filtering and feature extraction
- **Data Loading & Augmentation**: Windowing and augmentation strategies
- **Model Training**: Improved CNN with residual connections and squeeze-excitation attention
- **Inference System**: Fast and reliable gesture classification from new signals

## Project Structure

```
Synapse/
├── scripts/
│   ├── data_loading.py           # Data loading and windowing
│   ├── data_process.py           # Signal preprocessing pipeline
│   ├── data_augmentation.py      # EMG-specific augmentation techniques
│   ├── model_training.py         # Model architecture and training loop
│   ├── evalutation.py            # Evaluation metrics and visualization
│   └── __pycache__/
├── inference.py                  # Single signal inference script
├── model/
│   ├── best_model_improved.pth   # Trained model checkpoint
│   
├── Synapse_Dataset/              # EMG dataset (25 subjects, 3 sessions)
│   ├── Session1/
│   ├── Session2/
│   └── Session3/
├── data_viz.ipynb                # Data visualization notebook
├── requirements.txt              # Python dependencies
├── report.tex                    # Technical report (LaTeX)
└── README.md                     # This file
```

## Installation

### Prerequisites
- Python 3.8+
- CUDA 11.8+ (optional, for GPU support)
- pip or conda

### Setup

1. Clone or download the repository
2. Install dependencies:
```bash
pip install -r requirements.txt
```

For GPU support, install PyTorch with CUDA:
```bash
pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu118
```

## Dataset

The Synapse dataset contains EMG recordings from **25 subjects** across **3 sessions**. Each recording includes:
- **8 channels**: Multi-channel EMG measurements (likely forearm muscle groups)
- **Multiple gestures/classes**: 5 target classes for classification
- **Variable-length signals**: Raw continuous EMG data

Data is stored in CSV format within `Synapse_Dataset/` directory.

## Signal Processing Pipeline

The preprocessing pipeline (in `data_process.py`) applies the following techniques:

### 1. Common Average Referencing (CAR)
Reduces common-mode noise by subtracting the average signal across channels from each channel.

### 2. Notch Filter (50 Hz)
Removes power line interference (50 Hz AC hum) using a quality factor of 30.

### 3. Band-Pass Filter (10-230 Hz)
- **Lower cutoff (10 Hz)**: Removes motion artifacts and low-frequency noise
- **Upper cutoff (230 Hz)**: Preserves informative EMG spectrum, removes high-frequency noise
- Uses Butterworth filter design for smooth frequency response

### 4. Normalization
Scales signals to zero mean and unit standard deviation for neural network stability.

```python
from scripts.data_process import process_pipeline

# Apply preprocessing
preprocessed_signal = process_pipeline(raw_signal)
```

## Model Architecture

### ImprovedModel: CNN with Residual Connections and Attention

The architecture combines modern deep learning techniques optimized for signal classification:

```
Input (batch_size, 8 channels, 256 time steps)
    ↓
Stem Layer: Conv1d(kernel=7) + BatchNorm + ReLU + MaxPool
    ↓
Residual Layer 1: 2 blocks (64 → 64 channels)
    ↓
Residual Layer 2: 2 blocks with downsampling (64 → 128 channels)
    ↓
Residual Layer 3: 2 blocks with downsampling (128 → 256 channels)
    ↓
Global Average Pooling
    ↓
Classifier MLP: Linear(256→128) + ReLU + Dropout + Linear(128→5)
    ↓
Output: Logits for 5 gesture classes
```

### Key Features

| Component | Rationale |
|-----------|-----------|
| **Residual Blocks** | Enables training of deep networks; mitigates vanishing gradients |
| **Squeeze-Excitation (SE) Attention** | Channel-wise attention; model learns which muscle groups are important for each gesture |
| **Batch Normalization** | Stabilizes training; allows higher learning rates |
| **Dropout (0.6, 0.4)** | Regularization to prevent overfitting |
| **Large Kernel in Stem (7x7)** | Captures initial temporal patterns from raw signal |

## Training Strategy

- **Data Split**: 80% train / 10% validation / 10% test (split at file level to prevent leakage)
- **Windowing**: Fixed 256-sample windows with 32-sample stride
- **Augmentation**: EMG-specific augmentation (noise injection, scaling, temporal shifts)
- **Optimizer**: Adam with adaptive learning rate
- **Loss Function**: Cross-entropy
- **Regularization**: Dropout, weight decay, early stopping

## Inference

### Quick Start

Run inference on a single signal:

```bash
python inference.py
```

Update the paths at the bottom of the script:
```python
MODEL_PATH = "best_model_improved.pth"
SIGNAL_PATH = "<signal path you want to infer>" eg. Synapse_Dataset/test/name.csv
```

### Programmatic Usage

```python
from inference import load_model, inference

# Load model
model = load_model("best_model_improved.pth")

# Run inference
predicted_class, class_name, confidence, probabilities = inference(model, "path/to/signal.csv")

print(f"Predicted: {class_name} (confidence: {confidence:.2%})")
print(f"Probabilities: {probabilities}")
```

### Output Explanation

- **predicted_class**: Integer (0-4) representing the predicted gesture class
- **class_name**: Human-readable label for the predicted class
- **confidence**: Float [0, 1] representing confidence in the prediction
- **probabilities**: Array of probabilities for all 5 classes

### Prediction Pipeline

1. **Load Signal**: Read CSV file containing raw EMG data
2. **Preprocess**: Apply signal processing pipeline (filtering, normalization)
3. **Window**: Create overlapping 256-sample windows
4. **Inference**: Classify each window independently
5. **Aggregate**: Use majority voting across windows for final prediction

## Files Description

### Core Scripts

| File | Purpose |
|------|---------|
| `inference.py` | Single-signal inference; loads model and predicts gesture class |
| `scripts/data_loading.py` | Loads dataset; creates train/val/test splits; generates windows |
| `scripts/data_process.py` | Implements signal preprocessing pipeline (filtering, normalization) |
| `scripts/data_augmentation.py` | EMG-specific augmentation techniques |
| `scripts/model_training.py` | Model architectures (ImprovedModel, Model, AugmentedDataset) |
| `scripts/evalutation.py` | Evaluation metrics (accuracy, precision, recall, F1, confusion matrix) |

### Advanced Scripts (in `scripts/bc/`)

- `advanced_training.py`: Advanced training techniques and hyperparameter tuning
- `feature_extraction.py`: Custom feature engineering
- `ml_model.py`: Traditional ML baselines (SVM, Random Forest, etc.)
- `test_eval.py`: Comprehensive evaluation suite

## Configuration Parameters

Key parameters in the scripts (modify as needed):

```python
# Window parameters (data_loading.py)
WINDOW_SIZE = 256          # Samples per window
STEP_SIZE = 32             # Stride between windows
SAMPLE_RATE = 512          # Hz

# Filter parameters (data_process.py)
NOTCH_FREQ = 50.0          # Hz (power line frequency)
QUALITY_FACTOR = 30.0      # Notch filter Q
LOW_CUT = 10.0             # Hz (band-pass lower)
HIGH_CUT = 230.0           # Hz (band-pass upper)

# Model parameters (model_training.py)
num_channels = 8           # Input channels
num_classes = 5            # Output classes
```

## Results & Performance

The trained model achieves robust classification across subjects and sessions:
- Captures complex temporal patterns in EMG signals
- Generalizes well to unseen subjects and sessions
- Attention mechanism focuses on relevant muscle groups

See `evaluation_metrics/` directory for detailed results.

## Troubleshooting

### Issue: "Signal too short"
- Ensure your CSV file has at least 256 rows of data
- Check that the signal path is correct

### Issue: Model loading fails
- Verify the model checkpoint exists at the specified path
- Ensure PyTorch is installed correctly
- Check CUDA compatibility if using GPU

### Issue: Poor inference accuracy
- Verify input signal is preprocessed consistently with training data
- Check that the signal is from the same sensor setup as the training data
- Consider averaging predictions over multiple overlapping windows

## References:
- https://www.mdpi.com/2076-3417/14/13/5784
- https://arxiv.org/html/2411.15655v1