import torch
from torch import nn, optim
from torch.utils.data import Dataset, DataLoader
import torch.nn.functional as F
from scripts.data_loading import loading_pipeline
from scripts.data_augmentation import EMGAugmentation
from tqdm import tqdm
import numpy as np

device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
print(f'Using device: {device}')


class AugmentedDataset(Dataset):

    def __init__(self, X, y, augment=True, augment_prob=0.5):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment
        self.augment_prob = augment_prob

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        signal = self.X[idx].numpy()
        label = self.y[idx]
        
        if self.augment and np.random.random() < self.augment_prob:
            signal = EMGAugmentation.augment_batch(signal, num_augmentations=2)

        return torch.tensor(signal.T, dtype=torch.float32), label


class SynapseDataset(Dataset):

    def __init__(self, X, y):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)

    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        return self.X[idx].permute(1, 0), self.y[idx]


class SqueezeExcitation(nn.Module):
    """Squeeze-and-Excitation block for channel attention"""
    def __init__(self, channels, reduction=4):
        super().__init__()
        self.fc1 = nn.Linear(channels, channels // reduction)
        self.fc2 = nn.Linear(channels // reduction, channels)
    
    def forward(self, x):

        # Global average pooling
        y = x.mean(dim=2)  # (batch, channels)
        y = F.relu(self.fc1(y))
        y = torch.sigmoid(self.fc2(y))
        return x * y.unsqueeze(2)


class ResidualBlock(nn.Module):
    """Residual block with squeeze-excitation"""
    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, downsample=None):
        super().__init__()
        self.conv1 = nn.Conv1d(in_channels, out_channels, kernel_size, stride=stride, 
                               padding=kernel_size//2, bias=False)
        self.bn1 = nn.BatchNorm1d(out_channels)
        self.conv2 = nn.Conv1d(out_channels, out_channels, kernel_size, stride=1,
                               padding=kernel_size//2, bias=False)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.se = SqueezeExcitation(out_channels)
        self.downsample = downsample
        self.relu = nn.ReLU(inplace=True)
        
    def forward(self, x):
        identity = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        out = self.se(out)
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        return self.relu(out)


class ImprovedModel(nn.Module):
    """Improved CNN with residual connections, attention, and better architecture"""
    def __init__(self, num_channels=8, num_classes=5):
        super().__init__()
        
        # Initial convolution with larger receptive field
        self.stem = nn.Sequential(
            nn.Conv1d(num_channels, 64, kernel_size=7, stride=1, padding=3, bias=False),
            nn.BatchNorm1d(64),
            nn.ReLU(inplace=True),
            nn.MaxPool1d(kernel_size=2, stride=2)
        )
        
        # Residual blocks with increasing channels
        self.layer1 = self._make_layer(64, 64, num_blocks=2)
        self.layer2 = self._make_layer(64, 128, num_blocks=2, stride=2)
        self.layer3 = self._make_layer(128, 256, num_blocks=2, stride=2)
        
        # Global pooling and classifier
        self.global_pool = nn.AdaptiveAvgPool1d(1)
        self.classifier = nn.Sequential(
            nn.Dropout(0.6),  # Increased from 0.5 to reduce overfitting
            nn.Linear(256, 128),
            nn.ReLU(inplace=True),
            nn.Dropout(0.4),  # Increased from 0.3 to reduce overfitting
            nn.Linear(128, num_classes)
        )
        
        # Weight initialization
        self._init_weights()
    
    def _make_layer(self, in_channels, out_channels, num_blocks, stride=1):
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv1d(in_channels, out_channels, 1, stride=stride, bias=False),
                nn.BatchNorm1d(out_channels)
            )
        
        layers = [ResidualBlock(in_channels, out_channels, stride=stride, downsample=downsample)]
        for _ in range(1, num_blocks):
            layers.append(ResidualBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Conv1d):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='relu')
            elif isinstance(m, nn.BatchNorm1d):
                nn.init.constant_(m.weight, 1)
                nn.init.constant_(m.bias, 0)
            elif isinstance(m, nn.Linear):
                nn.init.xavier_normal_(m.weight)
                if m.bias is not None:
                    nn.init.constant_(m.bias, 0)

    def forward(self, x):
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        x = self.global_pool(x)
        x = x.flatten(1)
        return self.classifier(x)


class Model(nn.Module):
    """Original model kept for compatibility"""
    def __init__(self, num_channels=8, num_classes=5):
        super().__init__()
        self.container = nn.Sequential(
            nn.Conv1d(in_channels=num_channels, out_channels=32, kernel_size=5, padding=2),
            nn.BatchNorm1d(32),
            nn.MaxPool1d(kernel_size=2),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(in_channels=32, out_channels=64, kernel_size=3, padding=2),
            nn.BatchNorm1d(64),
            nn.MaxPool1d(kernel_size=2),
            nn.ReLU(),
            nn.Dropout(0.2),

            nn.Conv1d(in_channels=64, out_channels=128, kernel_size=3, padding=2),
            nn.BatchNorm1d(128),
            nn.AdaptiveAvgPool1d(1),
            nn.Flatten(),
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(0.4),
            nn.Linear(64, num_classes)
        )

    def forward(self, x):
        return self.container(x)
    
def mixup_data(x, y, alpha=0.2):
    """Mixup augmentation: interpolates between training examples"""
    if alpha > 0:
        lam = np.random.beta(alpha, alpha)
    else:
        lam = 1
    
    batch_size = x.size(0)
    index = torch.randperm(batch_size).to(x.device)
    
    mixed_x = lam * x + (1 - lam) * x[index, :]
    y_a, y_b = y, y[index]
    return mixed_x, y_a, y_b, lam


def mixup_criterion(criterion, pred, y_a, y_b, lam):
    """Mixup loss computation"""
    return lam * criterion(pred, y_a) + (1 - lam) * criterion(pred, y_b)


class LabelSmoothingLoss(nn.Module):
    """Cross entropy loss with label smoothing"""
    def __init__(self, num_classes, smoothing=0.1):
        super().__init__()
        self.smoothing = smoothing
        self.num_classes = num_classes
        self.confidence = 1.0 - smoothing
    
    def forward(self, pred, target):
        log_probs = F.log_softmax(pred, dim=-1)
        nll_loss = -log_probs.gather(dim=-1, index=target.unsqueeze(1)).squeeze(1)
        smooth_loss = -log_probs.mean(dim=-1)
        loss = self.confidence * nll_loss + self.smoothing * smooth_loss
        return loss.mean()


class FocalLoss(nn.Module):
    """Focal Loss - focuses on hard examples, helps with class imbalance"""
    def __init__(self, alpha=None, gamma=2.0, reduction='mean'):
        super().__init__()
        self.alpha = alpha  # Class weights (tensor of size num_classes)
        self.gamma = gamma  # Focusing parameter (higher = more focus on hard examples)
        self.reduction = reduction
    
    def forward(self, inputs, targets):
        ce_loss = F.cross_entropy(inputs, targets, reduction='none', weight=self.alpha)
        pt = torch.exp(-ce_loss)  # pt is the probability of correct class
        focal_loss = ((1 - pt) ** self.gamma) * ce_loss
        
        if self.reduction == 'mean':
            return focal_loss.mean()
        elif self.reduction == 'sum':
            return focal_loss.sum()
        return focal_loss


class EarlyStopping:
    """Early stopping to prevent overfitting"""
    def __init__(self, patience=10, min_delta=0.001):
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.best_score = None
        self.early_stop = False
    
    def __call__(self, val_accuracy):
        score = val_accuracy
        if self.best_score is None:
            self.best_score = score
        elif score < self.best_score + self.min_delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score
            self.counter = 0


if __name__ == "__main__":

    BATCH_SIZE = 64  
    EPOCHS = 50 
    LEARNING_RATE = 0.001
    WEIGHT_DECAY = 2e-4  
    USE_MIXUP = True
    MIXUP_ALPHA = 0.2
    USE_FOCAL_LOSS = True 
    FOCAL_GAMMA = 2.0  
    AUGMENT_PROB = 0.7  
    
    print("="*60)
    print("Improved Training Configuration v2")
    print("="*60)
    print(f"Batch Size: {BATCH_SIZE}")
    print(f"Epochs: {EPOCHS}")
    print(f"Learning Rate: {LEARNING_RATE}")
    print(f"Weight Decay: {WEIGHT_DECAY}")
    print(f"Mixup: {USE_MIXUP} (alpha={MIXUP_ALPHA})")
    print(f"Focal Loss: {USE_FOCAL_LOSS} (gamma={FOCAL_GAMMA})")
    print(f"Augmentation Probability: {AUGMENT_PROB}")
    print("="*60)

    X_train, X_val, X_test, y_train, y_val, y_test = loading_pipeline()
    
    # Compute class weights for balanced training
    class_counts = np.bincount(y_train)
    class_weights = 1.0 / class_counts
    class_weights = class_weights / class_weights.sum() * len(class_counts)
    class_weights_tensor = torch.tensor(class_weights, dtype=torch.float32).to(device)
    print(f"Class weights: {class_weights}")

    # Use augmented dataset for training with higher augmentation probability
    trainset = AugmentedDataset(X_train, y_train, augment=True, augment_prob=AUGMENT_PROB)
    trainloader = DataLoader(trainset, batch_size=BATCH_SIZE, shuffle=True, 
                            num_workers=4, pin_memory=True, drop_last=True)

    valset = SynapseDataset(X_val, y_val)
    valloader = DataLoader(valset, batch_size=BATCH_SIZE, shuffle=False, 
                          num_workers=4, pin_memory=True)

    testset = SynapseDataset(X_test, y_test)
    testloader = DataLoader(testset, batch_size=BATCH_SIZE, shuffle=False, 
                           num_workers=4, pin_memory=True)

    print(f'\nInitializing Improved Model v2...')
    model = ImprovedModel(num_channels=8, num_classes=5).to(device)
    try:
        print("Trying to load pre-trained model...")
        model.load_state_dict(torch.load('model/best_model_improved.pth', map_location=device))
    except FileNotFoundError:
        print("No pre-trained model found, starting from scratch.")
    # Print model summary
    total_params = sum(p.numel() for p in model.parameters())
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Total parameters: {total_params:,}")
    print(f"Trainable parameters: {trainable_params:,}")
    
    # Loss function - Focal Loss for hard examples
    if USE_FOCAL_LOSS:
        criterion = FocalLoss(alpha=class_weights_tensor, gamma=FOCAL_GAMMA)
        print(f"Using Focal Loss with gamma={FOCAL_GAMMA}")
    else:
        criterion = nn.CrossEntropyLoss(weight=class_weights_tensor)
    
    # Optimizer with weight decay (AdamW is better than Adam for weight decay)
    optimizer = optim.AdamW(model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY)
    
    # Cosine annealing with warm restarts for better convergence
    scheduler = optim.lr_scheduler.CosineAnnealingWarmRestarts(
        optimizer, T_0=10, T_mult=2, eta_min=1e-6
    )
    
    early_stopping = EarlyStopping(patience=15, min_delta=0.002)

    print(f'\nStarting training...')
    previous_best_accuracy = 0.0
    
    for epoch in range(EPOCHS):
        model.train()
        total_loss = 0.0
        correct_train = 0
        total_train = 0
        
        for inputs, labels in tqdm(trainloader, desc=f"Epoch {epoch+1}/{EPOCHS}"):
            inputs, labels = inputs.to(device), labels.to(device)
            
            # Apply mixup if enabled
            if USE_MIXUP and np.random.random() < 0.5:
                inputs, targets_a, targets_b, lam = mixup_data(inputs, labels, MIXUP_ALPHA)
                
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = mixup_criterion(criterion, outputs, targets_a, targets_b, lam)
            else:
                optimizer.zero_grad()
                outputs = model(inputs)
                loss = criterion(outputs, labels)
            
            loss.backward()
            
            # Gradient clipping to prevent exploding gradients
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            
            optimizer.step()

            total_loss += loss.item() * inputs.size(0)
            _, preds = torch.max(outputs, 1)
            correct_train += (preds == labels).sum().item()
            total_train += labels.size(0)

        epoch_loss = total_loss / len(trainset)
        train_accuracy = correct_train / total_train
        current_lr = optimizer.param_groups[0]['lr']
        print(f'Epoch {epoch+1}: Loss={epoch_loss:.4f}, Train Acc={train_accuracy:.4f}, LR={current_lr:.6f}')

        # Validation
        model.eval()
        val_loss = 0
        correct = 0
        with torch.no_grad():
            for inputs, labels in valloader:
                inputs, labels = inputs.to(device), labels.to(device)
                outputs = model(inputs)
                loss = criterion(outputs, labels)
                val_loss += loss.item() * inputs.size(0)
                _, preds = torch.max(outputs, 1)
                correct += (preds == labels).sum().item()

        avg_val_loss = val_loss / len(valset)
        val_accuracy = correct / len(valset)
        print(f'Validation: Loss={avg_val_loss:.4f}, Accuracy={val_accuracy:.4f}')
        
        # Learning rate scheduling
        scheduler.step()
        
        # Save best model
        if val_accuracy > previous_best_accuracy:
            print(f'>>> Validation accuracy improved from {previous_best_accuracy:.4f} to {val_accuracy:.4f}, saving model...')
            torch.save(model.state_dict(), 'model/best_model_improved.pth')
            previous_best_accuracy = val_accuracy
        
        # Early stopping check
        early_stopping(val_accuracy)
        if early_stopping.early_stop:
            print(f'\nEarly stopping triggered at epoch {epoch+1}')
            break
        
        print()
        
    print('\n' + '='*60)
    print('Training complete. Loading best model for evaluation...')
    print('='*60)
    
    # Load best model for final evaluation
    model.load_state_dict(torch.load('model/best_model_improved.pth', map_location=device))
    model.eval()
    
    # Train accuracy
    correct = 0
    with torch.no_grad():
        for inputs, labels in tqdm(trainloader, desc="Evaluating Train"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
    train_accuracy = correct / len(trainset)
    print(f'Train Accuracy: {train_accuracy:.4f}')

    # Validation accuracy
    correct = 0
    with torch.no_grad():
        for inputs, labels in tqdm(valloader, desc="Evaluating Val"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
    val_accuracy = correct / len(valset)
    print(f'Val Accuracy: {val_accuracy:.4f}')

    # Test accuracy
    correct = 0
    with torch.no_grad():
        for inputs, labels in tqdm(testloader, desc="Evaluating Test"):
            inputs, labels = inputs.to(device), labels.to(device)
            outputs = model(inputs)
            _, preds = torch.max(outputs, 1)
            correct += (preds == labels).sum().item()
    test_accuracy = correct / len(testset)
    print(f'Test Accuracy: {test_accuracy:.4f}')
    
    print('\n' + '='*60)
    print(f'Final Results: Train={train_accuracy:.4f}, Val={val_accuracy:.4f}, Test={test_accuracy:.4f}')
    print('='*60)