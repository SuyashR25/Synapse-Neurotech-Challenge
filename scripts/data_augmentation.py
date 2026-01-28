import numpy as np
import torch
from torch.utils.data import Dataset
class EMGAugmentation:
    """Data augmentation techniques for sEMG signals"""
    
    @staticmethod
    def add_noise(signal, noise_level=0.05):
        """Add Gaussian noise"""
        noise = np.random.normal(0, noise_level, signal.shape)
        return signal + noise
    
    @staticmethod
    def scale_amplitude(signal, scale_range=(0.8, 1.2)):
        """Random amplitude scaling"""
        scale = np.random.uniform(scale_range[0], scale_range[1])
        return signal * scale
    
    @staticmethod
    def time_shift(signal, max_shift=10):
        """Shift signal in time"""
        shift = np.random.randint(-max_shift, max_shift)
        if shift > 0:
            return np.pad(signal, ((shift, 0), (0, 0)), mode='edge')[:-shift, :]
        elif shift < 0:
            return np.pad(signal, ((0, -shift), (0, 0)), mode='edge')[-shift:, :]
        return signal
    
    @staticmethod
    def add_baseline_wander(signal, amplitude=0.1, frequency=2):
        """Add slow baseline drift"""
        t = np.linspace(0, 2*np.pi, len(signal))
        wander = amplitude * np.sin(frequency * t)[:, np.newaxis]
        return signal + wander
    
    @staticmethod
    def channel_dropout(signal, dropout_prob=0.1):
        """Randomly zero out entire channels"""
        mask = np.random.random(signal.shape[1]) > dropout_prob
        return signal * mask
    
    @staticmethod
    def time_warp(signal, sigma=0.2, knot=4):
        """Time warping augmentation"""
        from scipy.interpolate import CubicSpline
        orig_steps = np.arange(signal.shape[0])
        
        random_warps = np.random.normal(loc=1.0, scale=sigma, size=(knot+2,))
        warp_steps = (np.linspace(0, signal.shape[0]-1, num=knot+2))
        
        ret = np.zeros_like(signal)
        for i in range(signal.shape[1]):
            time_warp = CubicSpline(warp_steps, warp_steps * random_warps)(orig_steps)
            scale = (signal.shape[0]-1) / time_warp[-1]
            ret[:, i] = np.interp(orig_steps, time_warp*scale, signal[:, i])
        return ret
    
    @staticmethod
    def augment_batch(signal, num_augmentations=2):
        """Apply random combination of augmentations"""
        augmented = signal.copy()
        
        # Randomly select augmentations
        augmentations = [
            lambda x: EMGAugmentation.add_noise(x, noise_level=0.03),
            lambda x: EMGAugmentation.scale_amplitude(x, scale_range=(0.85, 1.15)),
            lambda x: EMGAugmentation.time_shift(x, max_shift=8),
            lambda x: EMGAugmentation.add_baseline_wander(x, amplitude=0.05),
            lambda x: EMGAugmentation.channel_dropout(x, dropout_prob=0.1),
        ]
        
        selected = np.random.choice(len(augmentations), 
                                   size=min(num_augmentations, len(augmentations)), 
                                   replace=False)
        
        for idx in selected:
            augmented = augmentations[idx](augmented)
        
        return augmented
    
class AugmentedEMGDataset(Dataset):
    def __init__(self, X, y, augment=True, augment_prob = 0.6):
        self.X = torch.tensor(X, dtype=torch.float32)
        self.y = torch.tensor(y, dtype=torch.long)
        self.augment = augment
        self.augment_prob = augment_prob
    def __len__(self):
        return len(self.X)
    
    def __getitem__(self, idx):
        # Keep signal as (time, channels) for augmentation
        signal = self.X[idx]
        label = self.y[idx]
        
        if self.augment and np.random.random() < self.augment_prob:
            signal = EMGAugmentation.augment_batch(signal.numpy(), num_augmentations=2)
            
        # Return (channels, time) for Conv1d input
        return torch.tensor(signal.T, dtype=torch.float32), label