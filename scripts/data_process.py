import numpy as np
import matplotlib.pyplot as plt
from scipy import signal

SAMPLE_RATE = 512
NOTCH_FREQ = 50.0                 
QUALITY_FACTOR = 30.0             
LOW_CUT = 10.0
HIGH_CUT = 230.0

def average_reference(signal):
    avg_ref = signal.mean(axis=1, keepdims=True)
    return signal - avg_ref

def compute_fft(data):
    fft_data = np.fft.fft(data, axis=0)
    frequencies = np.fft.fftfreq(len(data), d=1/SAMPLE_RATE)
    magnitude = np.abs(fft_data)
    return frequencies, magnitude

def compute_power_spectrum(magnitude):
    return (magnitude ** 2) / magnitude.shape[0]

def plot_time_domain(data):
    time_array = np.arange(len(data)) / SAMPLE_RATE
    num_ch = data.shape[1]
    colors_plot = plt.cm.get_cmap("tab10")(np.linspace(0, 1, num_ch))
    
    plt.figure(figsize=(14, 6))
    for i in range(num_ch):
        plt.plot(time_array, data[:, i], label=f'Channel {i+1}', 
                color=colors_plot[i], alpha=0.8)
    
    plt.title('Time Domain Signal')
    plt.xlabel('Time (s)')
    plt.ylabel('Amplitude (μV)')
    plt.legend(loc='upper right', ncol=2)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.show()

def plot_power_spectrum(data):
    frequencies, magnitude = compute_fft(data)
    power = compute_power_spectrum(magnitude)
    num_ch = magnitude.shape[1]
    colors_plot = plt.cm.get_cmap("tab10")(np.linspace(0, 1, num_ch))
    
    plt.figure(figsize=(12, 4 * num_ch))
    for i in range(num_ch):
        plt.subplot(num_ch, 1, i+1)
        plt.semilogy(frequencies[:len(frequencies)//2], power[:len(power)//2, i], 
                    color=colors_plot[i])
        plt.title(f'Power Spectrum Channel {i+1}')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Power (dB)')
        plt.grid(True, alpha=0.3, which='both')
    
    plt.tight_layout()
    plt.show()

def plot_magnitude_spectrum(data):
    frequencies, magnitude = compute_fft(data)
    num_ch = magnitude.shape[1]
    colors_plot = plt.cm.get_cmap("tab10")(np.linspace(0, 1, num_ch))
    
    plt.figure(figsize=(12, 4 * num_ch))
    for i in range(num_ch):
        plt.subplot(num_ch, 1, i+1)
        plt.plot(frequencies[:len(frequencies)//2], magnitude[:len(magnitude)//2, i], 
                color=colors_plot[i])
        plt.title(f'FFT Magnitude Channel {i+1}')
        plt.xlabel('Frequency (Hz)')
        plt.ylabel('Magnitude')
        plt.grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.show()

def apply_notch_filter(data, sample_rate=SAMPLE_RATE, freq=NOTCH_FREQ, q=QUALITY_FACTOR):
    b, a = signal.iirnotch(freq, q, sample_rate)
    return signal.filtfilt(b, a, data, axis=0)

def apply_bandpass_filter(data, sample_rate=SAMPLE_RATE, low=LOW_CUT, high=HIGH_CUT, order=4):
    if data is None or len(data) == 0:
        raise ValueError("Input data cannot be None or empty.")
    if not isinstance(data, np.ndarray):
        data = np.asarray(data)
    nyq = 0.5 * sample_rate
    low_norm = low / nyq
    high_norm = high / nyq
    low_norm = max(0.001, min(0.999, low_norm))
    high_norm = max(0.001, min(0.999, high_norm))
    if low_norm >= high_norm:
        low_norm, high_norm = high_norm * 0.9, low_norm * 1.1
    sos = signal.butter(order, [low_norm, high_norm], btype='band', output='sos')
    return signal.sosfiltfilt(sos, data, axis=0)

def process_pipeline(raw_signal):
    x = apply_notch_filter(raw_signal)
    x = apply_bandpass_filter(x)
    x = average_reference(x)
    return x

if __name__ == "__main__":
    sample_signal = np.random.randn(2560, 8)
    processed_signal = process_pipeline(sample_signal)
    
    plot_time_domain(processed_signal)
    plot_magnitude_spectrum(processed_signal)
    plot_power_spectrum(processed_signal)