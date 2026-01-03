import numpy as np
import matplotlib.pyplot as plt
import random
import os

os.makedirs('data', exist_ok=True)

SAMPLES = 1500 # each signals has 1500 samples
NUM_SIGNALS = 1000 # 500 earthquake signals and 500 noise signals

def generate_earthquake_signal():
    t = np.linspace(0, 1, SAMPLES)
    freq = np.random.uniform(5, 15)
    envelope = np.exp(-((t - 0.5) ** 2) / 0.01) # Gaussian envelope function
    signal = envelope * np.sin(2 * np.pi * freq * t) # enveloping with sinus signal
    noise = np.random.normal(0, 0.1, SAMPLES)
    return signal + noise

def generate_noise_signal():
    t= np.linspace(0, 1, SAMPLES)
    base= np.sin(2 * np.pi * np.random.uniform(0.1, 1) * t) # low frequency signal
    noise= np.random.normal(0, 0.3, SAMPLES)
    return base + noise

X = [] # signals
y = [] # labels

for _ in range(NUM_SIGNALS // 2):
    X.append(generate_earthquake_signal())
    y.append(1) # label for earthquake signal

for _ in range(NUM_SIGNALS // 2):
    X.append(generate_noise_signal())
    y.append(0) # label for noise signal

# Convert to numpy arrays
X = np.array(X)
y = np.array(y)

indices = np.arange(len(X))
np.random.shuffle(indices)
X = X[indices]
y = y[indices]

np.save('data/signals.npy', X)
np.save('data/labels.npy', y)

plt.figure(figsize=(12, 6))
for i in range(3):
    plt.plot(X[i], label=f'Signal {i+1} - Label: {y[i]}')

plt.title('Sample Signals')
plt.legend()
plt.show()