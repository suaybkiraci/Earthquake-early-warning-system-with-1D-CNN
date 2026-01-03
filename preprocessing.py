import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
import os

PATH='data'

X = np.load(os.path.join(PATH, 'signals.npy'))
y = np.load(os.path.join(PATH, 'labels.npy'))

def z_score_normalize(signal_batch):
    """
    sample-based normalizing all signals
    each row (sample) is normalized independently
    """

    normalized = []
    for signal in signal_batch:
        mean = np.mean(signal)
        std = np.std(signal)
        if std == 0:
            std = 1 # to avoid division by zero
        norm_signal = (signal - mean) / std
        normalized.append(norm_signal)
    return np.array(normalized)

# Normalize the signals
X_normalized = z_score_normalize(X)

# train test split
X_train, X_test, y_train, y_test = train_test_split(X_normalized, y, test_size=0.2, random_state=42, stratify=y)

print(f'Training set size: {X_train.shape[0]} samples')
print(f'Test set size: {X_test.shape[0]} samples')

# Save the preprocessed data
np.save(os.path.join(PATH, 'X_train.npy'), X_train)
np.save(os.path.join(PATH, 'X_test.npy'), X_test)
np.save(os.path.join(PATH, 'y_train.npy'), y_train)
np.save(os.path.join(PATH, 'y_test.npy'), y_test)