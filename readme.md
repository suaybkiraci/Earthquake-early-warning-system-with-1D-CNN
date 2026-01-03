"""
Earthquake early warning system with 1D CNN

Problem Definition:
    - Primary Waves (P-waves) are the fastest seismic waves and are the first to be detected by seismographs.
    - Usually P-Waves appear before S-Waves. therefore, detecting P-Waves is crucial for early warning.
    - We will develop a system that can classify a seismic signal whether it belongs to the earthquake or not based on time series data from a seismic sensor.
    - Our goal is to automatically recognize short-duration, high-frequency signals similar to P waves.

Dataset:
    - we will produce a synthetic dataset that simulates seismic signals with and without P-waves.
    - signal length is 15 seconds, 100 Hz = 1500 Samples
    - labels:
        - 1: Earthquake signal (similar to P-wave)
        - 0: No Earthquake (Noise or other signals)

Tools:
    - tensorflow/keras
    - Scikit-learn

Libraries:
pip install numpy matplotlib scikit-learn tensorflow seaborn

How to use:
    - create a venv: python -m venv venv
    - install libraries: pip install -r requirements.txt
    - run the scripts in order:
        create_dataset.py
        preprocessing.py
        model_and_train.py
        test.py

"""