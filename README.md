# ELE532 - Digital Signal Processing Labs

This repository showcases my lab exercises for the course ELE532. It's important to avoid plagiarism as it would be a breach of policy 60; please use these materials strictly for reference.

For these labs, I chose to work with Python and employed libraries such as PyPlot, MATLAB Engine API, NumPy, and SciPy to complete the assignments.

## Table of Contents
- [Lab 1: Introduction to Signal Processing and Python](#lab-1-introduction-to-signal-processing-and-python)
- [Lab 2: Linear Time-Invariant (LTI) Systems Analysis](#lab-2-linear-time-invariant-lti-systems-analysis)
- [Lab 3: Fourier Series Analysis and Signal Reconstruction](#lab-3-fourier-series-analysis-and-signal-reconstruction)
- [Lab 4: Advanced Signal Processing and Audio Communication](#lab-4-advanced-signal-processing-and-audio-communication)

---

## Lab 1: Introduction to Signal Processing and Python

**Objective:** This lab introduces fundamental signal processing and Python programming concepts for electrical engineering, focusing on signal visualization, time-domain transformations, and efficient array manipulation.

**Key Concepts:**
- **Anonymous Functions & Plotting:** Visualization of exponential and oscillatory functions (e.g., e^(-t)·cos(2πt))
- **Time Shifting & Scaling:** Signal transformations including time compression/expansion and time shifting operations
- **Signal Operations:** Multiplying signals by unit step functions to observe causality and signal masking
- **Array Indexing & Vectorization:** Efficient NumPy operations using boolean masks and indexing vs. nested loops
- **Audio Processing:** Signal compression using threshold-based zeroing techniques

**Main Operations:**
- Generate and plot continuous-time signals with varying parameters
- Create time-shifted and time-scaled versions of signals
- Apply unit step functions to signals
- Extract array elements using indexing and boolean masks
- Compare computational efficiency (nested loops vs. vectorized indexing)
- Compress audio signals by thresholding small-amplitude samples

**Files:**
- `lab1main.py` - Main implementation file
- `ELE532_Lab1_Data.mat` - Data file for lab exercises
- `Lab Assignment 1.pdf` - Assignment instructions

---

## Lab 2: Linear Time-Invariant (LTI) Systems Analysis

**Objective:** This lab focuses on analyzing linear time-invariant (LTI) systems and signal processing concepts, characterizing system responses through impulse response analysis and convolution operations.

**Key Concepts:**
- **Characteristic Equation Analysis:** Computing eigenvalues/poles from circuit parameters (resistors, capacitors)
- **Impulse Response:** Deriving h(t) using exponential solutions
- **Convolution:** Computing y(t) = x(t) * h(t) numerically and analytically
- **LTI System Properties:** Analyzing stability via eigenvalues
- **Circuit Analysis:** Understanding how electrical circuits respond to various inputs

**Main Operations:**
- Root solving for characteristic polynomials
- Impulse response computation using exponential functions
- Numerical convolution using `np.convolve()` for different pulse/exponential signals
- Visualization of system inputs, impulse responses, and outputs
- MATLAB integration for advanced calculations
- System stability analysis

**Files:**
- `lab2main.py` - Main implementation file
- `C3.m`, `CH2MP2.m`, `CH2MP4.m` - MATLAB scripts for additional analysis
- `Lab Assignment 2.docx` - Assignment instructions

---

## Lab 3: Fourier Series Analysis and Signal Reconstruction

**Objective:** This lab explores Fourier Series decomposition and signal reconstruction, computing Fourier coefficients for periodic signals and reconstructing them using varying numbers of harmonic components.

**Key Concepts:**
- **Fourier Series Decomposition:** Computing complex Fourier coefficients (D_n) for periodic signals
- **Frequency Spectrum Analysis:** Magnitude and phase spectra visualization
- **Signal Reconstruction:** Synthesizing signals from Fourier coefficients using exponential basis functions
- **Convergence Analysis:** Examining reconstruction accuracy with different harmonic ranges (-5 to 500)
- **Frequency Domain Representation:** Understanding how signals can be represented as sums of sinusoids

**Main Operations:**
- `Dn(x, n)`: Calculates Fourier coefficients for three test signals (x1, x2, x3) with special handling for n=0 cases
- `plot_spectra()`: Visualizes magnitude and phase spectra
- `reconstruct_signal()`: Rebuilds time-domain signals using the formula: x(t) = Σ D_n × e^(j·n·ω₀·t)
- Systematic iteration through increasing harmonic ranges to demonstrate signal accuracy improvement with more frequency components

**Files:**
- `lab3main.py` - Main implementation file
- `Lab Assignment 3.pdf` - Assignment instructions

---

## Lab 4: Advanced Signal Processing and Audio Communication

**Objective:** This lab explores advanced signal processing with two main components: Part A focuses on Fourier Analysis (convolution, FFT, frequency domain analysis), while Part B implements practical Audio Communication Systems through amplitude modulation and demodulation.

**Key Concepts:**

**Part A - Fourier Analysis:**
- **Convolution Operations:** Signal convolution in time domain
- **Fast Fourier Transform (FFT):** Efficient frequency domain transformation
- **Frequency Domain Analysis:** Magnitude and phase spectrum analysis
- **Inverse FFT:** Converting frequency domain back to time domain
- **Pulse Width Effects:** Understanding how pulse width affects frequency spectrum

**Part B - Audio Communication Systems:**
- **Low-Pass Filtering:** Filtering speech signals with LPF
- **Amplitude Modulation (AM):** Modulating signal onto carrier wave (6 kHz)
- **Channel Transmission:** Simulating signal transmission through communication channel
- **Frequency Demodulation:** Recovering original signal from modulated carrier
- **Signal Recovery:** Post-filtering and normalization to restore original audio

**Main Operations:**
- Convolving signals with themselves and analyzing results
- Computing FFT/frequency responses for various signals
- Analyzing relationship between time-domain pulse width and frequency spectrum
- Filtering speech signals for transmission
- Modulating audio onto 6 kHz carrier wave
- Simulating transmission through communication channel
- Demodulating received signal
- Applying post-processing filters and normalization for audio recovery

**Files:**
- `lab4_A_main.py` - Part A implementation (Fourier Analysis)
- `lab4_B_main.py` - Part B implementation (Audio Communication)
- `MagSpect.py`, `MagSpect.m` - Magnitude spectrum utilities
- `osc.m` - Oscilloscope visualization script
- `Lab4_Data.mat` - Data file for lab exercises
- `Encoding/` and `Decoding/` - Supporting directories for communication system
- `Figures_for_A/` and `Initial Analysis/` - Analysis and results directories
- `Lab Assignment 4.pdf` - Assignment instructions

---

## Technologies Used

- **Python 3.x** - Primary programming language
- **NumPy** - Numerical computing and array operations
- **SciPy** - Scientific computing and signal processing functions
- **Matplotlib (PyPlot)** - Data visualization and plotting
- **MATLAB Engine API** - Integration with MATLAB for advanced computations

## Academic Integrity Notice

These materials are provided for educational reference only. Please adhere to your institution's academic integrity policies and use these materials responsibly. Do not submit this work as your own, as doing so would violate Policy 60 and constitute academic dishonesty.
