# 6993505_DL_Synthetic-EEG-WM-Classification
An educational tutorial on synthetic EEG spectral feature generation for working memory load classification using an MLP neural network and an interactive Gradio application.
# Synthetic EEG Spectral Feature Generation for Working Memory Load Classification

**Course:** EGBE614 – Deep Learning for Biomedical Engineering

## 1. Project Overview

This educational tutorial demonstrates how synthetic biomedical data can be generated and used for downstream classification with a neural network.

The project focuses on classifying low and high working memory (WM) load using simulated EEG spectral features. A multilayer perceptron (MLP) is trained from scratch, evaluated on held-out synthetic data, and integrated into an interactive Gradio application.

## 2. Learning Objectives

- Generate synthetic EEG spectral features using a log-normal distribution.
- Prepare, visualize, and standardize biomedical data.
- Train an MLP neural network for binary classification.
- Evaluate model performance using classification metrics.
- Implement model inference through an interactive Gradio interface.
- Support reproducibility through fixed random seeds and documented software dependencies.

## 3. Synthetic Dataset

The dataset consists of 1,000 synthetic samples, equally divided into two working memory load conditions.

| Feature | Frequency band | Low-load median | High-load median |
|---|---|---:|---:|
| Frontal midline theta | 4–8 Hz | 12 | 18 |
| Parieto-occipital alpha | 8–13 Hz | 20 | 14 |
| Parieto-occipital beta | 13–30 Hz | 12 | 8 |

**Simulation settings:**

- Low WM load: 500 samples (Class 0)
- High WM load: 500 samples (Class 1)
- Distribution: Log-normal
- Sigma: 0.4
- Random seed: 42

The simulation assumptions are informed by EEG and working memory literature. However, the numerical values are hypothetical and do not represent actual human EEG recordings.

## 4. Methodology

The tutorial follows the complete machine learning workflow:

1. Synthetic EEG feature generation
2. Dataset preparation and shuffling
3. Exploratory data analysis
4. Training and testing split
5. Feature standardization
6. Neural network training
7. Model evaluation
8. Gradio-based inference

### 4.1 Data Preparation

The dataset is divided into 80% training data (800 samples) and 20% testing data (200 samples), using stratified sampling to maintain class balance.

StandardScaler is fitted only on the training data to prevent data leakage.

### 4.2 Neural Network Architecture

The model is implemented using scikit-learn's MLPClassifier.

| Parameter | Configuration |
|---|---|
| Input features | Theta, Alpha, Beta |
| Hidden layer 1 | 16 neurons |
| Hidden layer 2 | 8 neurons |
| Output layer | Binary classification |
| Hidden activation | ReLU |
| Output activation | Sigmoid |
| Optimizer | Adam |
| Maximum iterations | 500 |
| Random state | 42 |

The neural network is trained from scratch using labeled synthetic data. Model training involves forward propagation, loss calculation, backpropagation, and parameter optimization.

### 4.3 Training Code

The preprocessing and classification steps are combined into a single pipeline.

```python
scaler = StandardScaler()

mlp = MLPClassifier(
    hidden_layer_sizes=(16, 8),
    activation="relu",
    solver="adam",
    max_iter=500,
    random_state=42
)

model = make_pipeline(scaler, mlp)

model.fit(X_train, y_train)
```

The complete training implementation is provided in Section 7 of the notebook.

## 5. Results and Evaluation

The trained model was evaluated using 200 held-out synthetic samples.

### Classification Performance

| Metric | Result |
|---|---:|
| Accuracy | 76% |
| Macro-average precision | 0.76 |
| Macro-average recall | 0.76 |
| Macro-average F1-score | 0.76 |

### Class-specific Performance

| Class | Precision | Recall | F1-score |
|---|---:|---:|---:|
| Low WM load | 0.75 | 0.78 | 0.76 |
| High WM load | 0.77 | 0.74 | 0.76 |

### Confusion Matrix

| Actual / Predicted | Low WM load | High WM load |
|---|---:|---:|
| Low WM load | 78 | 22 |
| High WM load | 26 | 74 |

The model correctly classified 152 out of 200 test samples. Some classification errors may be explained by overlapping synthetic feature distributions.

These results reflect performance under the specified simulation assumptions rather than real-world EEG classification performance.

## 6. Inference and Gradio Application

An interactive Gradio application allows users to enter three EEG band power values and obtain estimated probabilities for low and high working memory load.

### Prediction Function

```python
def predict_wm_load(theta, alpha, beta):
    input_data = pd.DataFrame(
        [[theta, alpha, beta]],
        columns=feature_names
    )

    probabilities = model.predict_proba(input_data)[0]

    return {
        "Low WM load": probabilities[0],
        "High WM load": probabilities[1]
    }
```

The application uses the trained model and its preprocessing pipeline without retraining.

### Example Outputs

| Input feature | Example 1 | Example 2 |
|---|---:|---:|
| Theta power | 12 | 18 |
| Alpha power | 20 | 14 |
| Beta power | 12 | 8 |
| Predicted class | Low WM load | High WM load |
| Estimated probability | 81.64% | 86.12% |

The probabilities are model estimates based on synthetic data and should not be interpreted as clinically validated measurements.

The complete Gradio implementation is available in Section 9 of the notebook.

## 7. How to Run

### Option 1: Google Colab (Recommended)

1. Open the notebook provided in this repository using Google Colab.
2. Run all cells sequentially.
3. Review the generated dataset, visualizations, training results, and evaluation metrics.
4. Run the Gradio launch cell to access the interactive application.

### Option 2: Local Environment

Install the required Python libraries using:

```bash
pip install -r requirements.txt
```

Open the notebook using a compatible Jupyter environment and execute the cells sequentially.

## 8. Reproducibility

A fixed random seed of 42 is used throughout data generation, shuffling, data splitting, and model training.

The Python and library versions are recorded in the notebook, and the required direct dependencies are provided in `requirements.txt`.

Exact results may vary across software and hardware environments.

## 9. Repository Contents

- `.ipynb` — Complete tutorial, including data generation, training, evaluation, and Gradio inference.
- `requirements.txt` — Required Python libraries and versions.
- `README.md` — Project documentation and instructions.

No external dataset is required because the synthetic dataset is generated directly within the notebook.

## 10. Limitations

- No real EEG recordings were used.
- Synthetic features were generated using simplified physiological assumptions.
- Raw EEG simulation, preprocessing, and feature extraction were outside the scope of this tutorial.
- Model performance depends on the specified simulation parameters.
- The model has not been clinically validated or compared against alternative classifiers.

Future work could evaluate the approach using independently collected EEG data during working memory tasks.

## 11. References

1. Eriksson, J., et al. (2015). Neurocognitive architecture of working memory. *Neuron*, 88(1), 33–46.

2. Klimesch, W. (1999). EEG alpha and theta oscillations reflect cognitive and memory performance: A review and analysis. *Brain Research Reviews*, 29(2–3), 169–195.

3. Scharinger, C., et al. (2017). Comparison of the working memory load in n-back and working memory span tasks by means of EEG frequency band power and P300 amplitude. *Frontiers in Human Neuroscience*, 11, 6.

---

**Disclaimer:** This project is intended for educational purposes only and is not validated for clinical applications.
