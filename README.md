# Neural Networks from Scratch using NumPy

**From mathematical first principles to vectorized neural network implementations.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-blue)

## Overview

This project explores the internal mechanisms of Artificial Neural Networks (ANNs) by deriving their mathematics from first principles and implementing their core operations using Python and NumPy.

Rather than relying on high-level deep learning frameworks or automatic differentiation, the project develops dense layers, activation functions, loss functions, forward propagation, backpropagation, and gradient-based parameter updates explicitly.

The repository combines handwritten mathematical derivations, architecture diagrams, technical documentation, and Jupyter Notebook implementations. It progresses from a single artificial neuron to multilayer networks for regression and multiclass classification.

Developed as an independent learning project guided by Vizuara’s lecture series, the repository emphasizes self-derived mathematics and independently written NumPy implementations. See [Learning Resources, Acknowledgements and Independent Work](#learning-resources-acknowledgements-and-independent-work) for details on the course and my contributions.

## Approach

**Mathematical intuition → Step-by-step derivation → Matrix formulation → Vectorized NumPy implementation → Experimentation**

The focus is on understanding how and why each operation works, including the chain rule, matrix dimensions, gradient flow, batch processing, and numerical stability.

## Implementation and Mathematical Coverage

| Component | Topics covered |
| --- | --- |
| Neural network fundamentals | Artificial neurons, weights, biases, dot products, matrix multiplication, batch processing |
| Forward propagation | Single and multiple dense layers, layer stacking, parameter initialization |
| Activation functions | ReLU, Softmax, numerically stable Softmax |
| Loss functions | Mean Squared Error (MSE), categorical cross-entropy, sparse categorical cross-entropy |
| Backpropagation | Chain rule, partial derivatives, gradients with respect to weights, biases, and layer inputs |
| Regression | Single-neuron and single-layer examples, multilayer backpropagation, gradient descent, training with 2–6 hidden layers |
| Multiclass classification | One-hot and integer targets, combined Softmax and cross-entropy gradients, complete forward and backward passes, accuracy calculation |

## Mathematical Foundations

### Forward Propagation through a Dense Layer

For a batch of samples, the dense-layer forward pass is expressed as:

$$
Z = XW^T + b
$$

where `X` is the input matrix, `W` is the weight matrix, `b` is the bias vector, and `Z` is the output before activation. Weights are stored in `(number_of_neurons, number_of_inputs)` format.

```python
output = np.dot(inputs, weights.T) + biases
```

### Backpropagation through a Dense Layer

Given the upstream gradient (the derivative of the loss with respect to the output of the dense layer):

$$
\frac{\partial L}{\partial Z}
$$

The corresponding vectorized backward pass is:

**1. Gradient of loss with respect to weights**

$$
\frac{\partial L}{\partial W} = \left(\frac{\partial L}{\partial Z}\right)^T X
$$

**2. Gradient of loss with respect to biases**

$$
\frac{\partial L}{\partial b} = \sum_{i=1}^{N} \frac{\partial L}{\partial Z_{i,:}}
$$

**3. Gradient of loss with respect to inputs**

$$
\frac{\partial L}{\partial X} = \frac{\partial L}{\partial Z}W
$$

Here, `N` is the number of samples in the batch. The equivalent vectorized NumPy implementation is:

```python
self.dweights = np.dot(dinputs.T, self.inputs)
self.dbiases = np.sum(dinputs, axis=0)
self.dinputs = np.dot(dinputs, self.weights)
```

In this implementation, `dinputs` represents the upstream gradient entering the dense layer's backward method.

### Combined Softmax and Categorical Cross-Entropy Gradient

For multiclass classification with Softmax and mean categorical cross-entropy, the combined gradient with respect to the logits is:

$$
\frac{\partial L}{\partial Z} = \frac{P-Y}{N}
$$

Here, `P` contains predicted class probabilities, `Y` contains one-hot encoded targets, and `N` is the batch size.

The documentation develops these expressions from individual partial derivatives before translating them into matrix operations.

## Example Network Architecture

The multiclass classification example uses two input features, two hidden layers, and three output classes.

```mermaid
flowchart LR
    X[Input: 2 features] --> D1[Dense: 3 neurons]
    D1 --> R1[ReLU]
    R1 --> D2[Dense: 5 neurons]
    D2 --> R2[ReLU]
    R2 --> D3[Dense: 3 neurons]
    D3 --> S[Softmax]
    S --> L[Categorical Cross-Entropy]
```

The network has 36 weights and 11 biases, for a total of 47 trainable parameters. The example uses a three-class spiral dataset with 300 observations to demonstrate the forward pass, loss and accuracy computation, and backward pass.

## Documentation Roadmap

| Documents | Content |
| --- | --- |
| ANN 03–07 | Dense layers, activation functions, and forward propagation |
| ANN 08–11 | Cross-entropy loss, target representations, and complete classification forward pass |
| ANN 12–13 | Single-neuron and single-layer backpropagation for regression |
| ANN 14–17 | Multilayer and deep-network backpropagation for regression, mathematical derivations and NumPy implementations |
| ANN 18 | Multiclass classification backpropagation with Softmax and categorical cross-entropy: mathematical derivations |
| ANN 19 | Multilayer forward propagation and backpropagation for multiclass classification: NumPy implementation |

## Repository Structure

```text
Neural-Networks-from-Scratch/
├── illustrations/    # Handwritten derivations and architecture diagrams
├── docs/             # Chronologically numbered technical PDFs
├── notebooks/        # Jupyter Notebook implementation
└── README.md
```

## Getting Started

Clone the repository using its GitHub **Code** menu, or download the source as a ZIP file. Open the notebook in the `notebooks/` directory using Jupyter Notebook or Google Colab and execute cells in order.

The core neural network computations use NumPy. Other libraries are used for example data, visualization, and metric validation. Dependencies visible in the examples include NumPy, pandas, Plotly, Matplotlib, Seaborn, scikit-learn, and NNFS (for its example datasets).

## Project Status and Roadmap

### Implemented in the current documentation

- [x] Single and multilayer forward propagation
- [x] Dense layer, ReLU, and Softmax implementations
- [x] MSE and categorical cross-entropy computations
- [x] Mathematical derivations of backpropagation for regression and multiclass classification
- [x] Gradient descent training for regression networks
- [x] Complete forward and backward passes for multiclass classification

### Planned extensions

- [ ] Iterative training for multiclass classification
- [ ] Stochastic and mini-batch gradient descent
- [ ] Momentum, AdaGrad, RMSProp, and Adam
- [ ] Xavier and He initialization
- [ ] L1/L2 regularization and dropout
- [ ] Numerical gradient checking
- [ ] Training/validation evaluation and decision-boundary visualization
- [ ] Configurable, reusable model architecture

## Learning Resources, Acknowledgements and Independent Work

### Primary Learning Resource and Instructor

This project is guided by Vizuara's **Building Neural Networks from Scratch** lecture series, taught by **Dr. Raj Abhijit Dandekar** (PhD, Massachusetts Institute of Technology).

- **Course:** [Building Neural Networks from Scratch — Vizuara (YouTube Playlist)](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSj6tNyn_UadmUeU3Q3oR-hu)
- **Instructor:** [Dr. Raj Abhijit Dandekar — LinkedIn](https://in.linkedin.com/in/raj-abhijit-dandekar-67a33118a)

I would like to acknowledge Dr. Raj Abhijit Dandekar for providing the conceptual foundations and mathematical intuition that have guided my learning throughout this project. His lectures helped me develop a systematic way of reasoning about neural networks, particularly how to approach backpropagation using the chain rule, trace dependencies through successive layers, and translate individual partial derivatives into matrix-based gradient computations.

### Independent Derivations and Implementation

While the lecture series provides the conceptual guidance for this project, the mathematical derivations, handwritten notes, and neural network implementations presented in this repository are my own work.

I independently applied the principles learned from the course to derive and implement forward propagation and backpropagation across different neural network architectures, including networks with multiple dense and hidden layers, for both regression and multiclass classification.

My work includes:

- Developing step-by-step mathematical derivations for different network architectures, rather than reproducing the instructor's derivations verbatim.
- Deriving gradients with respect to weights, biases, and layer inputs by tracing dependencies through the network.
- Generalizing individual partial derivatives into vectorized matrix formulations for batch processing.
- Implementing these mathematical formulations independently using Python and NumPy, without relying on automatic differentiation for core neural network operations.
- Preparing my own handwritten mathematical notes and documenting the progression from mathematical intuition to practical implementation.

The course taught me **how to reason about neural networks**; this repository documents my independent application and extension of that understanding through mathematical derivation, implementation, and experimentation.

### Additional References and Tools

- [Neural Networks from Scratch in Python (NNFS)](https://nnfs.io/) — Harrison Kinsley and Daniel Kukieła; the `nnfs` package is used for example datasets such as the spiral dataset.
- [NumPy documentation](https://numpy.org/doc/)

---

This is an ongoing educational implementation project focused on mathematical understanding, explicit gradient computation, and translating theory into working numerical code.
