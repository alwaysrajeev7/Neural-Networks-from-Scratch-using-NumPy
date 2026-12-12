# Neural Networks from Scratch using NumPy

**From mathematical first principles to vectorized neural network implementations.**

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![NumPy](https://img.shields.io/badge/NumPy-013243?logo=numpy&logoColor=white)
![Jupyter](https://img.shields.io/badge/Jupyter-F37626?logo=jupyter&logoColor=white)
![Status](https://img.shields.io/badge/Status-In%20Development-blue)

## Overview

This project explores the internal mechanisms of Artificial Neural Networks (ANNs) by deriving their mathematics from first principles and implementing their core operations using Python and NumPy.

Rather than relying on high-level deep learning frameworks, the project develops dense layers, activation functions, loss functions, forward propagation, backpropagation, and gradient-based parameter updates explicitly.

The repository combines handwritten mathematical derivations, architecture diagrams, technical documentation, and Jupyter Notebook implementations. It progresses from a single artificial neuron to multilayer neural networks for regression and multiclass classification.

## Independent Work and Learning Approach

This is a course-guided, independently developed project based on Vizuara's [Building Neural Networks from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSj6tNyn_UadmUeU3Q3oR-hu) lecture series, taught by **Dr. Raj Abhijit Dandekar[https://in.linkedin.com/in/raj-abhijit-dandekar-67a33118a?original_referer=https%3A%2F%2Fwww.google.com%2F]**.

The course provided the conceptual foundations and a mathematical problem-solving approach: how to reason about neural networks, apply the chain rule, trace gradient flow, and approach the derivation of backpropagation. I built upon this guidance by independently working through the mathematics and translating it into NumPy implementations.

My independent contributions include:

- Writing my own step-by-step mathematical derivations and handwritten notes, rather than copying lecture materials.
- Extending backpropagation derivations to different network architectures, layer widths, and depths, including networks with three, four, and more layers.
- Deriving gradients for regression and multiclass classification, including the combined Softmax and Categorical Cross Entropy gradient.
- Translating partial derivatives into generalized, vectorized matrix formulations.
- Implementing Dense Layers, Activation Functions, Loss Functions, Forward and Backward passes, and Gradient descent from scratch using NumPy.
- Experimenting with regression networks containing different numbers of hidden layers and documenting the mathematical and implementation details.

The instructor's contribution is the conceptual guidance and methodology that shaped my understanding. The derivations, handwritten mathematical notes, technical documentation, and NumPy implementations presented here are my own work, developed by applying and extending what I learned from the course. The aim is to understand and implement established neural network algorithms independently, not to claim invention of those algorithms.

### Iterative Derivation, Debugging, and Refinement

The mathematical notes and notebook implementations in this repository are the result of an iterative process of conceptual guidance, independent reasoning, experimentation and refinement. They were developed through multiple revisions rather than copied from lecture materials or completed in a single attempt.

My development process involved:

- **Mathematical derivation and revision:** Deriving equations independently, identifying errors in intermediate steps, revisiting the chain rule, and correcting the derivations across different network architectures.
- **Dimensional and logical consistency:** Rechecking matrix dimensions, transpositions, gradient flow, and the relationships between individual partial derivatives and vectorized expressions.
- **Independent implementation:** Translating the mathematical derivations into NumPy code and revising the implementation as my understanding evolved.
- **Debugging and troubleshooting:** Investigating incorrect outputs, tracing errors back to mathematical expressions or implementation logic, correcting the code, and rerunning the relevant notebook cells.
- **Repeated review and refinement:** Revisiting handwritten notes and code across multiple iterations to improve correctness, consistency, clarity, and readability.

The resulting documentation reflects not only the final formulations and implementations, but also the understanding developed through identifying mistakes, resolving inconsistencies, and repeatedly refining both the mathematics and the code.

The objective is not merely to reproduce neural network algorithms, but to develop the ability to reason mathematically, solve implementation problems independently, and translate theoretical understanding into working numerical code.

## Approach

**Mathematical intuition → Independent derivation → Matrix formulation → Vectorized NumPy implementation → Experimentation → Error identification → Correction and refinement**

The focus is on understanding how and why each operation works, including the chain rule, matrix dimensions, gradient flow, batch processing, and numerical stability. This is a recurring feedback loop: when an inconsistency or implementation error is identified, I revisit the relevant derivation or code, make corrections, and recheck the result.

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

## References and Acknowledgements

### Primary Learning Resource

- **Course:** [Building Neural Networks from Scratch](https://www.youtube.com/playlist?list=PLPTV0NXA_ZSj6tNyn_UadmUeU3Q3oR-hu)
- **Instructor:** Dr. Raj Abhijit Dandekar
- **Platform:** Vizuara (YouTube)

I gratefully acknowledge Dr. Raj Abhijit Dandekar for teaching the conceptual framework and mathematical reasoning behind neural networks, particularly his approach to understanding backpropagation through the chain rule and layer-by-layer gradient flow.

His lectures provided the foundation from which I independently developed and extended the mathematical derivations and NumPy implementations in this repository. I thank him and the Vizuara team for making this learning resource available.

### Additional Resources and Libraries

- [NNFS (Neural Networks from Scratch)](https://nnfs.io/) — example dataset utilities, including the spiral dataset.
- [NumPy documentation](https://numpy.org/doc/) — numerical computing and vectorized array operations.

---

This is an ongoing educational implementation project focused on mathematical understanding, explicit gradient computation, and translating theory into working numerical code.
