

## (Update) PyTorch Implementation

I have also added a `digit_pytorch` file containing a PyTorch implementation of the same multiclass digit classification neural network using the same MNIST dataset.

The architecture and overall training process are based on the neural network I previously built entirely from scratch using **NumPy**. This implementation uses **PyTorch** to handle tensor operations, automatic differentiation, backpropagation, and gradient-based optimization.

This provides a comparison between implementing a neural network from scratch with NumPy and building the same network using a modern deep learning framework like PyTorch.

# MNIST Neural Network From Scratch

A multiclass digit classification neural network built entirely from scratch using **NumPy**, with an interactive **Tkinter digit-drawing GUI** for real-time predictions.

(You can try the digit identifier mini app yourself by running the last Tkinter code block in the digit ipynb file)
(The equations file has my handwritten equations i wrote whilst the forward propagation and back propagation part of the network)

## What I Implemented

### Data Preprocessing

* Loaded the MNIST dataset.
* Separated pixel features and digit labels.
* Normalized pixel values from `0–255` to `0–1`.
* Flattened `28×28` images into `784`-dimensional vectors.
* Converted digit labels into **one-hot encoded vectors** for multiclass classification.

### Neural Network

The neural network's core training and inference logic was implemented manually using NumPy.

The implementation includes:

* Weight and bias initialization
* Forward propagation
* ReLU activation
* Softmax activation
* Multiclass cross-entropy loss
* Backpropagation
* Gradient calculation
* Gradient descent parameter updates
* Prediction using `argmax`

## Initialization

Initially, I experimented with random initialization and observed poor training behavior.

I then implemented **He initialization** for the ReLU layers:

```python
W = np.random.randn(...) * np.sqrt(2 / n_inputs)
```

This resulted in more stable and effective training.

## Multiclass Classification

The output layer contains **10 neurons**, one for each digit from `0` to `9`.

The final layer uses **Softmax** to convert the network's outputs into probabilities.

The predicted digit is obtained using:

```python
np.argmax(a3, axis=0)
```

The model was trained using:

* One-hot encoded labels
* Softmax output
* Multiclass cross-entropy loss

## Model Performance

The final model achieved approximately:

| Metric            | Accuracy |
| ----------------- | -------: |
| Training Accuracy |     ~91% |
| Test Accuracy     |     ~90% |

The model was also tested on user-drawn digits through the interactive GUI.

## Interactive Digit Recognition

A **Tkinter-based drawing interface** was created to allow users to draw digits directly and obtain predictions from the trained neural network.

### Drawing Pipeline

```text
User draws digit
        ↓
280×280 Canvas
        ↓
Find digit bounding box
        ↓
Crop empty space
        ↓
Resize digit
        ↓
Center inside 28×28 image
        ↓
Normalize pixel values
        ↓
Flatten to 784 inputs
        ↓
Neural Network
        ↓
Predicted digit + confidence
```

This allowed the trained NumPy model to be used interactively rather than only making predictions on images from the original dataset.

## Technologies Used

* **Python**
* **NumPy**
* **Pandas**
* **Matplotlib**
* **Pillow (PIL)**
* **Tkinter**
* **Jupyter Notebook**

## Key Concepts Learned

Through this project, I implemented and explored:

* Neural network architecture
* Matrix-based forward propagation
* ReLU activation
* Softmax activation
* One-hot encoding
* Multiclass cross-entropy
* Backpropagation
* Gradient descent
* He initialization
* Input normalization
* Model evaluation
* Image preprocessing
* Basic model deployment through a GUI

## What Makes This Project Different

Rather than relying on a pre-built machine learning library for the neural network itself, the **core training and inference logic was implemented manually using NumPy**.

This provided a practical understanding of how the individual components of a neural network work together — from raw pixel values and matrix operations to backpropagation, parameter updates, and the final digit prediction.

## Project Highlights

* Built a neural network from scratch using NumPy
* Implemented multiclass classification for 10 digit classes
* Implemented forward and backward propagation manually
* Used He initialization to improve training stability
* Achieved approximately **90% test accuracy**
* Built an interactive digit-recognition GUI
* Implemented the complete image preprocessing pipeline for user-drawn digits
