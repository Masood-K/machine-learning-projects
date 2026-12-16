# Neural Networks in NumPy

A notebook sequence building up from a single neuron to dense layers, activations, and classification loss.

- [Start with a neuron](1.%20Neuron.ipynb)
- [Build a dense layer](9.%20Dense_Layer_class.ipynb)
- [Run the forward pass and compute loss](18.%20Full_Code.ipynb)
- [Study backpropagation](Backpropagation.ipynb)

## What runs here

The forward-pass notebook computes loss and accuracy for an initialized network but does not train it. The separate backpropagation notebook implements dense input, weight and bias gradients and the ReLU gradient. Run all cells there to check these derivatives against finite differences with a fixed seed; it also checks the zero-input convention and verifies that the upstream gradient is not modified.

The notebooks use NumPy; the spiral-dataset examples also require the `nnfs` package.
