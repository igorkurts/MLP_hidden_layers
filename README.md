# What do the hidden layers of a neural network do?

A multilayer perceptron written from scratch in NumPy (forward pass, backpropagation and gradient descent, without any deep
learning library), used to look inside the hidden layers while the network learns.

The idea, following Christopher Olah's post on [neural networks, manifolds and topology](http://colah.github.io/posts/2014-03-NN-Manifolds-Topology/):
a network that separates two classes with a curved border deforms the input space so that, in the last hidden layer, the
border becomes a straight line. With two nodes in the hidden layer, that deformation can be plotted directly.

## The experiment

Points on a regular grid in the plane are labelled by which side of a barrier function `f` they fall on: region A (red) below
the curve, region B (blue) above it.

<p align="center"><img width="470" src="images/exnuvem.png"></p>

The network is trained on that grid, and the code plots:

- the mean absolute prediction error and its scaled value per epoch;
- the decision regions learned over the plane, with the true barrier drawn in green;
- the **deformation**: each grid point mapped to the output of the hidden-layer nodes, coloured by the network's prediction;
- the error when the test grid is refined step by step;
- histograms of the trained weights over many runs with different seeds.

## Example: `f(x) = |x|` with 2 hidden nodes

Network `[2, 2, 1]`, tanh activation, 1,000 epochs, learning rate 0.01, 1,000 training points on `[-1, 1]` and 1,000 test
points on `[-5, 5]` (the defaults in `run_barrier.py`).

The decision regions follow the V-shaped barrier:

<p align="center"><img width="470" src="images/classification.png"></p>

The loss during training:

<p align="center"><img width="470" src="images/loss.png"></p>

In the space of the two hidden nodes, the V has become a straight line, so the output layer only has to solve a linear problem:

<p align="center"><img width="300" src="images/def.png"></p>

The weight histograms, by contrast, do not make the network's strategy visible:

<p float="center">
  <img src="images/hist1.png" width="420" />
  <img src="images/hist2.png" width="420" />
</p>

## How the network is computed

`images/foward.png` and `images/backward.png` show the matrix notation used in `MLPerceptron.py` for the forward pass and for
backpropagation.

## Files

| File | What it does |
|---|---|
| `MLPerceptron.py` | the network: weight initialisation, forward pass, backpropagation, prediction (sign for 2 classes, softmax for more) |
| `activation_function.py` | tanh, sigmoid and sine, with their derivatives |
| `set.py` | builds the labelled grid around the barrier function |
| `run_barrier.py` | parameters of the barrier experiment (layer sizes, epochs, learning rate, barrier function, domains, activation) |
| `main_barrier.py` | trains the network on the barrier problem and makes all the plots |
| `pdr.py` | decision regions and hidden-layer deformation plots |
| `error.py` | error as the test grid is refined |
| `histogram.py` | weight histograms over many runs |
| `run_number_reader.py`, `main_number_reader.py` | the same network on MNIST handwritten digits (10 output nodes with softmax) |

## Running

Python 3.8 or later, with `numpy`, `pandas`, `matplotlib`, `scipy` and `mlxtend` (for MNIST).

```bash
pip install numpy pandas matplotlib scipy mlxtend
python main_barrier.py
```

Change the experiment in `run_barrier.py`. Hidden layers use the selected activation. For binary labels, the sigmoid output is
scaled to the interval `[-1, 1]` so its sign corresponds to the predicted class.

## License

MIT. Copyright (c) 2021 Igor Gusev.
