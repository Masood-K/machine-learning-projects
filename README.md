# Machine Learning Projects

Three notebook projects, each with its own code, examples, and instructions.

| Project | Start here |
| --- | --- |
| [Diffusion](diffusion/README.md) | Autoencoder, variational autoencoder, and a denoising diffusion model in PyTorch |
| [Machine Learning](machine-learning/README.md) | Perceptron, linear decision boundaries, and a train/test experiment on synthetic features |
| [Neural Networks](neural-networks/README.md) | NumPy implementations of dense layers, activations, loss, and backpropagation |

Open each project's README for its requirements and verification details. Saved examples are labeled separately from new test results.

## Test results

| Project | Verified |
| --- | --- |
| Diffusion | All three notebooks passed offline CPU checks for training, reconstruction or sampling, and plotting. The saved FashionMNIST samples are from an earlier training run, not this check. |
| Machine Learning | All three notebooks ran. The classifier selected its settings using training folds only, then classified 12 of 12 held-out synthetic examples correctly. |
| Neural Networks | Dense-layer and ReLU analytical gradients matched numerical checks. All 19 notebooks passed Python syntax checks; the remaining exercises were not runtime-tested. |

No full retraining or CUDA results are claimed.
