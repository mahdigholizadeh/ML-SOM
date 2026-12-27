# ML-SOM

Educational Python implementations of a one-dimensional Self-Organizing Map (SOM), also known as a Kohonen network, that approximates a sinusoidal function.

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)
![Python](https://img.shields.io/badge/Python-3-blue.svg)

## Overview

ML-SOM demonstrates competitive and unsupervised learning with a 1D Kohonen map. Each example uses a fixed one-dimensional network and trains neurons to represent

```text
y = sin(200 * pi * t)
```

The scripts use a grid of neuron weights and update neurons near the Best Matching Unit (BMU) with a time-decaying learning rate and neighborhood radius.

## Examples

| Script | BMU selection | Training range | Neurons | Epochs |
|---|---|---|---:|---:|
| [`som_t_winner.py`](som_t_winner.py) | Closest weight coordinate on the `t` axis | `0` to `0.1` | 5,000 | 20,000 |
| [`som_full_sample_bmu.py`](som_full_sample_bmu.py) | Euclidean distance between a two-dimensional input and neuron weights | `0` to `0.03` | 300 | 1,000 |

Both scripts produce a Matplotlib plot comparing the original sine function with the network approximation.

## How It Works

1. Generate training samples from `y = sin(200 * pi * t)`.
2. Initialize weights on a one-dimensional neuron grid.
3. Select the BMU by comparing the input sample with neuron weights.
4. Update the BMU and neighboring neurons according to a neighborhood function.
5. Decay the learning rate and neighborhood radius during training.
6. Plot the original function and the final neuron approximation.

```mermaid
flowchart TD
    A[Generate t samples] --> B[Create 2D input vector t, y]
    B --> C[Find BMU]
    C --> D[Update BMU and topological neighbors]
    D --> E[Decay learning rate and radius]
    E --> F[Plot original and learned functions]
```

## Prerequisites

- Python 3
- NumPy
- Matplotlib

The repository does not include a dependency manifest or a pinned Python version.

## Installation

Clone the repository and install the required packages:

```bash
git clone https://github.com/mahdigholizadeh/ML-SOM.git
cd ML-SOM
python -m pip install numpy matplotlib
```

## Usage

Run either example from the repository root:

```bash
python som_t_winner.py
```

or:

```bash
python som_full_sample_bmu.py
```

A Matplotlib window opens with the sine function and the trained SOM approximation.

## Repository Structure

```text
ML-SOM/
├── som_t_winner.py
├── som_full_sample_bmu.py
├── README.md
├── LICENSE
└── .gitignore
```

## Development

The scripts can be checked for Python syntax without running their training loops:

```bash
python -m py_compile som_t_winner.py som_full_sample_bmu.py
```

There is currently no package configuration, automated test suite, formatter, linter, or build script.

## License

This project is licensed under the [MIT License](LICENSE).