# -*- coding: utf-8 -*-
"""
Created on Fri Jun 19 16:23:50 2026

@author: mahdi
"""

import numpy as np
import matplotlib.pyplot as plt

# Function to approximate
def f(t):
    return np.sin(200 * np.pi * t)

# Parameters
N = 5000            # number of neurons (high, because of 100 cycles)
epochs = 20000
eta_0 = 0.6         # initial learning rate
sigma_0 = N / 3     # initial neighbourhood radius

# 1D grid of neurons, weights = (t, y)
t_domain = np.linspace(0, 0.1, N)
weights = np.zeros((N, 2))
weights[:, 0] = t_domain          # initial t uniformly
weights[:, 1] = 0.0               # initial y = 0

for epoch in range(epochs):
    # Anneal learning rate and neighbourhood
    eta = eta_0 * (1 - epoch / epochs)
    sigma = sigma_0 * (1 - epoch / epochs) + 0.01

    # Random training sample
    t_sample = np.random.rand()
    x = np.array([t_sample, f(t_sample)])

    # Find winner (closest in t)
    dist_t = np.abs(weights[:, 0] - t_sample)
    winner = np.argmin(dist_t)

    # Update weights of neighbours
    for i in range(N):
        # topological distance on the 1D grid
        d = min(abs(i - winner), N - abs(i - winner))
        if d <= 3 * sigma:   # practical cutoff
            h = np.exp(-d**2 / (2 * sigma**2))
            weights[i] += eta * h * (x - weights[i])

# After training, the weights approximate the curve
t_weights = weights[:, 0]
y_weights = weights[:, 1]

# Evaluation: for any t, find closest neuron
def predict(t_val):
    idx = np.argmin(np.abs(t_weights - t_val))
    return y_weights[idx]

# Plot a part of the function and the approximation
t_test = np.linspace(0, 0.1, 2000)
y_true = f(t_test)
y_pred = np.array([predict(t) for t in t_test])

plt.figure(figsize=(10, 4))
plt.plot(t_test, y_true, label='True function', alpha=0.6)
plt.plot(t_test, y_pred, '--', label='Kohonen approx.')
plt.legend()
plt.title('1D Kohonen map approximating sin(200π t)')
plt.show()