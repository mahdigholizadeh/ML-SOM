# -*- coding: utf-8 -*-
"""
Created on Mon Jul 13 11:33:05 2026

@author: mahdi
"""

import numpy as np
import matplotlib.pyplot as plt

# 1. Generate Training Data
# The function is y = sin(200 * pi * t). Period T = 1/100 = 0.01s.
# We will train it over 3 periods (t = 0 to 0.03)
t_data = np.linspace(0, 0.03, 1000)
y_data = np.sin(200 * np.pi * t_data)
# Combine into 2D input vectors [t, y]
data = np.column_stack((t_data, y_data))

# 2. Network Initialization
num_neurons = 300  # Number of nodes in the 1D Kohonen map
# Initialize weights: t-coordinates evenly spread, y-coordinates random near 0
weights = np.column_stack((
    np.linspace(0, 0.03, num_neurons),
    np.random.uniform(-0.1, 0.1, num_neurons)
))

# 3. Training Parameters
epochs = 1000
initial_lr = 0.1             # Initial learning rate
initial_radius = num_neurons / 4 # Initial neighborhood radius

# 4. Training Loop (Unsupervised Competitive Learning)
for epoch in range(epochs):
    # Time-decaying learning rate and neighborhood radius
    lr = initial_lr * np.exp(-epoch / (epochs / 3))
    radius = initial_radius * np.exp(-epoch / (epochs / 3))
    
    # Shuffle data to prevent cycle-based bias
    np.random.shuffle(data)
    
    for sample in data:
        # Find the Best Matching Unit (BMU)
        distances = np.linalg.norm(weights - sample, axis=1)
        bmu_idx = np.argmin(distances)
        
        # Update weights of the BMU and its neighbors
        for i in range(num_neurons):
            # Distance in the 1D topological array
            topological_dist = np.abs(i - bmu_idx)
            
            if topological_dist < radius:
                # Gaussian neighborhood influence
                influence = np.exp(-(topological_dist**2) / (2 * (radius**2)))
                # Weight update rule
                weights[i] += lr * influence * (sample - weights[i])

# 5. Sort weights by their 't' coordinate so the line draws correctly
weights = weights[weights[:, 0].argsort()]

# 6. Plotting the Results
plt.figure(figsize=(10, 5))
plt.plot(t_data, y_data, label='Original Function: y = sin(200πt)', color='blue', alpha=0.3, linewidth=3)
plt.plot(weights[:, 0], weights[:, 1], 'ro-', label='Kohonen Network Approximation', markersize=4)
plt.title('Function Approximation using a 1D Kohonen Network')
plt.xlabel('t')
plt.ylabel('y')
plt.legend()
plt.grid(True)
plt.show()