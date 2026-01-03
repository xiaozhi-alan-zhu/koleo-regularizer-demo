# /// script
# requires-python = ">=3.11"
# dependencies = [
#     "torch",
#     "matplotlib",
#     "numpy",
# ]
# ///

import torch
import torch.nn as nn
import torch.optim as optim
import matplotlib.pyplot as plt
import numpy as np
from koleo_utils import koleo_loss, set_seed

# Set random seed for reproducibility
set_seed(42)

def run_demo():
    # --- Configuration ---
    num_points = 64
    embedding_dim = 2
    iterations = 200
    learning_rate = 0.1
    
    # --- Initialization ---
    # Start with points clustered in a small angle on the unit circle
    # Angles between 0 and pi/4 (45 degrees)
    initial_angles = torch.rand(num_points, 1) * (torch.pi / 4)
    
    # Convert polar to cartesian (x, y)
    initial_data = torch.cat([torch.cos(initial_angles), torch.sin(initial_angles)], dim=1)
    
    # We make 'features' a learnable parameter
    features = nn.Parameter(initial_data.clone())
    optimizer = optim.Adam([features], lr=learning_rate)
    
    # Store history for plotting
    history = []
    
    print(f"Starting optimization with {num_points} points...")
    
    for i in range(iterations + 1):
        optimizer.zero_grad()
        
        # Normalize features to stay on the unit circle (Constraint)
        # In DINOv2, features are typically L2 normalized.
        normalized_features = torch.nn.functional.normalize(features, p=2, dim=1)
        
        loss = koleo_loss(normalized_features)
        
        loss.backward()
        optimizer.step()
        
        # Save state every 50 iterations
        if i % 50 == 0:
            history.append(normalized_features.detach().numpy())
            print(f"Iter {i:3d}: Loss = {loss.item():.4f}")

    # --- Visualization ---
    num_plots = len(history)
    fig, axes = plt.subplots(1, num_plots, figsize=(4 * num_plots, 4), dpi=100)
    
    # Ensure axes is iterable even if there's only one plot
    if num_plots == 1:
        axes = [axes]

    for idx, state in enumerate(history):
        ax = axes[idx]
        # Plot points
        ax.scatter(state[:, 0], state[:, 1], alpha=0.7, edgecolors='b', s=80, c='skyblue')
        
        # Plot unit circle
        circle = plt.Circle((0, 0), 1, color='r', fill=False, linestyle='--', alpha=0.3)
        ax.add_artist(circle)
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect('equal')
        ax.set_title(f"Iter {idx * 50}")
        ax.grid(True, alpha=0.3)
        
    plt.suptitle("KoLeo Regularization Effect on Unit Circle", fontsize=16)
    plt.tight_layout()
    
    output_filename = "koleo_evolution.png"
    plt.savefig(output_filename)
    print(f"Comparison plot saved to {output_filename}")

if __name__ == "__main__":
    run_demo()
