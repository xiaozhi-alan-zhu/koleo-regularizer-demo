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

set_seed(42)

def run_cluster_demo():
    # --- Configuration ---
    points_per_cluster = 30
    num_clusters = 3
    iterations = 150
    learning_rate = 0.1
    
    # --- Initialization ---
    # Create 3 distinct clusters on the unit circle
    # Cluster centers at 0, 120 (2pi/3), 240 (4pi/3) degrees
    centers = [0, 2 * np.pi / 3, 4 * np.pi / 3]
    initial_angles = []
    labels = [] # To color points by their original cluster
    
    for i, center in enumerate(centers):
        # Small noise around the center
        noise = torch.randn(points_per_cluster, 1) * 0.2
        angles = center + noise
        initial_angles.append(angles)
        labels.extend([i] * points_per_cluster)
        
    initial_angles = torch.cat(initial_angles, dim=0)
    initial_data = torch.cat([torch.cos(initial_angles), torch.sin(initial_angles)], dim=1)
    
    features = nn.Parameter(initial_data.clone())
    optimizer = optim.Adam([features], lr=learning_rate)
    labels = np.array(labels) # For coloring
    
    history = []
    
    print(f"Starting Cluster Explosion with {num_clusters} clusters...")
    
    for i in range(iterations + 1):
        optimizer.zero_grad()
        
        normalized_features = torch.nn.functional.normalize(features, p=2, dim=1)
        
        loss = koleo_loss(normalized_features)
        
        loss.backward()
        optimizer.step()
        
        if i % 30 == 0:
            history.append(normalized_features.detach().numpy())
            print(f"Iter {i:3d}: Loss = {loss.item():.4f}")

    # --- Visualization ---
    num_plots = len(history)
    fig, axes = plt.subplots(1, num_plots, figsize=(3 * num_plots, 3), dpi=100)
    
    # Define colors for clusters: Red, Green, Blue
    colors = ['r', 'g', 'b']
    point_colors = [colors[l] for l in labels]

    for idx, state in enumerate(history):
        ax = axes[idx]
        
        # Plot points with their cluster color to trace them
        ax.scatter(state[:, 0], state[:, 1], alpha=0.7, edgecolors='k', s=40, c=point_colors)
        
        # Plot unit circle
        circle = plt.Circle((0, 0), 1, color='gray', fill=False, linestyle='--', alpha=0.3)
        ax.add_artist(circle)
        
        ax.set_xlim(-1.2, 1.2)
        ax.set_ylim(-1.2, 1.2)
        ax.set_aspect('equal')
        ax.set_title(f"Iter {idx * 30}")
        ax.grid(True, alpha=0.3)
        
    plt.suptitle("Cluster Explosion: Intra-class expansion meets Inter-class repulsion", fontsize=14)
    plt.tight_layout()
    
    output_filename = "koleo_clusters.png"
    plt.savefig(output_filename)
    print(f"Cluster plot saved to {output_filename}")

if __name__ == "__main__":
    run_cluster_demo()
