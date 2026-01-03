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

def run_3d_demo():
    # --- Configuration ---
    num_points = 256  # More points for 3D to look good
    iterations = 300
    learning_rate = 0.1
    
    # --- Initialization ---
    # Start with points clustered around the North Pole (0, 0, 1)
    # We add small noise to x, y and set z close to 1
    initial_data = torch.randn(num_points, 3) * 0.1
    initial_data[:, 2] += 1.0 
    
    # Normalize to be on the surface of the sphere
    initial_data = torch.nn.functional.normalize(initial_data, p=2, dim=1)
    
    features = nn.Parameter(initial_data.clone())
    optimizer = optim.Adam([features], lr=learning_rate)
    
    history = []
    
    print(f"Starting 3D optimization with {num_points} points...")
    
    for i in range(iterations + 1):
        optimizer.zero_grad()
        
        normalized_features = torch.nn.functional.normalize(features, p=2, dim=1)
        
        loss = koleo_loss(normalized_features)
        
        loss.backward()
        optimizer.step()
        
        # Save state every 100 iterations
        if i % 100 == 0:
            history.append(normalized_features.detach().numpy())
            print(f"Iter {i:3d}: Loss = {loss.item():.4f}")

    # --- Visualization ---
    num_plots = len(history)
    fig = plt.figure(figsize=(4 * num_plots, 4), dpi=100)
    
    for idx, state in enumerate(history):
        ax = fig.add_subplot(1, num_plots, idx + 1, projection='3d')
        
        # Plot points
        # Color by Z value to make it easier to see depth
        ax.scatter(state[:, 0], state[:, 1], state[:, 2], 
                   c=state[:, 2], cmap='viridis', 
                   alpha=0.8, s=20)
        
        # Draw a wireframe sphere for reference
        u, v = np.mgrid[0:2*np.pi:20j, 0:np.pi:10j]
        x = np.cos(u)*np.sin(v)
        y = np.sin(u)*np.sin(v)
        z = np.cos(v)
        ax.plot_wireframe(x, y, z, color='gray', alpha=0.1)
        
        ax.set_title(f"Iter {idx * 100}")
        ax.set_xlim(-1, 1); ax.set_ylim(-1, 1); ax.set_zlim(-1, 1)
        ax.set_box_aspect([1,1,1]) # Equal aspect ratio
        
    plt.suptitle("KoLeo on 3D Sphere: North Pole -> Uniform Globe", fontsize=16)
    plt.tight_layout()
    
    output_filename = "koleo_3d_sphere.png"
    plt.savefig(output_filename)
    print(f"3D plot saved to {output_filename}")

if __name__ == "__main__":
    run_3d_demo()
