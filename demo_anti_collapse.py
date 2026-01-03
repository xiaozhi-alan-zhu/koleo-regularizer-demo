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

def train_one_config(w_koleo, steps=300):
    """
    Runs one optimization session with a specific KoLeo weight.
    Returns the final state of points.
    """
    # Reset seed for fair comparison (same initialization)
    set_seed(42)
    
    num_points = 100
    learning_rate = 0.05
    w_center = 1.0
    
    # Initialization
    initial_data = torch.randn(num_points, 2)
    features = nn.Parameter(initial_data.clone())
    optimizer = optim.Adam([features], lr=learning_rate)
    
    for i in range(steps):
        optimizer.zero_grad()
        
        # Pull to center
        center_loss = torch.mean(torch.norm(features, dim=1))
        
        # Push apart
        koleo = koleo_loss(features)
        
        loss = w_center * center_loss + w_koleo * koleo
        
        loss.backward()
        optimizer.step()
        
    return features.detach().numpy()

def run_parameter_sweep():
    # Configurations to test
    configs = [
        {"name": "No KoLeo (λ=0)", "w": 0.0},
        {"name": "Weak (λ=0.1)", "w": 0.1},
        {"name": "Balanced (λ=0.5)", "w": 0.5},
        {"name": "Strong (λ=2.0)", "w": 2.0},
    ]
    
    results = []
    print("Starting Parameter Sweep...")
    
    for config in configs:
        print(f"Running config: {config['name']}")
        final_state = train_one_config(config['w'])
        results.append(final_state)

    # --- Visualization ---
    fig, axes = plt.subplots(1, 4, figsize=(16, 4), dpi=100)
    
    for idx, (config, state) in enumerate(zip(configs, results)):
        ax = axes[idx]
        
        # Plot points
        ax.scatter(state[:, 0], state[:, 1], alpha=0.7, edgecolors='b', s=20, c='orange')
        
        # Plot origin
        ax.plot(0, 0, 'rx', markersize=10)
        
        limit = 4.0
        ax.set_xlim(-limit, limit); ax.set_ylim(-limit, limit)
        ax.set_aspect('equal')
        ax.set_title(f"{config['name']}")
        ax.grid(True, alpha=0.3)
        
        # Calculate mean radius to show on plot
        mean_radius = np.mean(np.linalg.norm(state, axis=1))
        ax.text(0, -3.5, f"R ≈ {mean_radius:.2f}", ha='center', fontweight='bold')

    plt.suptitle("Impact of KoLeo Weight (λ) on Feature Distribution", fontsize=16)
    plt.tight_layout()
    
    output_filename = "koleo_anti_collapse_sweep.png"
    plt.savefig(output_filename)
    print(f"Sweep plot saved to {output_filename}")

if __name__ == "__main__":
    run_parameter_sweep()
