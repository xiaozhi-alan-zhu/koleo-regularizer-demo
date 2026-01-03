import torch
import numpy as np
import random

def set_seed(seed=42):
    """Sets random seeds for reproducibility."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    random.seed(seed)

def koleo_loss(x, epsilon=1e-8):
    """
    Computes the Kozachenko-Leonenko regularization loss.
    
    Args:
        x: Batch of feature vectors (N, d).
           Ideally these should be normalized if working on a hypersphere.
    """
    # 1. Compute pairwise distances between all points
    # (x[i] - x[j])^2 = x[i]^2 + x[j]^2 - 2*x[i]*x[j]
    # For normalized vectors, this simplifies, but let's use the general pdist form.
    dist_matrix = torch.cdist(x, x, p=2) # Euclidean distance
    
    # 2. Get the distance to the nearest neighbor for each point.
    # The nearest neighbor of a point is itself (dist=0), so we need the 2nd smallest value.
    # topk with largest=False gives smallest elements. k=2 gets self and 1st neighbor.
    # values[:, 1] gives the distance to the actual nearest neighbor.
    min_dists, _ = torch.topk(dist_matrix, k=2, dim=1, largest=False)
    nearest_neighbor_dists = min_dists[:, 1]
    
    # 3. Calculate KoLeo Loss
    # We want to MAXIMIZE the distance to the nearest neighbor (spread points out).
    # This is equivalent to MINIMIZING -log(distance).
    # Adding epsilon to prevent log(0).
    loss = -torch.log(nearest_neighbor_dists + epsilon).mean()
    
    return loss
