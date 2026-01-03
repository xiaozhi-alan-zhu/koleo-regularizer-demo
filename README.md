# KoLeo Regularization Demo

A minimal, self-contained demonstration of **Kozachenko-Leonenko Entropic Regularization (KoLeo)** using PyTorch. This project visualizes how KoLeo loss forces feature vectors to distribute uniformly in the embedding space, preventing feature collapse—a critical component in modern self-supervised learning models like **DINOv2** and **Video-Music (AudioLDM)**.

![KoLeo Evolution](koleo_evolution.png)

## Quick Start

This project is managed with `uv`. To run the demo and generate the visualization above:

```bash
# Install dependencies and run the script in one command
uv run demo.py
```

Dependencies: `torch`, `matplotlib`, `numpy`.

---

## 1. What is KoLeo Regularization?

**KoLeo Regularization** serves a simple but powerful purpose: **Maximize the Uniformity (Entropy)** of the feature distribution.

In self-supervised learning, models often suffer from **Feature Collapse**, where all inputs are mapped to the same output vector (or a very narrow cluster) to trivially minimize the loss. KoLeo prevents this by acting as a "repulsive force" between samples in a batch.

### Key Effects
1.  **Prevents Collapse**: Punishes the model if feature points get too close to each other.
2.  **Maximizes Space Utilization**: Encourages features to "fill up" the available embedding space (usually a hypersphere).
3.  **Local Interaction**: Unlike Contrastive Loss which requires negative pairs, KoLeo only looks at the **Nearest Neighbor** of each point.

---

## 2. Mathematical Derivation

The loss is derived from the **Kozachenko-Leonenko differential entropy estimator**.

### Goal: Maximize Entropy
We want to maximize the entropy $H(p)$ of our feature distribution $p(x)$. For a continuous random variable:

$$
H(p) = - \int p(x) \ln p(x) dx
$$

### The Density Estimation Trick
Since we don't know the true distribution $p(x)$, we estimate it using our batch of $n$ samples $\{x_1, \dots, x_n\}$.

Kozachenko & Leonenko proposed that the local density around a point $x_i$ is inversely proportional to the distance to its **nearest neighbor**.
Let $\rho_i = \min_{j \neq i} \|x_i - x_j\|$ be the distance from $x_i$ to its closest neighbor.

Assuming a uniform density within the hypersphere of radius $\rho_i$, the estimated density is:

$$
\hat{p}(x_i) \propto \frac{1}{n \cdot \rho_i^d}
$$

where $d$ is the feature dimension.

### The Loss Function
Substituting this density estimate back into the entropy formula (Monte Carlo approximation):

$$
H(p) \approx \frac{1}{n} \sum_{i=1}^n \ln(\rho_i) + \text{Constants}
$$

To **Maximize Entropy**, we simply need to **Maximize the average log-distance to the nearest neighbor**.
In optimization terms (minimizing loss), this becomes:

$$
\mathcal{L}_{KoLeo} = - \frac{1}{n} \sum_{i=1}^n \ln \left( \min_{j \neq i} \|x_i - x_j\| \right)
$$

**Intuition**: The `log` function has a strong gradient for small values. If two points are very close ($\rho_i \to 0$), $\ln(\rho_i) \to -\infty$, so $-\ln(\rho_i) \to \infty$. This creates a massive penalty for "clumping," forcing points apart explosively at first, then gently pushing them to fill gaps as they separate.

---

## 3. Code Implementation

The core logic requires just a few lines of PyTorch. We use `torch.cdist` for efficient pairwise distance calculation.

```python
def koleo_loss(x, eps=1e-8):
    """
    x: [Batch_Size, Dim] - Normalized feature vectors
    """
    # 1. Compute Pairwise Distances
    # shape: [N, N]
    pdist = torch.cdist(x, x, p=2)
    
    # 2. Exclude self-distance (diagonal is 0)
    # The nearest neighbor of x_i cannot be x_i itself.
    # We set diagonal to infinity so it's ignored by min().
    # Note: In the demo code we use topk(k=2) as an alternative stable method.
    pdist.fill_diagonal_(float('inf'))
    
    # 3. Find distance to the nearest neighbor
    # shape: [N]
    min_dists, _ = torch.min(pdist, dim=1)
    
    # 4. KoLeo Loss = Negative Log Mean
    # We add eps for numerical stability against log(0)
    return -torch.log(min_dists + eps).mean()
```

### The Optimization Loop (`demo.py`)
1.  **Init**: We create 64 points clustered tightly in a $45^\circ$ wedge on the unit circle.
2.  **Constraint**: At every step, we normalize vectors to unit length (`F.normalize`), confining them to the circle's surface.
3.  **Optimize**: We minimize *only* `koleo_loss`.
4.  **Result**: The points spread out like charged particles, eventually covering the entire $360^\circ$ circle uniformly.

---


---

## 5. Advanced Demos

To further illustrate the properties of KoLeo regularization, we provide three additional demos:

### A. 3D Sphere Diffusion (`demo_3d_sphere.py`)
Visualizes points on a 3D unit sphere.
- **Scenario**: Points start clustered at the "North Pole".
- **Effect**: KoLeo drives them to cover the entire globe uniformly, resembling a Fibonacci lattice.

![KoLeo 3D Sphere](koleo_3d_sphere.png)

### B. The Anti-Collapse Battle (`demo_anti_collapse.py`)
Simulates the tension between a task loss (Alignment) and KoLeo.
- **Scenario**: A "Center Loss" pulls all points to `(0,0)`, while KoLeo pushes them apart.
- **Effect**: We run a parameter sweep for KoLeo weight $\lambda \in \{0, 0.1, 0.5, 2.0\}$.
    -   $\lambda=0$: Complete collapse to a single point.
    -   $\lambda=0.1$: A small, tight ring forms.
    -   $\lambda=2.0$: A large, expansive shell forms.

![KoLeo Anti-Collapse Sweep](koleo_anti_collapse_sweep.png)

### C. Cluster Explosion (`demo_clusters.py`)
Demonstrates how KoLeo interacts with existing clusters.
- **Scenario**: Points start in 3 distinct Gaussian clusters on the circle.
- **Effect**: KoLeo first expands points *within* each cluster (Intra-class uniformity) and then pushes the clusters *apart* to fill the gaps (Inter-class separation).

![KoLeo Clusters](koleo_clusters.png)

---

## References

- **DINOv2 Paper**: *DINOv2: Learning Robust Visual Features without Supervision* (Oquab et al., 2023)
- **Original Estimator**: *Sample Estimate of the Entropy of a Random Vector* (Kozachenko & Leonenko, 1987)

---

## 4. Hyperparameters & Tuning

While KoLeo is parameter-free in its core definition (unlike Contrastive Loss which needs a temperature $\tau$), there are practical considerations when adding it to a loss function:

1.  **Loss Weight ($\lambda$)**:
    -   Since KoLeo calculates a "log distance", its magnitude can be quite different from other losses (like CrossEntropy or MSE).
    -   **Recommendation**: Scale it so its gradient magnitude is comparable to your primary loss. In DINOv2, they typically use a factor (e.g., 0.1) depending on the stage of training.

2.  **Epsilon ($\epsilon$)**:
    -   Used for numerical stability to prevent `log(0)`.
    -   **Default**: `1e-8`.
    -   **Impact**: Negligible on performance, but prevents NaNs if two points are identical.

3.  **Batch Size ($N$)**:
    -   KoLeo relies on the *sample* density to estimate the true entropy.
    -   **Large Batches are Better**: If $N$ is too small (e.g., < 16), the "nearest neighbor" might just be a random point far away, making the density estimate noisy.
    -   In self-supervised learning (DINO/SimCLR), batch sizes are usually large (1024+), making KoLeo very effective.

4.  **Distance Metric ($p$)**:
    -   Standard KoLeo uses Euclidean distance ($L_2$ norm).
    -   If features are L2-normalized (on a hypersphere), $L_2$ distance is monotonic with Cosine Distance ($\|x-y\|^2 = 2 - 2x \cdot y$). So minimizing L2 distance is equivalent to maximizing Cosine Similarity.
