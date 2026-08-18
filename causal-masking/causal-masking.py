import numpy as np

def apply_causal_mask(scores, mask_value=-1e9):
    """
    scores: np.ndarray with shape (..., T, T)
    mask_value: float used to mask future positions (e.g., -1e9)
    Return: masked scores (same shape, dtype=float)
    """
    # Write code here
    dim = scores.shape[-1]
    mask = np.tril(np.ones((dim, dim), dtype=float))
    return scores * mask + mask_value * np.ones((dim,dim)) * (1-mask)