import numpy as np

def dropout(x, p=0.5, rng=None):
    """
    Apply dropout to input x with probability p.
    Return (output, dropout_pattern).
    """
    # Write code here
    scaling = 1/(1-p)
    dropout = rng.random(size=np.array(x).shape) if rng is not None else np.random.random(size=np.array(x).shape)
    dropout = dropout < (1-p)
    return (x*dropout*scaling, dropout*scaling)
    