import numpy as np

def calculate_eigenvalues(matrix):
    """
    Calculate eigenvalues of a square matrix.
    """
    # Write code here
    if isinstance(matrix, list):
        if len(matrix)==0:
            return None
        try:
            matrix = np.asarray(matrix)
        except:
            return None
        if matrix.ndim==1 or (matrix.shape[0] != matrix.shape[1]):
            return None
    eigvals = np.linalg.eigvals(matrix)
    # eigvals = np.lexsort(eigvals)
    # eigvals = eigvals[sort_inds]
    return eigvals