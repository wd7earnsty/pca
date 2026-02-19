import numpy as np
import pandas as pd
pip install ucimlrepo
from ucimlrepo import fetch_ucirepo 
  
# fetch dataset 
iris = fetch_ucirepo(id=53) 
  
# data (as pandas dataframes) 
X = iris.data.features 
y = iris.data.targets 
  
# metadata 
print(iris.metadata) 
  
# variable information 
print(iris.variables) 


def pca_from_scratch(X, n_components):
    # 1. Center and Standardize Data
    X_centered = X - np.mean(X, axis=0)
    
    # 2. Compute the covariance matrix
    # rowvar=False means each column is a variable
    cov_matrix = np.cov(X_centered, rowvar=False)
    
    # 3. Compute eigenvalues and eigenvectors
    eigenvalues, eigenvectors = np.linalg.eigh(cov_matrix)
    
    # 4. Sort eigenvalues and corresponding eigenvectors most to least
    sorted_indices = np.argsort(eigenvalues)[::-1]
    sorted_eigenvalues = eigenvalues[sorted_indices]
    sorted_eigenvectors = eigenvectors[:, sorted_indices]
    
    #5. Calculate Explained Vaiance
    explained_variance_ratio = sorted_eigenvalues / np.sum(sorted_eigenvalues)
    
    # 6. Select a subset of principal components
    # Select top k eigenvectors
    principal_components = sorted_eigenvectors[:, :n_components]
    
    # 6. Transform the data
    # Dot product of centered data and principal components
    X_transformed = np.dot(X_centered, principal_components)
    
    return X_transformed, sorted_eigenvalues, principal_components
# Example dataset 
X = np.array([
    [2.5, 2.4, 1.2],
    [0.5, 0.7, 0.3],
    [2.2, 2.9, 1.5],
    [1.9, 2.2, 1.1],
    [3.1, 3.0, 1.7]
])

# Reduce to principal components
X_pca, eigenvalues, components = pca_from_scratch(X, n_components=2)

print("Transformed Data:\n", X_pca)
print("Eigenvalues:\n", eigenvalues)
print("Principal Components:\n", components)

