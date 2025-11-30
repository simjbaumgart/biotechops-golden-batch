import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler

class GoldenBatchModel:
    def __init__(self, n_components=0.95):
        """
        n_components: Number of components to keep or variance ratio to explain.
        """
        self.scaler = StandardScaler()
        self.pca = PCA(n_components=n_components)
        self.n_components = n_components
        self.t2_limit = None
        self.spe_limit = None
        self.feature_names = None

    def fit(self, X, feature_names=None):
        """
        Fits the PCA model and calculates control limits.
        X: 2D array (n_samples, n_features) - Variable-Wise Unfolded
        """
        self.feature_names = feature_names
        
        # 1. Standardize
        X_scaled = self.scaler.fit_transform(X)
        
        # 2. Fit PCA
        self.pca.fit(X_scaled)
        
        # 3. Calculate Statistics for Training Data
        scores = self.pca.transform(X_scaled)
        X_recon = self.pca.inverse_transform(scores)
        residuals = X_scaled - X_recon
        
        # 4. Calculate Limits (99th percentile)
        # T2
        t2 = np.sum((scores ** 2) / self.pca.explained_variance_, axis=1)
        self.t2_limit = np.percentile(t2, 99)
        
        # SPE (Squared Prediction Error)
        spe = np.sum(residuals ** 2, axis=1)
        self.spe_limit = np.percentile(spe, 99)
        
        print(f"Model Trained. T2 Limit: {self.t2_limit:.2f}, SPE Limit: {self.spe_limit:.2f}")
        print(f"Explained Variance: {np.sum(self.pca.explained_variance_ratio_):.2f}")

    def predict(self, X):
        """
        Calculates T2 and SPE for new data.
        """
        X_scaled = self.scaler.transform(X)
        scores = self.pca.transform(X_scaled)
        X_recon = self.pca.inverse_transform(scores)
        residuals = X_scaled - X_recon
        
        t2 = np.sum((scores ** 2) / self.pca.explained_variance_, axis=1)
        spe = np.sum(residuals ** 2, axis=1)
        
        return t2, spe

    def get_contributions(self, X_sample):
        """
        Calculates contribution of each variable to SPE for a single sample.
        X_sample: 1D array (n_features)
        """
        # Reshape if necessary
        if X_sample.ndim == 1:
            X_sample = X_sample.reshape(1, -1)
            
        X_scaled = self.scaler.transform(X_sample)
        scores = self.pca.transform(X_scaled)
        X_recon = self.pca.inverse_transform(scores)
        residuals = X_scaled - X_recon
        
        # Contribution to SPE is just the squared residual for that variable
        # (Simplified definition, but effective for identifying the culprit)
        contributions = residuals[0] ** 2
        
        return pd.DataFrame({
            'Variable': self.feature_names,
            'Contribution': contributions
        }).sort_values(by='Contribution', ascending=False)

    def get_pc1_trajectory(self, X):
        """Returns the first principal component trajectory."""
        X_scaled = self.scaler.transform(X)
        scores = self.pca.transform(X_scaled)
        return scores[:, 0]
