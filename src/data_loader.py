import pandas as pd
import numpy as np

class BatchDataLoader:
    def __init__(self, file_path='data/synthetic_batches.csv'):
        self.file_path = file_path
        self.data = None

    def load_data(self):
        """Loads the dataset from CSV."""
        self.data = pd.read_csv(self.file_path)
        return self.data

    def get_golden_batches(self):
        """Returns only the Golden batches (Training set)."""
        if self.data is None:
            self.load_data()
        return self.data[self.data['Label'] == 'Golden']

    def get_faulty_batches(self):
        """Returns only the Faulty batches (Test set)."""
        if self.data is None:
            self.load_data()
        return self.data[self.data['Label'] == 'Faulty']

    def get_batch_ids(self):
        """Returns a list of all batch IDs."""
        if self.data is None:
            self.load_data()
        return self.data['BatchID'].unique().tolist()

    def get_batch_data(self, batch_id):
        """Returns data for a specific batch."""
        if self.data is None:
            self.load_data()
        return self.data[self.data['BatchID'] == batch_id]

    def prepare_training_data(self, feature_cols):
        """
        Prepares data for Variable-Wise Unfolding (Type A).
        Returns a 2D array (n_samples * n_timepoints, n_features).
        """
        golden_data = self.get_golden_batches()
        return golden_data[feature_cols].values
