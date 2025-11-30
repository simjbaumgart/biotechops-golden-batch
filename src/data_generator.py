import numpy as np
import pandas as pd

class SyntheticDataGenerator:
    def __init__(self, n_time_points=100, noise_level=0.05):
        self.n_time_points = n_time_points
        self.time = np.linspace(0, 10, n_time_points)
        self.noise_level = noise_level

    def generate_golden_batch(self, batch_id):
        """
        Simulates a 'Golden Batch' where the Lactate Shift occurs correctly.
        """
        # Glucose: Consumed over time
        glucose = 10 * np.exp(-0.3 * self.time) + np.random.normal(0, 0.1, self.n_time_points)
        
        # Lactate: Produced then consumed (The Shift)
        # Modeled as a difference of two sigmoids or a skewed bell curve
        lactate = 5 * (self.time / 4) * np.exp(-self.time / 4) * 2  # Rise and fall
        lactate += np.random.normal(0, 0.1, self.n_time_points)
        
        # pH: Controlled around 7.0 with some drift/noise
        ph = 7.0 + 0.1 * np.sin(self.time) + np.random.normal(0, 0.02, self.n_time_points)
        
        # Temperature: Strictly controlled around 37.0
        temp = 37.0 + np.random.normal(0, 0.05, self.n_time_points)
        
        # Agitation: Ramps up to support cell growth
        agitation = 100 + 50 * (1 - np.exp(-0.5 * self.time)) + np.random.normal(0, 2, self.n_time_points)
        
        # Dissolved Oxygen: Fluctuates inversely to metabolic activity (simplified)
        do = 50 + 10 * np.cos(self.time) + np.random.normal(0, 1, self.n_time_points)

        return pd.DataFrame({
            'BatchID': batch_id,
            'Time': self.time,
            'Glucose': glucose,
            'Lactate': lactate,
            'pH': ph,
            'Temperature': temp,
            'Agitation': agitation,
            'Dissolved_Oxygen': do,
            'Label': 'Golden'
        })

    def generate_faulty_batch(self, batch_id):
        """
        Simulates a 'Faulty Batch' where the Lactate Shift FAILS.
        Lactate continues to accumulate.
        """
        # Glucose: Consumption slows down (cells dying or inefficient)
        glucose = 10 * np.exp(-0.15 * self.time) + np.random.normal(0, 0.1, self.n_time_points)
        
        # Lactate: NO SHIFT. Continues to rise or plateaus high.
        # Modeled as a sigmoid that stays high
        lactate = 8 * (1 - np.exp(-0.5 * self.time)) + np.random.normal(0, 0.1, self.n_time_points)
        
        # pH: Acidifies due to high lactate
        ph = 7.0 - 0.05 * self.time + np.random.normal(0, 0.02, self.n_time_points)
        
        # Temperature: Normal (fault is metabolic, not equipment)
        temp = 37.0 + np.random.normal(0, 0.05, self.n_time_points)
        
        # Agitation: Normal
        agitation = 100 + 50 * (1 - np.exp(-0.5 * self.time)) + np.random.normal(0, 2, self.n_time_points)
        
        # Dissolved Oxygen: May rise if cells stop consuming O2
        do = 50 + 5 * self.time/10 + np.random.normal(0, 1, self.n_time_points)

        return pd.DataFrame({
            'BatchID': batch_id,
            'Time': self.time,
            'Glucose': glucose,
            'Lactate': lactate,
            'pH': ph,
            'Temperature': temp,
            'Agitation': agitation,
            'Dissolved_Oxygen': do,
            'Label': 'Faulty'
        })

    def generate_dataset(self, n_golden=30, n_faulty=5):
        batches = []
        for i in range(n_golden):
            batches.append(self.generate_golden_batch(f'Batch_G_{i:03d}'))
        
        for i in range(n_faulty):
            batches.append(self.generate_faulty_batch(f'Batch_F_{i:03d}'))
            
        return pd.concat(batches, ignore_index=True)

if __name__ == "__main__":
    generator = SyntheticDataGenerator()
    df = generator.generate_dataset()
    df.to_csv('data/synthetic_batches.csv', index=False)
    print("Synthetic data generated: data/synthetic_batches.csv")
