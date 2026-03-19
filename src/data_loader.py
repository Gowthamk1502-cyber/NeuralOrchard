import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class FruitQualityDataset(Dataset):
    \"\"\"
    Mock dataset for Fruit Quality Management.
    Provides dummy images, sensor data, and timestamp sequences for STGAT.
    In a real scenario, this would load the Kaggle Fruit Quality Dataset.
    \"\"\"
    def __init__(self, num_samples=100, seq_length=5, img_size=(3, 224, 224), sensor_dim=10):
        super().__init__()
        self.num_samples = num_samples
        self.seq_length = seq_length
        self.img_size = img_size
        self.sensor_dim = sensor_dim
        
        # Mock labels: 0=Bad, 1=Mixed/Mild, 2=Good (Fresh)
        self.labels = np.random.randint(0, 3, size=(num_samples,))

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Mock image data (C, H, W) normalized
        img = torch.randn(*self.img_size)
        
        # Mock sensor data (e.g., pH, firmness, temperature, humidity)
        sensor = torch.randn(self.sensor_dim)
        
        # Mock sequential data for LSTM: shape (seq_length, hidden_dim)
        # Note: In practice, this corresponds to historical embeddings or features over `t` days.
        # We will generate a dummy sequence of features. The model's LSTM takes (batch, seq, feat)
        # We'll just provide a raw sequence of temporal features.
        seq = torch.randn(self.seq_length, 128) # Assuming hidden_dim=128
        
        label = torch.tensor(self.labels[idx], dtype=torch.long)
        
        # Keep track of timestamps to compute delta_t for temporal edge weighting
        # Assuming timestamps are linearly spaced for each sequence
        timestamps = torch.arange(0, self.seq_length, dtype=torch.float32)

        return {
            'image': img,
            'sensor': sensor,
            'sequence': seq,
            'timestamps': timestamps,
            'label': label,
            'id': idx
        }

def get_dataloader(batch_size=16, num_samples=100, seq_length=5):
    dataset = FruitQualityDataset(num_samples=num_samples, seq_length=seq_length)
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True)
    return dataloader

if __name__ == '__main__':
    loader = get_dataloader(batch_size=4)
    batch = next(iter(loader))
    print(\"Batch Loaded Successfully:\")
    print(\"Images shape:\", batch['image'].shape)
    print(\"Sensor shape:\", batch['sensor'].shape)
    print(\"Labels:\", batch['label'])
