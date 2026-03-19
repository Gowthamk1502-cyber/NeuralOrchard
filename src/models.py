import torch
import torch.nn as nn
import torchvision.models as models
from torch_geometric.nn import GATConv
import torch.nn.functional as F

# ==========================================
# 3.1 Feature Extraction
# ==========================================
class FeatureExtractor(nn.Module):
    def __init__(self, sensor_dim=10, out_dim=128):
        super().__init__()
        # Use pretrained ResNet18
        resnet = models.resnet18(pretrained=True)
        # Remove the final classification layer to get the 512-dim features
        self.cnn = nn.Sequential(*list(resnet.children())[:-1])
        
        # Linear layer to compress image features
        self.fc = nn.Linear(512, out_dim)
        
        # We'll output: cat(img_feat, sensor), so total dim = out_dim + sensor_dim

    def forward(self, img, sensor):
        img_feat = self.cnn(img)          # Shape: (batch, 512, 1, 1)
        img_feat = img_feat.view(img_feat.size(0), -1) # Flatten -> (batch, 512)
        img_feat = self.fc(img_feat)      # Shape: (batch, out_dim)
        
        # Combine image and sensor modalities
        return torch.cat([img_feat, sensor], dim=1)

# ==========================================
# 3.2 Temporal Edge Weighting
# ==========================================
def temporal_weight(delta_t, lam=0.1):
    \"\"\"
    W_ij(t) = e^(-lam * delta_t)
    Weights edges based on the time difference between measurements.
    \"\"\"
    return torch.exp(-lam * delta_t)

# ==========================================
# 3.4 Adaptive Graph Rewiring
# ==========================================
def rewire_graph(features, threshold=0.8):
    \"\"\"
    Dynamically creates edges between nodes (fruits in a batch or cluster) 
    if their cosine similarity exceeds a threshold.
    \"\"\"
    batch_size = features.size(0)
    
    # Normalize features to compute cosine similarity easily via dot product
    features_norm = F.normalize(features, p=2, dim=1)
    similarity_matrix = torch.matmul(features_norm, features_norm.t())
    
    # Find indices where similarity > threshold
    # Also ignore self loops if desired, but GAT is fine with (or without) them. We'll include self-loops for stability.
    # Note: we need edge_index to be of shape (2, num_edges)
    edges = (similarity_matrix > threshold).nonzero(as_tuple=False).t()
    return edges

# ==========================================
# 3.3 Uncertainty-Aware STGAT
# ==========================================
class U_STGAT(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes=3):
        super().__init__()
        # GAT Layers for spatial dependencies
        self.gat1 = GATConv(in_dim, hidden_dim, heads=4, concat=True)
        self.gat2 = GATConv(hidden_dim * 4, hidden_dim, heads=1, concat=False)

        # LSTM for temporal ripening dynamics
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, batch_first=True)

        # Multi-task outputs
        self.quality_head = nn.Linear(hidden_dim, num_classes)
        self.uncertainty_head = nn.Linear(hidden_dim, 1)

    def forward(self, x, edge_index, seq):
        \"\"\"
        x: spatial features (batch_nodes, in_dim)
        edge_index: graph connectivity (2, num_edges)
        seq: temporal sequence (batch_nodes, seq_length, hidden_dim)
        \"\"\"
        # 1. Spatial Processing (GAT)
        x = torch.relu(self.gat1(x, edge_index))
        x = self.gat2(x, edge_index) # Output shape: (batch_nodes, hidden_dim)
        
        # Prepare for LSTM: We need to feed the spatial embedding into the LSTM optionally.
        # But per the problem formulation, seq is fed to LSTM, and we take out[:, -1, :].
        # A true ST (Spatio-Temporal) approach would weave them. 
        # Here we follow the provided architecture closely.
        out, (hn, cn) = self.lstm(seq)
        
        # Take the last hidden state
        h = out[:, -1, :]
        
        # Incorporate spatial features `x` with temporal features `h`
        # Using addition as a simple fusion mechanism (could also concat)
        h_fused = h + x
        
        # 2. Quality and Uncertainty Predictions
        quality = self.quality_head(h_fused)
        uncertainty = torch.sigmoid(self.uncertainty_head(h_fused))

        return quality, uncertainty, h_fused

# ==========================================
# 4.3 PPO Agent
# ==========================================
class PPOAgent(nn.Module):
    def __init__(self, state_dim, action_dim):
        super().__init__()

        # Actor: Outputs action probabilities (e.g. 0=Discard, 1=Store, 2=Sell)
        self.actor = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, action_dim),
            nn.Softmax(dim=-1)
        )

        # Critic: Outputs state-value estimate (scalar)
        self.critic = nn.Sequential(
            nn.Linear(state_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 1)
        )

    def forward(self, state):
        action_probs = self.actor(state)
        value = self.critic(state)
        return action_probs, value
