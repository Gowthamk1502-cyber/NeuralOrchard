import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical
import numpy as np

# Import components
from src.data_loader import get_dataloader
from src.models import FeatureExtractor, temporal_weight, rewire_graph, U_STGAT, PPOAgent
from src.environment import FruitEnv

def train():
    # -----------------------------------------------------------------
    # Configuration
    # -----------------------------------------------------------------
    batch_size = 32
    hidden_dim = 128
    sensor_dim = 10
    seq_length = 5
    epochs = 10
    
    # -----------------------------------------------------------------
    # Instantiations
    # -----------------------------------------------------------------
    print(\"Initializing data loader and models...\")
    loader = get_dataloader(batch_size=batch_size, num_samples=320, seq_length=seq_length)
    
    # Calculate output dimension of feature extractor: out_dim + sensor_dim = 128 + 10 = 138
    feat_out_dim = 128
    spatial_in_dim = feat_out_dim + sensor_dim
    
    extractor = FeatureExtractor(sensor_dim=sensor_dim, out_dim=feat_out_dim)
    stgat = U_STGAT(in_dim=spatial_in_dim, hidden_dim=hidden_dim, num_classes=3)
    ppo = PPOAgent(state_dim=hidden_dim, action_dim=3) # 3 Actions (Discard, Store, Sell)
    env = FruitEnv(alpha=0.5, beta=0.3)
    
    # -----------------------------------------------------------------
    # Optimizers & Loss Functions
    # -----------------------------------------------------------------
    # In practice, CNN features are optimized, but we might freeze ResNet for faster mock training
    for param in extractor.cnn.parameters():
        param.requires_grad = False
        
    optimizer_stgat = optim.Adam(
        list(extractor.fc.parameters()) + list(stgat.parameters()), 
        lr=1e-3
    )
    optimizer_ppo = optim.Adam(ppo.parameters(), lr=1e-3)
    
    loss_cls_fn = nn.CrossEntropyLoss()
    loss_unc_fn = nn.MSELoss()
    
    # -----------------------------------------------------------------
    # Training Loop
    # -----------------------------------------------------------------
    print(\"Starting training loop...\")
    for epoch in range(epochs):
        epoch_stgat_loss = 0.0
        epoch_ppo_loss = 0.0
        epoch_profit = 0.0
        epoch_waste = 0.0
        
        for batch in loader:
            images = batch['image']
            sensors = batch['sensor']
            seq = batch['sequence']
            labels = batch['label']       # True Quality
            timestamps = batch['timestamps']
            
            # =========================================================
            # STGAT FORWARD PASS (Quality & Uncertainty Prediction)
            # =========================================================
            optimizer_stgat.zero_grad()
            
            # Step 1: Feature Extraction
            features = extractor(images, sensors)  # Shape: (batch_size, spatial_in_dim)
            
            # Step 2: Graph Construction (Adaptive Graph Rewiring)
            edge_index = rewire_graph(features, threshold=0.8)
            
            # (Optional) Step 2.5: Temporal Edge Weighting - This would be applied as 
            # edge_weight = temporal_weight(...) in a customized GATConv, but native
            # GATConv computes attention dynamically. We omit explicit weighting here
            # to fit native PyG implementation, though formula was provided.
            
            # Step 3: STGAT Forward
            quality_logits, uncertainty, embedding = stgat(features, edge_index, seq)
            
            # Uncertainty error signal (Mocked as how wrong the classifier was)
            # A common approach: uncertainty should match the inverted probability of the true label
            probs = torch.softmax(quality_logits, dim=-1)
            true_probs = probs[torch.arange(batch_size), labels]
            error_signal = 1.0 - true_probs.detach() # Target uncertainty
            
            # Step 4: STGAT Loss Formulation
            loss_cls = loss_cls_fn(quality_logits, labels)
            loss_unc = loss_unc_fn(uncertainty.squeeze(-1), error_signal)
            
            STGAT_Loss = loss_cls + 0.1 * loss_unc
            
            STGAT_Loss.backward()
            optimizer_stgat.step()
            
            epoch_stgat_loss += STGAT_Loss.item()
            
            # =========================================================
            # PPO FORWARD PASS (Decision Engine)
            # =========================================================
            optimizer_ppo.zero_grad()
            
            # State = STGAT Output embedding (detach so PPO doesn't affect STGAT weights)
            state = embedding.detach()
            
            action_probs, value = ppo(state)
            
            # Sample action
            m = Categorical(action_probs)
            action = m.sample()
            log_prob = m.log_prob(action)
            entropy = m.entropy()
            
            # Environment Step
            rewards = []
            profits = []
            wastes = []
            
            # The env validates each item in the batch
            # We treat each image in the batch as an independent step for the PPO
            for i in range(batch_size):
                act = action[i].item()
                t_qual = labels[i].item()
                unc = uncertainty[i].item()
                
                # Risk-Aware Reward
                r, p, w = env.step(act, t_qual, unc)
                rewards.append(r)
                profits.append(p)
                wastes.append(w)
            
            rewards_t = torch.tensor(rewards, dtype=torch.float32)
            
            # PPO Loss Calculation (Simplified Advantage Actor-Critic for mock)
            # In a full PPO, we'd collect trajectories and compute Generalized Advantage Estimation (GAE)
            # and use clipped surrogate objective. We simulate a 1-step TD update here.
            advantage = rewards_t - value.squeeze(-1).detach()
            
            # Actor Loss (Surrogate)
            actor_loss = -(log_prob * advantage).mean()
            
            # Critic (Value) Loss
            critic_loss = nn.MSELoss()(value.squeeze(-1), rewards_t)
            
            # Total PPO Loss = Policy Loss + Value Loss - Entropy Bonus
            PPO_Loss = actor_loss + 0.5 * critic_loss - 0.01 * entropy.mean()
            
            PPO_Loss.backward()
            optimizer_ppo.step()
            
            epoch_ppo_loss += PPO_Loss.item()
            epoch_profit += sum(profits) / batch_size
            epoch_waste += sum(wastes) / batch_size
            
        print(f\"Epoch [{epoch+1}/{epochs}] | \"
              f\"STGAT Loss: {epoch_stgat_loss/len(loader):.4f} | \"
              f\"PPO Loss: {epoch_ppo_loss/len(loader):.4f} | \"
              f\"Avg Profit: {epoch_profit/len(loader):.2f} | \"
              f\"Avg Waste: {epoch_waste/len(loader):.2f}\")

if __name__ == '__main__':
    train()
