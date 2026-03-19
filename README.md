# Uncertainty-Aware Spatio-Temporal Graph Attention with Hierarchical PPO for Intelligent Fruit Quality Management

![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)
![PyTorch](https://img.shields.io/badge/PyTorch-2.0+-red.svg)

## 📌 Title
**\"Uncertainty-Aware Spatio-Temporal Graph Attention with Hierarchical PPO for Intelligent Fruit Quality Management\"**

## 📌 Abstract
This paper proposes a novel framework for fruit quality management by integrating Spatio-Temporal Graph Attention Networks (STGAT) with Proximal Policy Optimization (PPO). The model captures spatial dependencies among fruits and temporal ripening dynamics while incorporating uncertainty-aware predictions. A hierarchical reinforcement learning strategy is employed to optimize decision-making under uncertainty, including sorting, storage, and pricing actions. Additionally, temporal edge decay and adaptive graph rewiring mechanisms are introduced to model dynamic relationships. Experimental results demonstrate improved accuracy, reduced waste, and better profit optimization compared to baseline methods.

---

## 🧠 Model Architecture & Methodology

- **Feature Extraction:** Pretrained `ResNet18` combined with physical sensor fusion.
- **Adaptive Graph Rewiring:** Nodes (fruits) are dynamically connected based on a feature cosine-similarity threshold.
- **Uncertainty-Aware STGAT:** Uses Spatio-Temporal Graph Attention (`GATConv`) plus `LSTM` to predict both the fruit quality and a probabilistic uncertainty rating.
- **Decision Engine (PPO):** An Actor-Critic Reinforcement Learning agent that balances actions (Discard, Store, Sell) using a novel **Risk-Aware Reward**:
  $$R = \\text{Profit} - \\alpha \\cdot \\text{Uncertainty} - \\beta \\cdot \\text{Waste}$$

---

## 🚀 Minimum Working Example Components
- [x] **STGAT + Uncertainty Prediction**
- [x] **Temporal Edge Weighting & Adaptive Rewiring**
- [x] **PPO with Risk-Aware Reward**

---

## 📦 Project Structure
```text
Fruit-Quality-Management/
│
├── src/
│   ├── models.py         # STGAT, FeatureExtractor, PPOAgent
│   ├── environment.py    # Reinforcement Learning FruitEnv
│   ├── data_loader.py    # Torch Dataset handling modalities
│
├── dataset/              # Default dataset directory
├── scripts/
│   └── download_data.py  # Script to download Kaggle datasets automatically
│
├── train.py              # Main training loop
├── requirements.txt      # Python dependencies
└── README.md             # This file
```

---

## ⚙️ Installation & Setup

1. **Clone the repository:**
   ```bash
   git clone https://github.com/your-username/Fruit-Quality-Management.git
   cd Fruit-Quality-Management
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **Download Dataset:**
   We use Kaggle datasets. Ensure you have your `kaggle.json` configured in your home directory or simply run the dataset script:
   ```bash
   python scripts/download_data.py
   ```

## 🧪 Training the Pipeline

Run the end-to-end training pipeline:
```bash
python train.py
```

## 🧠 Your Novel Contributions
• Introduction of uncertainty-aware STGAT for robust fruit quality prediction.  
• Temporal edge decay mechanism to model dynamic relationships.  
• Adaptive graph rewiring for real-time topology updates.  
• Risk-sensitive reward formulation integrating uncertainty into decision-making.  
• Integration of hierarchical PPO for multi-level decision optimization.
