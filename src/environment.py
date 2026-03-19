class FruitEnv:
    \"\"\"
    Mock environment for Fruit Quality Management reinforcing PPO agent.
    
    Actions:
    0: Discard / Process for compost
    1: Store for further ripening
    2: Sell immediately (Premium or Discount)
    
    States:
    Quality (Ground truth mock): 0=Bad, 1=Mixed, 2=Good
    \"\"\"
    def __init__(self, alpha=0.5, beta=0.3):
        self.alpha = alpha  # Weight for uncertainty penalty
        self.beta = beta    # Weight for waste penalty
        
    def step(self, action, true_quality, uncertainty):
        \"\"\"
        Take action and return (reward, profit, waste).
        
        Logic:
        - Waste happens if Bad quality is sent to sell, or if stored too long 
          (abstracted as a flat penalty for storing bad fruit).
        - Profit happens if Good/Mixed quality is sold.
        
        true_quality: int (0=Bad, 1=Mixed, 2=Good)
        action: int (0, 1, 2)
        uncertainty: float (predicted uncertainty risk)
        \"\"\"
        profit = 0.0
        waste = 0.0
        
        # Calculate Base Profit and Waste
        if action == 0:  # Discard
            if true_quality == 0:
                profit = 1.0  # Saved transportation costs / sold for compost
                waste = 0.1   # Minimal waste impact since it was already bad
            else:
                profit = 0.0
                waste = 5.0   # Perfectly good fruit thrown away!
                
        elif action == 1: # Store
            if true_quality == 0:
                profit = -2.0 # Wasting storage space and time cooling bad fruit
                waste = 2.0   # Spread rot to others
            elif true_quality == 1:
                profit = 2.0  # Value increases as it ripens properly
                waste = 0.5   # Minor spoilage risk
            else:
                profit = -1.0 # Already ripe, storing it might over-ripen
                waste = 1.0   # Risk of deteriorating from good to bad
                
        elif action == 2: # Sell
            if true_quality == 0:
                profit = -5.0 # Customer returns / bad reputation
                waste = 10.0  # Massive impact
            elif true_quality == 1:
                profit = 5.0  # Sold at discount
                waste = 0.0
            else:
                profit = 10.0 # Sold at premium
                waste = 0.0
                
        # Risk-Aware Reward Formulation
        reward = profit - self.alpha * uncertainty - self.beta * waste
        
        return reward, profit, waste
