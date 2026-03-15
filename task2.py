import numpy as np
import pandas as pd
import yfinance as yf
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import precision_score, recall_score, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler

np.random.seed(42)
torch.manual_seed(42)

# 1. Fetch and Prepare Data
ticker = "SPY"
data = yf.download(ticker, start="2010-01-01", end="2024-01-01", progress=False)

features = data[['Open', 'High', 'Low', 'Close', 'Volume']].values
scaler = StandardScaler()
features_scaled = scaler.fit_transform(features)

close_prices = data['Close'].values.flatten()

W = 60
H = 15
drop_threshold = 0.03  # 3% drop

X, Y = [], []
T = len(features_scaled)

for i in range(W, T - H):
    window_features = features_scaled[i-W:i]
    
    current_price = close_prices[i-1]
    future_min_price = np.min(close_prices[i:i+H])
    price_drop = (current_price - future_min_price) / current_price
    
    label = 1.0 if price_drop > drop_threshold else 0.0
    
    X.append(window_features)
    Y.append(label)

X = np.array(X, dtype=np.float32).transpose(0, 2, 1) 
Y = np.array(Y, dtype=np.float32)[:, np.newaxis]

train_size = int(len(X) * 0.8)
X_train, X_test = X[:train_size], X[train_size:]
Y_train, Y_test = Y[:train_size], Y[train_size:]

train_loader = DataLoader(TensorDataset(torch.tensor(X_train), torch.tensor(Y_train)), batch_size=64, shuffle=True)
test_loader = DataLoader(TensorDataset(torch.tensor(X_test), torch.tensor(Y_test)), batch_size=64, shuffle=False)

# 2. Model Definition
class MarketIncidentPredictor(nn.Module):
    def __init__(self, num_features, window_size):
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv1d(num_features, 16, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2),
            nn.Conv1d(16, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool1d(2)
        )
        self.fc = nn.Sequential(
            nn.Linear(32 * (window_size // 4), 32),
            nn.ReLU(),
            nn.Dropout(0.5),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        x = self.conv(x)
        x = x.view(x.size(0), -1)
        return self.fc(x)

model = MarketIncidentPredictor(num_features=5, window_size=W)
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.0005)

# 3. Training Loop
epochs = 20
for epoch in range(epochs):
    model.train()
    for batch_x, batch_y in train_loader:
        optimizer.zero_grad()
        outputs = model(batch_x)
        loss = criterion(outputs, batch_y)
        loss.backward()
        optimizer.step()

# 4. Evaluation
model.eval()
all_preds, all_targets = [], []
with torch.no_grad():
    for batch_x, batch_y in test_loader:
        outputs = model(batch_x)
        all_preds.extend(outputs.numpy())
        all_targets.extend(batch_y.numpy())

all_preds = np.array(all_preds)
all_targets = np.array(all_targets)
preds_binary = (all_preds > 0.5).astype(int)

print(f"Base Rate (Positive Class %): {np.mean(all_targets):.4f}")
print(f"ROC-AUC: {roc_auc_score(all_targets, all_preds):.4f}")
print(f"Precision: {precision_score(all_targets, preds_binary, zero_division=0):.4f}")
print(f"Recall: {recall_score(all_targets, preds_binary, zero_division=0):.4f}")
print(f"F1-Score: {f1_score(all_targets, preds_binary, zero_division=0):.4f}")