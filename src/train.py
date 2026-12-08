from pathlib import Path
import torch
import pandas as pd
import torch.nn as nn
import matplotlib.pyplot as plt
from sklearn.model_selection import KFold
from sklearn.preprocessing import RobustScaler
from torch.utils.data import TensorDataset, DataLoader
import copy
import joblib

# Config
EMBEDDINGS_PATH = "../data/dataframes/bryceEmbeddings.pkl"
MODEL_PATH = Path('models')
EPOCHS = 25
BATCH_SIZE = 64
LR = 0.001
DECAY = 1e-4
SEED = 42
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def load_data(path):
    with open(path, "rb") as f:
        data = pd.read_pickle(f)
    return data.drop(columns="id")

def standardize(trainX, valX, trainy, valy):
    cols = ["price", "year"]
    scaler = RobustScaler()
    train_std = trainX.copy()
    val_std = valX.copy()

    scaler.fit(train_std[cols])
    train_std[cols] = scaler.transform(train_std[cols])
    val_std[cols] = scaler.transform(val_std[cols])
    return train_std, val_std, trainy/100, valy/100, scaler

def toTensorDataset(X, y):
    numerical_data = torch.tensor(X[["price", "year"]].values, dtype=torch.float32)
    text_embedding = torch.stack(X["text"].tolist()).squeeze(1)
    image_embedding = torch.stack(X["image"].tolist()).squeeze(1)
    x_tensor = torch.cat([numerical_data, text_embedding, image_embedding], dim=1)
    y_tensor = torch.tensor(y.values, dtype=torch.float32).unsqueeze(1)
    dataset = TensorDataset(x_tensor, y_tensor)
    dataset_loader = DataLoader(dataset, batch_size=BATCH_SIZE, shuffle=True)
    return dataset_loader

def cleanData(path):
    data = load_data(path)
    data = data.dropna(subset=["price", "year"])
    x = data.drop(columns=["rating"])
    y = data["rating"]
    return x, y

class MLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(1026, 512),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(512,256),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(256,128),
            nn.ReLU(),
            nn.Linear(128,1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.model(x)

def train(model, train_loader, val_loader, epochs=EPOCHS, verbose=False):
    optimizer = torch.optim.AdamW(model.parameters(), lr=LR, weight_decay=DECAY)
    criterion = nn.MSELoss()
    val_losses = []
    for epoch in range(epochs):
        model.train()
        train_loss = 0
        for xb, yb in train_loader:
            xb, yb = xb.to(DEVICE), yb.to(DEVICE)

            optimizer.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            optimizer.step()

            train_loss += loss.item() * len(xb)

        model.eval()
        val_loss = 0
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(DEVICE), yb.to(DEVICE)
                val_loss += criterion(model(xb), yb).item() * len(xb)
                if(verbose):
                    pass
        train_loss = train_loss/len(train_loader.dataset)
        val_loss = val_loss/len(val_loader.dataset)
        val_losses.append(val_loss)
        if(verbose):
            print(f"Epoch {epoch + 1}: train {train_loss * 100:.4f} | val {val_loss * 100:.4f}")
    return val_losses

def kFold(X,y):
    #X, y = cleanData(EMBEDDINGS_PATH)
    kf = KFold(n_splits=5, shuffle=True, random_state=42)

    for fold, (train_idx, val_idx) in enumerate(kf.split(X)):
        print(f"---------------FOLD {fold+1}---------------")
        # init train and test sets
        xtr, xte = X.iloc[train_idx], X.iloc[val_idx]
        ytr, yte = y.iloc[train_idx], y.iloc[val_idx]

        # standardize the features
        xtr, xte, ytr, yte, scaler = standardize(xtr, xte, ytr, yte)

        # turn them everything into pytorch dataloaders
        train_loader = toTensorDataset(xtr, ytr)
        val_loader = toTensorDataset(xte, yte)

        # create the model
        model = MLP().to(DEVICE)

        # train it 
        _ = train(model, train_loader, val_loader)
