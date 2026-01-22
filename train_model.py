import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.datasets import fetch_california_housing
import numpy as np

# Load dataset
housing = fetch_california_housing()
X = housing.data
y = housing.target


X = X[:, [0, 5]]
y = y * 100 

scaler = StandardScaler()
X = scaler.fit_transform(X)


X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)


X_train = torch.FloatTensor(X_train)
y_train = torch.FloatTensor(y_train).reshape(-1, 1)
X_test = torch.FloatTensor(X_test)
y_test = torch.FloatTensor(y_test).reshape(-1, 1)


class HousePriceModel(nn.Module):
    def __init__(self):
        super(HousePriceModel, self).__init__()
        self.fc1 = nn.Linear(2, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()
    
    def forward(self, x):
        x = self.relu(self.fc1(x))
        x = self.relu(self.fc2(x))
        x = self.fc3(x)
        return x


model = HousePriceModel()
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)


epochs = 100
for epoch in range(epochs):
   
    outputs = model(X_train)
    loss = criterion(outputs, y_train)
    
   
    optimizer.zero_grad()
    loss.backward()
    optimizer.step()
    
    if (epoch + 1) % 10 == 0:
        print(f"The Epoch is  [{epoch+1}/{epochs}],with Loss: {loss.item():.4f}")


with torch.no_grad():
    train_out = model(X_train)
    train_loss = criterion(train_out, y_train)
    
    test_out = model(X_test)
    test_loss = criterion(test_out, y_test)
    
    print(f"\nthe Training Loss (MSE) is : {train_loss:.4f}")
    print(f"the Testing Loss (MSE) is: {test_loss:.4f}")


torch.save(model.state_dict(), "model.pth")
import pickle
with open("scaler.pkl", "wb") as f:
    pickle.dump(scaler, f)

print("\nthe Model is saved as 'model.pth'")
print("the Scaler is saved as 'scaler.pkl'")
