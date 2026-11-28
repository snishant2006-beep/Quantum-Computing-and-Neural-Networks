import torch
import torch.nn as nn
import pandas as pd
import numpy as np

data_train = pd.read_csv()
data_test = pd.read_csv()
data_train = np.array(data_train)
data_test = np.array(data_test)
np.random.shuffle(data_train)

X_train = torch.tensor(data_train[1000:, 1:] / 255., dtype=torch.float32)
Y_train = torch.tensor(data_train[1000:, 0], dtype=torch.long)

X_test = torch.tensor(data_test[:1000, 1:] / 255., dtype=torch.float32)
Y_test = torch.tensor(data_test[:1000, 0], dtype=torch.long)


class NeuralNetwork(nn.Module):
    def __init__(self):
        super().__init__()
        self.W1 = nn.Linear(784, 128)
        self.W2 = nn.Linear(128, 10)

    def forward(self, X):
        A1 = torch.relu(self.W1(X))
        Z2 = self.W2(A1)
        return Z2


model = NeuralNetwork()

loss_fn = nn.CrossEntropyLoss()
optimizer = torch.optim.SGD(model.parameters(), lr=0.10)

for i in range(500):
    Z2 = model(X_train)
    loss = loss_fn(Z2, Y_train)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if i % 10 == 0:
        predictions = torch.argmax(Z2, dim=1)
        accuracy = (predictions == Y_train).float().mean()
        print(f"Iteration {i}: Loss = {loss.item():.4f}, Accuracy = {accuracy.item():.4f}")

with torch.no_grad():
    Z2_test = model(X_test)
    predictions_test = torch.argmax(Z2_test, dim=1)
    accuracy_test = (predictions_test == Y_test).float().mean()

print("Test accuracy:", accuracy_test.item())
