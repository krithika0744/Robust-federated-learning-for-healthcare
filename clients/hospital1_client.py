import torch
import torch.nn as nn
import torch.optim as optim
from security.differential_privacy import add_dp_noise

def train_local_model(model, X, y, epochs=5):

    # convert data to tensors
    X_tensor = torch.tensor(X, dtype=torch.float32)
    y_tensor = torch.tensor(y.values, dtype=torch.float32).view(-1, 1)

    criterion = nn.BCELoss()
    optimizer = optim.Adam(model.parameters(), lr=0.001)

    for epoch in range(epochs):

        optimizer.zero_grad()

        outputs = model(X_tensor)

        loss = criterion(outputs, y_tensor)

        loss.backward()

        optimizer.step()
    model = add_dp_noise(model)
    return model.state_dict()