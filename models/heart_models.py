import torch
import torch.nn as nn


class HeartDiseaseModel(nn.Module):

    def __init__(self, input_size):

        super(HeartDiseaseModel, self).__init__()

        self.layer1 = nn.Linear(input_size, 32)
        self.layer2 = nn.Linear(32, 16)
        self.layer3 = nn.Linear(16, 1)

        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()

    def forward(self, x):

        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.sigmoid(self.layer3(x))

        return x