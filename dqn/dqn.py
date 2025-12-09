# Author: Carter Roberts
# Institution: Loyola University New Orleans
# Instructor: Dr. Omar EL Khatib
# Filename: dqn.py
# Description: Contains deep Q learning neural network for flappy bird reinforcement learning 
# agent for final project in COSC-A405-001: Artificial Intelligence
# Date Created: 12/8/2025
# Date Modified: 12/8/2025

import torch
from torch import nn
import torch.nn.functional as F

# class which embodies the neural network
class DQN(nn.Module):
    # class constructor; requires dimension of input, output and hidden layers and creates em
    def __init__(self, state_dim, action_dim, hidden_dim = 256):
        # calls constructor for superclass, i.e parent DQN class within torch.nn
        super(DQN, self).__init__()
        # input layer is implicit in pytorch; no code needed to create that
        # defines second ("hidden") layer
        self.fc1 = nn.Linear(state_dim, hidden_dim)
        # defines output layer
        self.fc2 = nn.Linear(hidden_dim, action_dim)
    
    # forward propagates the NN using given state
    def forward(self, x):
        x = F.relu(self.fc1(x))
        return self.fc2(x)
    