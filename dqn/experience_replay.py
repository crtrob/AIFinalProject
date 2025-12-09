# Author: Carter Roberts
# Institution: Loyola University New Orleans
# Instructor: Dr. Omar EL Khatib
# Filename: experience_replay.py
# Description: Contains experience replay to train DQN agent for flappy bird reinforcement 
# learning agent for final project in COSC-A405-001: Artificial Intelligence
# Date Created: 12/8/2025
# Date Modified: 12/8/2025

# need deque structure to not run out of memory while collecting state/action data
from collections import deque
import random

# 
class ReplayMemory():
    # class constructor, requires max length of memory and seed to control random, makes 
    # memory
    def __init__(self, maxlen, seed = None):
        self.memory = deque([], maxlen = maxlen)

        # Optional seed for reproducability
        if seed is not None:
            random.seed(seed)
    
    # adds state/action data to end of memory 
    def append(self, transition):
        self.memory.append(transition)
    
    # gives a randomized sample of specified size from the memory
    def sample(self, sample_size):
        return random.sample(self.memory, sample_size)
    
    # overloads function to get length and returns length of memory
    def __len__(self):
        return len(self.memory)