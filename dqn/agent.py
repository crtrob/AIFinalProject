# Author: Carter Roberts
# Institution: Loyola University New Orleans
# Instructor: Dr. Omar EL Khatib
# Filename: agent.py
# Description: Contains artificial intelligence agent for flappy bird reinforcement learning 
# agent for final project in COSC-A405-001: Artificial Intelligence
# Date Created: 12/8/2025
# Date Modified: 12/8/2025

import gymnasium as gym
import numpy as np

import matplotlib
import matplotlib.pyplot as plt

import random
import torch
from torch import nn
import yaml 

from experience_replay import ReplayMemory
from dqn import DQN

from datetime import datetime, timedelta
import argparse
import itertools 

import flappy_bird_gymnasium
import os

# For printing date and time
DATE_FORMAT = "%m-%d %H:%M:%S"

# Directory for saving run info
RUNS_DIR = "runs"
os.makedirs(RUNS_DIR, exist_ok = True)

# 'Agg': used to generate plots as images and save them to a file instead of rendering to screen
matplotlib.use('Agg')

# check gpu or cpu
device = 'cuda' if torch.cuda.is_available() else 'cpu'
# force cpu
device = 'cpu'

# Deep Q-Learning agent with neural network involved
class Agent:
    # class constructor which ingests hyperparameters from "hyperparameter.yml" file
    def __init__(self, hyperparameter_set):
        # reads from hyperparameters.yml
        with open('hyperparameters.yml', 'r') as file:
            # uses yaml to safe load everything into hyperparameter_sets
            all_hyperparameter_sets = yaml.safe_load(file)
            # casts this as hyperparameter set specifically
            hyperparameters = all_hyperparameter_sets[hyperparameter_set]

        # save as variable set in class
        self.hyperparameter_set = hyperparameter_set

        # identifier for instance
        self.env_id             = hyperparameters['env_id']
        # learning rate for neural network optimization
        self.learning_rate_a    = hyperparameters['learning_rate_a']
        # discount factor for neural network optimization
        self.discount_factor_g  = hyperparameters['discount_factor_g']
        # number of actions before policy/target networks sync
        self.network_sync_rate  = hyperparameters['network_sync_rate']
        # size of experience replay memory
        self.replay_memory_size = hyperparameters['replay_memory_size']
        # size of training dataset sampled from experience replay memory
        self.mini_batch_size    = hyperparameters['mini_batch_size']
        # initial epsilon value where 1 = 100% random actions
        self.epsilon_init       = hyperparameters['epsilon_init']
        # epsilon decay multiplier
        self.epsilon_decay      = hyperparameters['epsilon_decay']
        # minimum value for epsilon
        self.epsilon_min        = hyperparameters['epsilon_min']
        # stop training after reaching this number of rewards
        self.stop_on_reward     = hyperparameters['stop_on_reward']
        # number of hidden layer nodes
        self.fc1_nodes          = hyperparameters['fc1_nodes']
        # Get optional environment-specific parameters
        self.env_make_params    = hyperparameters.get('env_make_params', {})

        # Neural network loss function, mean squared error
        self.loss_fn = nn.MSELoss() 
        # Neural network optimizer, initialized later
        self.optimizer = None

        # Path to Run info
        self.LOG_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.log')
        self.MODEL_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.pt')
        self.GRAPH_FILE = os.path.join(RUNS_DIR, f'{self.hyperparameter_set}.png')

    # runs the agent
    def run(self, is_training = True, render = False):
        if is_training:
            start_time = datetime.now()
            last_graph_update_time = start_time

            log_message = f"{start_time.strftime(DATE_FORMAT)}: Training starting..."
            print(log_message)
            with open(self.LOG_FILE, 'w') as file:
                file.write(log_message + '\n')

        # creates instance of flappy bird environment, rendered for human eyes, which does not need the lidar
        # for testing, can use a simpler environment in gymnasium, that of a cart moved by a pole
        env = gym.make(self.env_id, render_mode = "human" if render else None, **self.env_make_params)

        # get number of states and number of actions and turn into DQN 
        num_actions = env.action_space.n
        num_states = env.observation_space.shape[0]
        policy_dqn = DQN(num_states, num_actions, self.fc1_nodes).to(device)
        
        # variable to keep track of each training episode's reward count
        rewards_per_episode = []

        # check if the agent is training
        if is_training:
            # make experience replay 
            replay_memory = ReplayMemory(self.replay_memory_size)

            # initialize epsilon for epsilon-greedy algorithm
            epsilon = self.epsilon_init

            # declares target network to project future outcomes onto policy network, keeping it more stable/honest
            target_dqn = DQN(num_states, num_actions, self.fc1_nodes).to(device)
            # sets up sync between target & policy network by copying weights / biases from dictionary of policy network
            target_dqn.load_state_dict(policy_dqn.state_dict())
            # variable to count how many actions taken until total sync
            step_count = 0

            # Variable to keep track of epsilon decay
            epsilon_history = []

            # Policy optimizer, Adam, which can be changed easily
            self.optimizer = torch.optim.Adam(policy_dqn.parameters(), lr = self.learning_rate_a)

            # Track best reward here
            best_reward = -9999999
        else:
            # Load learned policy
            policy_dqn.load_state_dict(torch.load(self.MODEL_FILE))

            # switch model to evaluation mode
            policy_dqn.eval()

        # continual training by episode
        for episode in itertools.count():
            # initializes environment of instance
            state, _ = env.reset()
            # converts environment into a tensor for use in network
            state = torch.tensor(state, dtype = torch.float, device = device)

            # variable to hold reward for episode
            episode_reward = 0.0
            # infinite loop of play until lose or get stop reward:
            terminated = False
            while (not terminated and episode_reward < self.stop_on_reward):
                # if training and get a random number under current epsilon:
                if is_training and random.random() < epsilon:
                    # get a random action, either 0 for doing nothing or 1 for flapping
                    action = env.action_space.sample()
                    # convert this random action to a tensor for network too
                    action = torch.tensor(action, dtype = torch.int64, device = device)
                # otherwise,
                else:
                    # disabling gradient calculation since unneeded when using DQN
                    with torch.no_grad():
                        # do an action assigned by policy DQN, which will slowly become more reliable
                        # will give highest Q out of DQN to action
                        action = policy_dqn(state.unsqueeze(dim = 0)).squeeze().argmax()
                        # unsqueeze will add another dimension at the beginning here, leaving space for batching
                
                # Process for a new observed state, the reward for the action, whether the player dies, and extra debug info
                new_state, reward, terminated, _, info = env.step(action.item())
                # using .item() to get value inside tensors

                # accumulate reward into episode reward
                episode_reward += reward

                # convert new state and reward to tensors as well
                new_state = torch.tensor(new_state, dtype = torch.float, device = device)
                reward = torch.tensor(reward, dtype = torch.float, device = device)

                # if the agent is training,
                if is_training:
                    # append the action's effect into the experience replay
                    replay_memory.append((state, action, new_state, reward, terminated))

                    # increment counter for target/policy network sync
                    step_count += 1

                # update state to be new state after action
                state = new_state 

            # append reward count for this episode into variable for all episode reward counts
            rewards_per_episode.append(episode_reward) 

            # save model when new best reward is obtained
            if is_training:
                if episode_reward > best_reward:
                    log_message = f"{datetime.now().strftime(DATE_FORMAT)}: New best reward {episode_reward:0.1f} ({(episode_reward - best_reward)})"
                    print(log_message)
                    with open(self.LOG_FILE, 'a') as file:
                        file.write(log_message + '\n')

                    torch.save(policy_dqn.state_dict(), self.MODEL_FILE)
                    best_reward = episode_reward 

            # Update graph every x seconds
            current_time = datetime.now()
            if current_time - last_graph_update_time > timedelta(seconds = 10):
                self.save_graph(rewards_per_episode, epsilon_history)
                last_graph_update_time = current_time
   
            # after episode, update epsilon with decay multiplier & change epsilon to max between new eps and minimum for eps
            epsilon = max(epsilon * self.epsilon_decay, self.epsilon_min)
            # append this new epsilon to the variable for all epsilon values
            epsilon_history.append(epsilon)

            # check if enough data has been collected 
            if len(replay_memory) > self.mini_batch_size:
                # get a sample of the same size that benchmarks enough data being collected
                mini_batch = replay_memory.sample(self.mini_batch_size)
                # calls optimize function to 
                self.optimize(mini_batch, policy_dqn, target_dqn)

                # if the amount of actions taken is more than the sync rate between target/policy, 
                if step_count > self.network_sync_rate:
                    # totally sync them up by copying policy to target
                    target_dqn.load_state_dict(policy_dqn.state_dict())
                    # reset amount of actions taken
                    step_count = 0

    # saves graph of rewards & epsilon
    def save_graph(self, rewards_per_episode, epsilon_history):
        # Save plots
        fig = plt.figure(1)

        # Plot average rewards (Y) vs  episodes (x)
        mean_rewards = np.zeros(len(rewards_per_episode))
        for x in range(len(mean_rewards)):
            mean_rewards[x] = np.mean(rewards_per_episode[max(0, x - 99):(x + 1)])
        # plot on a 1 row x 2 col grid at cell 1
        plt.subplot(121)
        plt.ylabel('Mean Rewards')
        plt.plot(mean_rewards)

        # Plot epsilon decay (Y) vs episodes (X)
        # plot on a 1 row x 2 col grid at cell 2
        plt.subplot(122)
        plt.ylabel('Epsilon Decay')
        plt.plot(epsilon_history)

        plt.subplots_adjust(wspace = 1.0, hspace = 1.0)

        # Save plots
        fig.savefig(self.GRAPH_FILE)
        plt.close(fig)


    # calculates target and trains policy
    def optimize(self, mini_batch, policy_dqn, target_dqn):
        # Extract each into separate arrays
        states, actions, new_states, rewards, terminations = zip(*mini_batch)

        # Stack tensors to create batch tensors using first dimension
        # tensor([[1, 2, 3]])
        states = torch.stack(states)
        actions = torch.stack(actions)
        new_states = torch.stack(new_states)
        rewards = torch.stack(rewards)
        terminations = torch.tensor(terminations).float().to(device)

        # disable gradient calculation
        with torch.no_grad():
            # Calculate target q values (expected returns)
            # (1 - terminations) functions as a bool check, since 1 - true will zero out the rest beyond rewards
            target_q = rewards + (1 - terminations) * self.discount_factor_g * target_dqn(new_states).max(dim = 1)[0]
            '''
                target_dqn(new_states)  ===> tensor([[1,2,3],[4,5,6]])
                    .max(dim = 1)       ===> torch.return_types.max(values = tensor([3,6]), indices = tensor([3, 0, 0, 1]))
                        [0]             ===> tensor([3,6])
            '''
        
        # calculate q values from current policy
        current_q = policy_dqn(states).gather(dim = 1, index = actions.unsqueeze(dim = 1)).squeeze()
        '''
            policy_dqn(states)  ===> tensor([[1,2,3],[4,5,6]])
                actions.unsqueeze(dim = 1)
                .gather(dim = 1, actions.unsqueeze(dim = 1))    ===>    
                    .squeeze()                          ===>
        '''

        # Compute the loss for the whole minibatch
        loss = self.loss_fn(current_q, target_q)

        # Optimize the model
        self.optimizer.zero_grad()  # Clear gradients for derivation
        loss.backward()             # Back-propagation; computing gradients
        self.optimizer.step()       # Update network weights, biases

## MAIN FUNCTION
if __name__ == '__main__':
    parser = argparse.ArgumentParser(description = 'Train or test model.')
    parser.add_argument('hyperparameters', help = '')
    parser.add_argument('--train', help = 'Training mode', action = 'store_true')
    args = parser.parse_args()

    dq1 = Agent(hyperparameter_set=args.hyperparameters)

    if args.train:
        dq1.run(is_training = True)
    else:
        dq1.run(is_training = False, render = True)