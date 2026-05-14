import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

import gym_super_mario_bros

from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT
import torch
import pickle



torch.backends.cudnn.benchmark = True
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
print("Using device:", device)

# --------------------------------------------------
# Environment
# --------------------------------------------------
MAX_STEPS = 5000
env = gym_super_mario_bros.make('SuperMarioBros-v0')
env = JoypadSpace(env, SIMPLE_MOVEMENT)

n_actions = env.action_space.n


# --------------------------------------------------
# Small Neural Network
# --------------------------------------------------

class MarioNet(nn.Module):
    def __init__(self, input_size, output_size):
        super().__init__()

        self.network = nn.Sequential(
            nn.Linear(input_size, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, output_size),
            nn.Softmax(dim=-1)
        )

    def forward(self, x):
        return self.network(x)


model = MarioNet(6, n_actions).to(device)
optimizer = optim.Adam(model.parameters(), lr=0.001)
device = torch.device("cuda")
model.to(device)

# --------------------------------------------------
# Extract Memory Features
# --------------------------------------------------

# The info dictionary contains useful game memory data.
# We use a few important values as neural network inputs.


def get_features(info):

    mario_x = info.get('x_pos', 0)
    mario_y = info.get('y_pos', 0)

    score = info.get('score', 0)
    coins = info.get('coins', 0)
    time_left = info.get('time', 0)

    world = info.get('world', 1)

    features = np.array([
        mario_x / 5000,
        mario_y / 255,
        score / 10000,
        coins / 100,
        time_left / 400,
        world / 8
    ], dtype=np.float32)

    return torch.tensor(features, device=device)


# --------------------------------------------------
# Training
# --------------------------------------------------

EPISODES = 10
GAMMA = 0.99

best_reward = -float('inf')

for episode in range(EPISODES):
    step_count=0
    episode_actions = []
    state = env.reset()
    if isinstance(state, tuple):
        state = state[0]

    done = False

    rewards = []
    log_probs = []

    total_reward = 0
    prev_x = 0

    while not done:

        info = env.unwrapped._get_info()
        features = get_features(info)

        probs = model(features)
        dist = torch.distributions.Categorical(probs)

        action = dist.sample()

        # -----------------------------
        # Frame skipping (speed boost)
        # -----------------------------
        skip_reward = 0
        skip_done = False

        for _ in range(4):
            next_state, reward, done, info = env.step(action.item())
            skip_reward += reward

            x_pos = info.get('x_pos', 0)
            skip_reward += (x_pos - prev_x) * 2.0
            prev_x = x_pos

            if done:
                skip_done = True
                break

        reward = skip_reward
        done = skip_done

        # penalty for dying
        if done:
            reward -= 50

        if episode % 2 == 0:
            env.render()
        if x_pos <= prev_x:
            reward -= 1


        log_probs.append(dist.log_prob(action))
        episode_actions.append(action.item())
        rewards.append(reward)

        total_reward += reward
        state = next_state
        
        stagnation = 0

        if x_pos <= prev_x:
            stagnation += 1
        else:
            stagnation = 0

        if stagnation > 100:
            done = True
        
        step_count += 1

        if step_count >= MAX_STEPS:
            done = True
    # -----------------------------
    # Discounted rewards
    # -----------------------------

    discounted_rewards = []
    cumulative = 0

    for r in reversed(rewards):
        cumulative = r + GAMMA * cumulative
        discounted_rewards.insert(0, cumulative)

    discounted_rewards = torch.tensor(discounted_rewards, device=device)

    discounted_rewards = (
        discounted_rewards - discounted_rewards.mean()
    ) / (discounted_rewards.std() + 1e-9)

    loss = []
    for log_prob, reward in zip(log_probs, discounted_rewards):
        loss.append(-log_prob * reward)

    loss = torch.stack(loss).sum()

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    # -----------------------------
    # Logging
    # -----------------------------

    print(f"Episode {episode+1}/{EPISODES} | Reward: {total_reward:.2f}")

    # -----------------------------
    # Save best model
    # -----------------------------

    if total_reward > best_reward:
        best_reward = total_reward
        torch.save(model.state_dict(), "best_mario_model.pth")
        print("Saved new best model!")
        with open("best_run.pkl", "wb") as f:
            pickle.dump(episode_actions, f)


env.close()
