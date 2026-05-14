import pickle
import gym_super_mario_bros

from nes_py.wrappers import JoypadSpace
from gym_super_mario_bros.actions import SIMPLE_MOVEMENT

env = gym_super_mario_bros.make("SuperMarioBros-v0")
env = JoypadSpace(env, SIMPLE_MOVEMENT)

with open("best_run.pkl", "rb") as f:
    actions = pickle.load(f)

state = env.reset()

if isinstance(state, tuple):
    state = state[0]

done = False

for action in actions:

    state, reward, done, info = env.step(action)

    env.render()

    if done:
        break

env.close()