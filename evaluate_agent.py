import torch
import numpy as np
import gymnasium as gym
import matplotlib.pyplot as plt
from gymnasium.wrappers import AtariPreprocessing, FrameStack

# Import your agent
from agent_dqn import Agent_DQN

device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# --- Environment setup ---
env = gym.make("BreakoutNoFrameskip-v4", render_mode=None)
env = AtariPreprocessing(env, grayscale_obs=True, scale_obs=True, frame_skip=4)
env = FrameStack(env, num_stack=4)

# --- Dummy args to load model ---
class Args:
    test_dqn = True

args = Args()

# --- Initialize agent ---
agent = Agent_DQN(env, args)

# --- Evaluation ---
num_episodes = 1000
rewards = []

print(f"Evaluating {num_episodes} episodes ...")

for episode in range(num_episodes):
    state, _ = env.reset()
    done = False
    episode_reward = 0

    while not done:
        # --- Gymnasium LazyFrames fix ---
        if isinstance(state, tuple):
            state = state[0]  # unwrap tuple if needed

        # --- Select action ---
        action = agent.make_action(state, test=True)
        state, reward, terminated, truncated, _ = env.step(action)
        done = terminated or truncated
        episode_reward += reward

    rewards.append(episode_reward)
    print(f"Episode {episode+1}/{num_episodes} | Reward: {episode_reward}")

# --- Save rewards ---
np.save("rewards.npy", np.array(rewards))
print("✅ Evaluation complete — rewards.npy saved.")

# --- Plot learning curve ---
window = 30
if len(rewards) >= window:
    moving_avg = np.convolve(rewards, np.ones(window)/window, mode='valid')
else:
    moving_avg = rewards

plt.figure(figsize=(8,5))
plt.plot(range(len(moving_avg)), moving_avg, label=f'Average Reward (window={window})')
plt.xlabel("Episode")
plt.ylabel("Average Reward (last 30 episodes)")
plt.title("DQN Evaluation Curve — Breakout")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.savefig("learning_curve.png")
print("Saved learning_curve.png")

env.close()
