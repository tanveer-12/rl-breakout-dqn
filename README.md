# DQN Plays Breakout - And It's Actually Scary Good

A Deep Q-Network agent trained from scratch on Atari Breakout using PyTorch and Gymnasium.
No hand-crafted rules. No hints. Just pixels in, actions out - and a peak score of **415 points**.

---

## Result

<p align="center">
  <img src="videos/TESTVIDEO.gif" width="400"/><br/>
  <strong>Test Video</strong>
</p>

<p align="center">
  <img src="learning_curve.png"/>
</p>


## How Does It Actually Work?

### The Big Idea

The agent never sees the game logic. It only sees raw pixel frames - just like you would if you sat down in front of an Atari console with no manual. It learns entirely through trial and error: take an action, see what score you get, slowly figure out which actions are good in which situations.

That process is **Reinforcement Learning**, and the specific algorithm here is **Deep Q-Learning (DQN)**.

### From Pixels to Decisions

Raw Atari frames are 210×160 RGB images - way too large and noisy to learn from directly. Before any learning happens, each frame goes through a preprocessing pipeline:

| Step | What happens |
|------|-------------|
| Grayscale | Color is irrelevant - strip it |
| Resize | Shrink to 84×84 pixels |
| Frame stack | Stack the last **4 frames** together |
| Max pooling | Take the max of the last 2 raw frames to remove flicker |

Stacking 4 frames is the key trick that gives the agent a sense of **motion** - a single frame can't tell you which direction the ball is moving, but 4 frames in a row can.

### The Neural Network

The input (4×84×84) flows through a standard DeepMind CNN:

```
Input: 4 × 84 × 84 (4 stacked grayscale frames)
  → Conv2d(4 → 32,  kernel=8, stride=4)  + ReLU
  → Conv2d(32 → 64, kernel=4, stride=2)  + ReLU
  → Conv2d(64 → 64, kernel=3, stride=1)  + ReLU
  → Flatten → 3136 features
  → Linear(3136 → 512)                   + ReLU
  → Linear(512 → 4)   ← one Q-value per action
```

The 4 output values are **Q-values** - the network's estimate of "how much total future reward will I get if I take this action right now?" The agent just picks the action with the highest Q-value.

### The 4 Tricks That Make It Work

#### 1. Experience Replay
Instead of learning from each frame immediately (which would be very noisy), every transition `(state, action, reward, next_state, done)` is stored in a **replay buffer** of up to 1,000,000 experiences. During training, a random batch of 32 is sampled. This breaks the correlation between consecutive frames and makes training much more stable.

#### 2. Target Network
There are actually **two copies** of the network: the online Q-network (being trained) and a frozen target network. The target network is only synced every **10,000 steps**. Without this, you'd be chasing a moving target - literally - and training would diverge.

#### 3. Double DQN
Classic DQN tends to overestimate Q-values. Double DQN fixes this by splitting the job:
- The **online network** picks *which action* looks best
- The **target network** evaluates *how good* that action actually is

This small change dramatically reduces overestimation bias.

#### 4. Reward Clipping
Every reward is clipped to `{-1, 0, +1}` using `sign(reward)`. This normalizes rewards across different Atari games and prevents large rewards from causing exploding gradients.

---

## Hyperparameters

| Parameter | Value | Why |
|-----------|-------|-----|
| Learning rate | `2.5e-4` | Standard for RMSprop on Atari |
| Optimizer | RMSprop | Original DQN paper choice |
| Discount factor γ | `0.99` | Agent cares about long-term rewards |
| Replay buffer size | `1,000,000` | Large buffer for diverse sampling |
| Batch size | `32` | Balance between speed and stability |
| Learn every N steps | `4` | Don't learn every step - too noisy |
| Warm-up steps | `50,000` | Fill buffer before training starts |
| Target net sync | `10,000 steps` | Stable target for Q-value estimation |
| Epsilon start | `1.0` | Pure exploration at the start |
| Epsilon end | `0.1` | Keep some exploration forever |
| Epsilon decay | `5,000 episodes` | Gradual shift from explore → exploit |
| Gradient clipping | `10.0` | Prevents exploding gradients |
| Frame stack | `4` | Captures motion information |
| Frame size | `84 × 84` | DeepMind standard |
| Training episodes | `10,000` | Max budget |
| Max steps per episode | `4,000,000` | Safety cap |
| Test epsilon | `0.01` | Nearly greedy, tiny random exploration |

---

## Why Did It Score 415?

A few things came together:

- **Tunnel strategy**: At high skill levels, the agent learns to aim the ball at the corners and drill a tunnel through one side of the brick wall. Once the ball gets behind the bricks and bounces off the ceiling, it destroys bricks automatically without the agent needing to do anything - maximum reward for minimal effort. This is an emergent strategy the agent discovered on its own.
- **Long-horizon planning**: γ=0.99 means the agent values rewards 100 steps in the future almost as much as immediate rewards, encouraging it to set up multi-brick combos.
- **Stable training**: Double DQN + target network + replay buffer kept training from collapsing, letting the agent accumulate millions of steps of experience.

Human-level performance on Breakout is roughly 30 points. The agent hits 415. Let that sink in.

---

## Project Structure

```
rl-breakout-dqn/
├── main.py              # Entry point - train or test
├── agent_dqn.py         # DQN agent: training loop, epsilon schedule, Double DQN
├── dqn_model.py         # CNN architecture
├── atari_wrapper.py     # DeepMind-style preprocessing wrappers
├── environment.py       # Environment setup helper
├── test.py              # Evaluation loop with optional video recording
├── argument.py          # Argument parser hook
├── trained_model.pth    # Saved model weights
├── rewards.npy          # Per-episode reward history
├── learning_curve.png   # Training progress plot
└── videos/              # Recorded test episodes
```

---

## Setup

```bash
# Core dependencies
pip install torch torchvision
pip install opencv-python-headless gymnasium[atari] autorom[accept-rom-license]

# Atari wrappers
pip install -U "ray[rllib]"

# Video recording
conda install -c conda-forge moviepy ffmpeg tqdm
```

---

## Usage

**Train from scratch:**
```bash
python main.py --train_dqn
```

**Test the trained model:**
```bash
python main.py --test_dqn
```

**Test and record videos:**
```bash
python main.py --test_dqn --record_video
```

Videos are saved to `./videos/`. The trained model is loaded from `trained_model.pth`.

---

## Results

| Metric | Value |
|--------|-------|
| Peak episode score | **415** |
| Human-level baseline | ~30 |
| Training environment | `BreakoutNoFrameskip-v4` |
| Framework | PyTorch + Gymnasium |

---

## References

- [Playing Atari with Deep Reinforcement Learning - Mnih et al., DeepMind (2013)](https://arxiv.org/abs/1312.5602)
- [Human-level control through deep reinforcement learning - Nature (2015)](https://storage.googleapis.com/deepmind-data/assets/papers/DeepMindNature14236Paper.pdf)
- [Deep Reinforcement Learning with Double Q-learning - van Hasselt et al. (2015)](https://arxiv.org/abs/1509.06461)
