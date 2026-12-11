# Vision-to-Action Navigation Without Explicit Distance Modeling
**Honours Project III — Dhruv Bansal (2023102048)**

A robot learns to reach a goal and avoid obstacles using **only its camera**: no depth sensor, no LiDAR, no GPS, and no obstacle positions. Every decision is made from raw 64×64 RGB images using reinforcement learning (RL).

📄 **Full report:** [`report/Honours_Project_III_Report.pdf`](report/)

---

## Background (previous semester)
Last semester a **DQN** agent with a simple 3-layer **CNN** learned to navigate a 10 m × 10 m arena with 5 **static** obstacles from camera images alone. That report listed three open directions, which became this semester's objectives.

## Objectives this semester
| # | Objective | What I did |
|---|---|---|
| 1 | Improve on DQN with modern RL methods | Implemented **PPO** and **SAC** with continuous steering, and compared them against a strengthened DQN (Double DQN, 3-step returns, image augmentation) |
| 2 | Replace the CNN with recent computer-vision models | Implemented a **Vision Transformer (ViT)** and **ConvNeXt** encoder and compared them with the original CNN |
| 3 | Test with static **and** moving obstacles | Built a second arena with 3 **moving obstacles** and used frame stacking (last 3 frames) so the agent can perceive motion |

All algorithms and encoders are implemented from scratch in PyTorch.

---

## The environment
| Top-down view | What the agent sees |
|---|---|
| ![arenas](figs/arenas.png) | ![camera](figs/camera_frames.png) |

- Same arena layout as last semester: 5 static obstacles, goal at (8, 8), start near (2, 2).
- **Dynamic mode:** 3 extra orange obstacles move and bounce around randomly.
- **Input:** 3 stacked first-person RGB frames (9×64×64). The distance to the goal is used **only** to compute the reward, never as an input to the agent.
- **Reward:** +2 per metre of progress toward the goal, +20 for reaching it, −10 for a collision (episode ends), −0.05 per step.

## Models
![architectures](figs/architectures.png)

---

## Results
All results use 100k training steps, followed by evaluation on 200 test episodes.

### Objective 1 & 3: DQN vs PPO vs SAC, static vs moving obstacles
| Agent | Success (static) | Success (moving obstacles) | Collisions (moving) |
|---|---|---|---|
| DQN (improved) | **93%** | **37%** | 42% |
| SAC | 91% (0 collisions) | 26.5% | **33%** |
| PPO | 50% | 26.5% | 70% |

![learning curves](figs/algo_success.png)
![trajectories](figs/trajectories.png)

### Objective 2: CNN vs ViT vs ConvNeXt (PPO, moving obstacles)
| Encoder | Parameters | Success | Speed (ms/frame) |
|---|---|---|---|
| Nature-CNN | 351k | **26.5%** | **0.34** |
| ViT | 236k | 0.5% | 0.87 |
| ConvNeXt | 756k | 0% | 0.97 |

![attention](figs/attention_saliency.png)

### Key findings
1. **SAC** was the safest agent (zero collisions with static obstacles, shortest paths). **PPO** drove the smoothest but learns slowly. The **improved DQN** remained a strong baseline.
2. **Modern encoders did not help at this data scale.** Trained from scratch on 100k samples, ViT and ConvNeXt learned to avoid crashing but not to reach the goal; the simple CNN's built-in bias toward local image features makes it learn faster.
3. **Moving obstacles are much harder:** success dropped 2–3.5×. Agents trained on static obstacles did *better* among moving obstacles than agents trained with them, which suggests a curriculum (static first, then moving) as the best next step.

---

## Code
| File | Purpose |
|---|---|
| `nav_env.py` | Arena simulator: first-person camera renderer, static and moving obstacles, reward |
| `encoders.py` | Nature-CNN, Vision Transformer, ConvNeXt |
| `train.py` | DQN, PPO and SAC training and evaluation |
| `posteval.py` | 200-episode evaluation, collision-type breakdown, cross-arena tests |
| `plots.py`, `interp.py`, `fig_env.py`, `fig_arch.py` | All figures in the report |
| `jobs.txt`, `run_queue.sh` | The 8 experiments in the report |
| `results/` | Raw training logs and evaluation results (JSON) |
| `figs/` | All figures |
| `report/` | Report PDF and LaTeX source |

## How to run
```bash
pip install -r requirements.txt

# train one agent (≈5–20 min on a CPU)
python train.py --algo ppo --enc cnn --mode dynamic --steps 100000
python train.py --algo sac --enc cnn --mode static  --steps 100000 --utd 1

# reproduce all experiments, then evaluation and figures
./run_queue.sh
python posteval.py && python plots.py && python interp.py
```
Options: `--algo {dqn,ppo,sac}`, `--enc {cnn,vit,convnext}`, `--mode {static,dynamic}`.

## Limitations
Each configuration was trained once (one random seed) for 100k steps on a CPU, so the results show trends rather than final rankings. The encoder comparison used PPO only.
