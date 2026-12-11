# Vision-to-Action Navigation Without Explicit Distance Modeling (Honours Project III)

DQN vs PPO vs SAC, Nature-CNN vs ViT vs ConvNeXt, static vs moving obstacles.
The policy sees only stacked 64x64 RGB first-person camera frames (no depth, range, GPS or obstacle state).

## Files
| File | Purpose |
|---|---|
| `nav_env.py` | Vectorised ray-casting arena (static / dynamic), first-person renderer, reward |
| `encoders.py` | Nature-CNN, Vision Transformer, ConvNeXt encoders |
| `train.py` | DQN (Double, 3-step, DrQ aug), PPO (GAE, clipped), SAC (twin-Q, auto-alpha, DrQ aug); training + evaluation |
| `run_queue.sh`, `jobs.txt` | The 8 runs used in the report (100k steps each, 2 in parallel) |
| `posteval.py` | 200-episode evaluation, collision-type breakdown, cross-arena evaluation, encoder latency |
| `plots.py`, `interp.py`, `fig_env.py`, `fig_arch.py` | All report figures |

## Reproduce
```bash
pip install -r requirements.txt
python train.py --algo ppo --enc cnn --mode dynamic --steps 100000            # one run
python train.py --algo sac --enc cnn --mode static --steps 100000 --utd 1     # off-policy runs use --utd 1
./run_queue.sh                                                                # all 10 runs
python posteval.py && python plots.py && python interp.py
```
Results are written to `results/<algo>_<enc>_<mode>_s0.json`, models to `models/`.

## Repository layout
- `results/` – training logs and evaluation results (JSON) used for the report
- `figs/` – all figures in the report
- `report/` – LaTeX source (`report.tex`) and compiled PDF
- `models/` – created when you train (not tracked in git)

## Main results (deterministic eval, 200 episodes, 100k training steps)
| Agent (Nature-CNN) | Static | Moving obstacles |
|---|---|---|
| DQN (Double, 3-step, DrQ aug) | 93% | 37% |
| SAC | 91% | 26.5% |
| PPO | 50% | 26.5% |

Encoders (PPO, moving obstacles): Nature-CNN 26.5%, ViT 0.5%, ConvNeXt 0%.
