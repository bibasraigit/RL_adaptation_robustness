# Continual Robustness & Adaptation in Deep Reinforcement Learning

**An experimental RL project investigating how trained agents respond to environment shifts, whether adaptation restores performance, and whether adaptation causes forgetting.**

**Stack:** Python · PyTorch · Gymnasium · Stable-Baselines3 · Jupyter / Google Colab

> **Project status — experimental baseline.** This repository contains algorithm experiments and a more focused PPO continual-adaptation study. The PPO results currently come from a **single training seed**, so they demonstrate the workflow and suggest hypotheses; they are **not statistically conclusive research findings**.

## Research questions

1. **Robustness:** How much does a policy trained in one environment degrade when dynamics or observations change?
2. **Adaptation:** Does further training in a changed environment restore performance?
3. **Forgetting:** After adapting to a new condition, does the agent retain its performance on earlier conditions?
4. **Generalization:** How does training with randomized dynamics compare with training only on nominal conditions?

## Main experiment: PPO on changing CartPole dynamics

The primary study uses **Proximal Policy Optimization (PPO)** with `CartPole-v1`, applying controlled changes without altering the observation dimension or action count.

| Condition | Gravity | Pole half-length | Observation noise (std.) |
| --- | ---: | ---: | ---: |
| Nominal | 9.8 | 0.50 | 0.00 |
| High gravity | 14.0 | 0.50 | 0.00 |
| Longer pole | 9.8 | 0.70 | 0.00 |
| Sensor noise | 9.8 | 0.50 | 0.05 |

The experiment follows these stages:

1. **Train a nominal PPO policy** and save the checkpoint.
2. **Freeze and evaluate it** in all four environments to measure zero-shot robustness.
3. **Sequentially fine-tune the same policy** under `high_gravity → sensor_noise → long_pole`, evaluating **all** environments after each stage.
4. **Train a separate domain-randomized PPO policy** for comparison, sampling gravity and pole length at environment resets.
5. **Export per-episode scores, summaries, model checkpoints, and experiment metadata**.

The main comparison distinguishes **frozen zero-shot performance**, **post-adaptation performance**, and **retention of earlier capabilities**. Domain randomization is a separate robustness baseline, **not itself a continual-learning algorithm**.

### Preliminary observations

The current single-seed notebook output suggests a mixed outcome rather than universal improvement:

| Evaluation condition | Frozen nominal PPO | Final sequentially adapted PPO |
| --- | ---: | ---: |
| Nominal | 498.0 | 500.0 |
| High gravity | 456.8 | 494.4 |
| Longer pole | 487.8 | 500.0 |
| Sensor noise | 393.6 | 378.0 |

*These are preliminary per-condition mean episode rewards from a saved notebook run, not means across independent training seeds. CartPole episodes are capped at 500 steps. Re-run the notebook and verify these values before treating this table as an authoritative result.*

**Key open question:** Why does the adapted policy perform worse under sensor noise despite performing better under some changed physical dynamics? The separately trained domain-randomization baseline also needs additional investigation: its nominal return was much lower in the initial experiment. Neither result should be hidden or treated as a settled conclusion.

### Evaluation design and current limitations

- **Evaluation:** deterministic actions on held-out episode seeds; reward and episode length recorded for every scenario at every adaptation stage.
- **Metrics:** mean episode return, episode variability, zero-shot robustness, adaptation gain, and backward forgetting.
- **Single-seed limitation:** the current notebook uses one training seed. Variation across evaluation episodes does **not** establish variation across trained policies.
- **Budget limitation:** sequential fine-tuning uses additional environment interactions. Comparing its final score with a frozen policy measures the effect of adaptation, **not equal-budget sample efficiency**.
- **Generalization limitation:** some shifted tasks are also adaptation tasks. New, unseen shifts should be held out when claiming out-of-distribution generalization.
- **Implementation limitation:** the current study uses Stable-Baselines3 PPO. It is not a from-scratch PPO implementation or a validated continual-learning algorithm.

## Repository guide

| File or directory | Purpose |
| --- | --- |
| [`PPO_Continual_Robustness_Adaptation.ipynb`](PPO_Continual_Robustness_Adaptation.ipynb) | Main PPO study: shifts, adaptation, evaluation, results |
| [`baseline.ipynb`](baseline.ipynb) | Initial RL baseline experiments |
| [`stage2_dqn_lunarlander_robustness.ipynb`](stage2_dqn_lunarlander_robustness.ipynb) | DQN / LunarLander robustness experiment |
| [`stage3_reinforce_lunarlander_robustness.ipynb`](stage3_reinforce_lunarlander_robustness.ipynb) | REINFORCE / LunarLander robustness experiment |
| [`stage4_a2c_pandareach_robotics_robustness.ipynb`](stage4_a2c_pandareach_robotics_robustness.ipynb) | A2C / PandaReach robotics experiment |
| [`ppo_continual_results/`](ppo_continual_results/) | PPO result exports and checkpoints |
| [`models/`](models/), [`results/`](results/), [`plots/`](plots/), [`videos/`](videos/) | Other saved experiment artifacts |

The algorithm notebooks are supporting experiments. **The PPO continual-adaptation notebook is the project's main study.**

## Run the PPO experiment

**Recommended:** Open [`PPO_Continual_Robustness_Adaptation.ipynb`](PPO_Continual_Robustness_Adaptation.ipynb) in Google Colab and run its cells in order. The notebook installs its dependencies and exports results.

For a local Jupyter environment, install the same packages used by the notebook:

```bash
python -m pip install 'gymnasium[classic-control]>=1.0,<2.0' 'stable-baselines3>=2.5,<3.0' pandas matplotlib jupyter
jupyter notebook PPO_Continual_Robustness_Adaptation.ipynb
```

In the notebook configuration cell:

- Set `QUICK_TEST = True` to check the code path quickly; **do not report quick-test scores as research results**.
- Keep `QUICK_TEST = False` for the current full experiment.
- After completion, inspect `ppo_continual_results/episodes.csv`, `summary.csv`, `metadata.json`, and saved PPO checkpoints.

Dependencies are currently specified as ranges in the notebook, **not locked versions**. A pinned environment and fully automated one-command runs are planned improvements.

## Next experiments

- [ ] Run **at least five independent training seeds** for each major method and report between-seed variation.
- [ ] Re-run comparisons at **matched training and interaction budgets**.
- [ ] Evaluate **unseen shift magnitudes**, including a held-out gravity value and several sensor-noise levels.
- [ ] Measure adaptation efficiency and forgetting after **every** adaptation stage.
- [ ] Investigate poor sensor-noise retention and domain-randomization underperformance.
- [ ] Add a continual-learning retention baseline such as **fresh on-policy multi-environment rehearsal** and compare against sequential fine-tuning.
- [ ] Factor reusable experiment code into importable modules with tests and an environment lockfile.

## References

- [Stable-Baselines3: PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [Gymnasium: CartPole](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [Hugging Face Deep RL Course](https://huggingface.co/learn/deep-rl-course/unit1/introduction)

---

**Interpretation policy:** The goal is to report what the experiments show—including failures—not to claim that adaptation always improves robustness. Stronger conclusions will require independent seeds, consistent evaluation, and controlled compute budgets.
