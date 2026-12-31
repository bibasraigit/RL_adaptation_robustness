# Continual Robustness & Adaptation in Reinforcement Learning

**Research question:** *When an RL agent encounters changed dynamics or noisy observations, can it adapt without losing capabilities it previously learned?*

This repository is an **experimental study**, not a demonstration of state-of-the-art continual learning. Its primary, controlled benchmark uses **PPO on CartPole-v1** to measure **zero-shot robustness, adaptation, and forgetting**. Earlier DQN, REINFORCE, and A2C notebooks show exploratory work in other environments; they are **not a fair cross-algorithm benchmark** and should not be interpreted as such.

**Status (December 2026):** Core notebooks, analysis code and validators are prepared and tested at the *code/structure* level. The original single-seed PPO observations are preliminary. **Five-seed replication, independent results analysis, and rehearsal-training evidence are not verified until the notebooks have been run on real environments.** No synthetic test scores are reported as research findings.

## One study, four questions

| Question | What is measured | Method |
|---|---|---|
| Does a policy generalize without retraining? | Zero-shot reward under shifts | Nominal PPO **frozen** |
| Can adaptation restore performance? | Reward change before/after each shift | PPO **sequential fine-tuning** |
| Does adapting forget old capabilities? | Signed forgetting at every later stage | Evaluate **all earlier** conditions after each adaptation |
| Can we protect retention? | Earlier-task return vs new-task return | Matched-budget **fresh on-policy rehearsal** vs fine-tuning |

**Additional baseline:** PPO trained with randomized CartPole gravity and pole length, evaluated without adaptation. Domain randomization is a robustness baseline, not itself a continual-learning algorithm.

## Controlled environment changes

All conditions use Gymnasium `CartPole-v1` (same 4-dimensional observation and 2-action interface):

| Condition | Gravity | Pole half-length | Observation-noise SD | Use |
|---|---:|---:|---:|---|
| Nominal | 9.8 | 0.50 | 0.00 | Initial training / evaluation |
| High gravity | 14.0 | 0.50 | 0.00 | Adaptation / evaluation |
| Sensor noise | 9.8 | 0.50 | 0.05 | Adaptation / evaluation |
| Longer pole | 9.8 | 0.70 | 0.00 | Adaptation / evaluation |
| Held-out gravity | 11.5 | 0.50 | 0.00 | Rehearsal-study evaluation only |
| Held-out noise | 9.8 | 0.50 | 0.10 | Rehearsal-study evaluation only |

Fixed adaptation order: **high gravity → sensor noise → longer pole**. Observation noise changes the policy's sensor input, not the simulator's underlying dynamics.

## Study design and reproducibility

**The main pipeline is linear:**

1. **Step 2 · Train and evaluate** — [`PPO_Continual_Robustness_MultiSeed.ipynb`](PPO_Continual_Robustness_MultiSeed.ipynb): 5 independent training seeds, nominal PPO checkpoints, frozen and adapted evaluations, domain-randomized baseline, saved raw episode scores.
2. **Step 3 · Analyze** — [`PPO_Step3_Result_Analysis.ipynb`](PPO_Step3_Result_Analysis.ipynb): input-data audit; per-seed aggregation; across-seed confidence intervals; adaptation and forgetting plots; findings draft linked to the input-data hashes.
3. **Step 4 · Compare methods** — [`PPO_Step4_OnPolicy_Rehearsal.ipynb`](PPO_Step4_OnPolicy_Rehearsal.ipynb): starts from the exact saved nominal PPO checkpoints, compares fine-tuning against **fresh on-policy rollouts** drawn from current and previously seen environments, checks realized adaptation budgets, and evaluates held-out shifts.

**Do not treat steps as validated research results until their complete outputs exist and pass the validators.** For reproducible commands, dataset transfer and artifact locations, follow [`REPRODUCE.md`](REPRODUCE.md); for hypotheses, metrics, leakage controls and limitations, read [`EXPERIMENT_PROTOCOL.md`](EXPERIMENT_PROTOCOL.md).

## Current measured evidence — preliminary, single seed

The earlier exploratory notebook [`PPO_Continual_Robustness_Adaptation.ipynb`](PPO_Continual_Robustness_Adaptation.ipynb) reported these **single-run**, episode-averaged scores:

| Condition | Frozen PPO | Final sequential PPO |
|---|---:|---:|
| Nominal | 498.0 | 500.0 |
| High gravity | 456.8 | 494.4 |
| Longer pole | 487.8 | 500.0 |
| Sensor noise | 393.6 | 378.0 |

**Interpretation:** Some physics shifts improved after fine-tuning, but sensor-noise performance worsened. This does **not** establish a general adaptation benefit or catastrophic forgetting: these figures are from one training seed, returns are capped at 500, and sequential fine-tuning uses extra interactions. The figures must be reproduced and checked before being treated as independently verified results.

### Evidence standard for any final finding

- **Statistical unit:** independent trained policy (5 seeds), *not* evaluation episodes.
- **Evaluation:** common held-out episode seeds, deterministic policy actions, consistent measurement at every stage.
- **Budget:** nominal and randomized policies have matched requested training budgets; Step 4 methods must also match **realized** training interactions per stage.
- **Robustness:** compare condition-specific performance, including negative effects; no cherry-picking.
- **Limits:** fixed task family and adaptation order, small seed count, reward ceiling, exploratory CIs.

A successful implementation or passing unit test is **not** evidence that an experiment or hypothesis succeeded.

## Repository map

| Location | Role |
|---|---|
| `PPO_Continual_Robustness_Adaptation.ipynb` | Original single-seed exploratory PPO study |
| `PPO_Continual_Robustness_MultiSeed.ipynb` | Main training and evaluation study (Step 2) |
| `PPO_Step3_Result_Analysis.ipynb` | Independent results analysis (Step 3) |
| `PPO_Step4_OnPolicy_Rehearsal.ipynb` | Matched-budget retention experiment (Step 4) |
| `EXPERIMENT_PROTOCOL.md` / `REPRODUCE.md` | Study specification / exact instructions |
| `scripts/`, `tests/`, `.github/workflows/checks.yml` | Validators, result-status audit, CI smoke checks |
| `ppo_multiseed_results/` | Produced by full Step 2 run; includes CSVs and checkpoints |
| `ppo_rehearsal_results/` | Produced by full Step 4 run |
| `baseline.ipynb`, `stage2_*`, `stage3_*`, `stage4_*` | Earlier DQN / REINFORCE / A2C explorations; not main controlled comparison |
| `models/`, `results/`, `plots/`, `videos/` | Legacy experimental artifacts, preserved unchanged |

## Start here

Use Google Colab for the training notebooks. To check the code package locally without running RL training:

```bash
python scripts/check_notebooks.py
python -m unittest discover -s tests -v
python scripts/project_status.py
```

When the full artifacts have been generated:

```bash
python scripts/validate_results.py ppo_multiseed_results
python scripts/validate_rehearsal.py ppo_rehearsal_results
python scripts/project_status.py --require-experiments
```

The last command fails **by design** if required experimental evidence is missing. Dependency versions used for a completed run are recorded in its `pip_freeze.txt` file; `requirements.txt` supplies compatible installation ranges, not a frozen environment.

### References

- [Stable-Baselines3 PPO](https://stable-baselines3.readthedocs.io/en/master/modules/ppo.html)
- [Gymnasium CartPole-v1](https://gymnasium.farama.org/environments/classic_control/cart_pole/)
- [Hugging Face Deep RL course](https://huggingface.co/learn/deep-rl-course/unit1/introduction)

**Scope statement:** This is a controlled learning/research portfolio project about robustness and continual adaptation in a CartPole task family. All claims should follow the recorded data, including unsuccessful adaptations.
