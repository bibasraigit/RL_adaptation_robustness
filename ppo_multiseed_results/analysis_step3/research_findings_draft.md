# PPO Continual Robustness — Analysis Report

## Experimental protocol
- Independent training seeds: [11, 22, 33, 44, 55]
- Evaluation episodes per checkpoint/scenario/seed: 20
- Sequential adaptation order: high_gravity → sensor_noise → long_pole
- Performance unit: CartPole-v1 episode reward (capped at 500).
- Intervals: 95% Student-t intervals calculated **across training seeds**.

## Incremental adaptation gains
- **high_gravity**: -24.7 reward points (95% CI -319.8 to +270.5; n=5 training seeds)
- **sensor_noise**: +116.9 reward points (95% CI -8.5 to +242.2; n=5 training seeds)
- **long_pole**: -24.8 reward points (95% CI -144.6 to +94.9; n=5 training seeds)

## Final-stage retention relative to first learned checkpoint
- **nominal** backward transfer: +20.9 reward points (95% CI +1.7 to +40.1; n=5 training seeds)
- **high_gravity** backward transfer: +102.2 reward points (95% CI -169.1 to +373.5; n=5 training seeds)
- **sensor_noise** backward transfer: +10.7 reward points (95% CI -142.6 to +164.1; n=5 training seeds)

## Domain-randomized PPO compared to frozen nominal PPO
- **nominal**: +57.2 reward points (95% CI -54.7 to +169.0; n=5 training seeds)
- **high_gravity**: +90.2 reward points (95% CI -71.2 to +251.5; n=5 training seeds)
- **long_pole**: +65.1 reward points (95% CI -66.7 to +197.0; n=5 training seeds)
- **sensor_noise**: +94.8 reward points (95% CI -68.9 to +258.6; n=5 training seeds)

## Limitations
- One CartPole task family; not evidence of generalization to other RL environments.
- Fixed adaptation order; results may be sensitive to order.
- Sequential adaptation receives extra environment steps, unlike frozen policy.
- Domain randomization modifies physics, not sensor noise.
- Capped rewards may obscure differences among strong policies.
- Small number of seeds and exploratory multiple comparisons.
- No rehearsal baseline or matched-compute continual alternative in this experiment.

## Reproduction
- Generate input using `PPO_Continual_Robustness_MultiSeed.ipynb`.
- Reproduce calculations with `PPO_Step3_Result_Analysis.ipynb`.
- Inspect `performance_summary.csv`, `adaptation_summary.csv`, and `forgetting_summary.csv`.

## Interpretation notes (fill after examining figures)
- Which adaptation gains are consistent across seeds?
- Which previously learned conditions lose reward after subsequent adaptation?
- Does domain randomization help the expected physics shifts without excessive nominal performance loss?
- Are effects near the reward ceiling or dominated by one seed?
