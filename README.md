# What Is the Price of Delay in Reinforcement Learning? Paying Only for the Memory That Remains

Code and raw results for the anonymous submission. The repository contains the simulations, the numerical checks of the lemmas, and the scripts that produce all figures and result tables.

## Setup

Python 3.13 was used. No GPU is needed.

```bash
pip install -r requirements.txt
```

## Reproduce the figures and tables from the stored results (about one minute)

```bash
bash reproduce_figures.sh        # writes to figures/
```

| Output | Paper |
|---|---|
| `fig_teaser.pdf` (panel b), `fig_curves.pdf`, `fig_analysis.pdf`, `fig_more.pdf` | Figures 1, 2, 3, 6 |
| `fig.pdf` | Figure 5 |
| `table_main.tex` | Table 2 |
| `appendix_tables.tex` | Tables 9 to 14 |
| `size_table.tex` | Table 15 |
| `summary.txt` | values for Tables 16 and 17, Figures 1(b) and 3(a) |
| `fastmem_tables.txt` | Tables 8, 18, 19, 20, 21 |
| `openmem_tables.txt` | Tables 22, 23 |

## Rerun the experiments

`bash run_experiments.sh` writes to `new_results/` and does not change `results/`. The scripts use 4 processes. All experiments together take several hours on 4 CPU cores; the separation experiments take a few minutes.

| Script in `experiments/` | Content |
|---|---|
| `separation.py`, `separation_adaptive.py` | separation instance (Theorem 5.4), varying delay and varying number of episodes |
| `random_mdp.py` | random MDPs with uniform forgetting |
| `tracking.py` | remote tracking |
| `certificate.py` | accuracy of the certificate |
| `ablation.py` | sweeps over delay, forgetting rate, certificate radius, bonus constants |
| `curves.py` | cumulative regret curves, UCBVI-Delayed, first-moment certificate |
| `longrun.py` | up to 10^10 episodes, other numbers of states and actions |
| `fastmem.py`, `fastmem_time.py` | FastMem for D=10 and for delays up to 80, time per policy update |
| `fastmem_adaptive.py` | FastMem that chooses m from data (doubling rule, Appendix G.5) |
| `openmem.py` | OpenMem on the three main tasks, for other m, for H=100, and on the task with persistent disturbances |
| `openmem_auto.py` | OpenMem without prior knowledge (Algorithm 4): m is chosen from data, with AdaMem as fallback |
| `vehicle.py` | larger task: remote driving with S=810, slow and fast stabilizer (Appendix J.7) |

Method names in the code: `union` = MVP-Delayed, `ada2` or `adapt2` = AdaMem, `ada1` or `adapt` = AdaMem with the first moment, `trunc` = TruncMem, `ucbvi` = UCBVI-Delayed. In `first_*.json`, `ada2` denotes the first-moment variant, because these runs use a modified copy of `tracking.py`.

## Numerical checks of the lemmas

```bash
bash run_checks.sh
```

| Script in `checks/` | Content |
|---|---|
| `check_lower_bound_certificate.py` | lower-bound instance, comparison lemma, certificate lemma, monotone bonus |
| `check_noise_forgetting.py` | span, late actions and sum of variances under noise forgetting |
| `check_kl.py` | divergence of the two priors (Lemma D.3) |
| `check_coupling.py` | properties of the coupling distance (Lemma B.1, Example B.2) |
| `check_random_mdp.py`, `check_tracking.py` | implementation checks for the two main environments |
| `check_fastmem.py` | every step of the regret proof of FastMem (Appendix G) |
| `check_openmem.py` | near-optimality of action sequences, optimism, on-policy decomposition and planner of OpenMem (Appendix H) |
| `check_unknown_memory.py` | optimism of OpenMem without prior knowledge, in MDPs that need not forget (Lemma H.8, Appendix H.5) |
| `check_hardness.py` | value and forgetting rate of the 3-SAT instance (Theorem 5.7, Lemma I.1) |

## Results

`results/` contains the raw regret of every run, with one entry for each combination of episodes, method, reward gap and seed. `results/pilot/` contains the pilot run with 10 other seeds that was used to fix the design of the random MDP experiment. It is not used in the paper's figures or tables.
