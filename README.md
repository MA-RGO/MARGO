# MARGO

**Meta-Learning for Queue-Aware Task Offloading in Vehicular Edge Computing**

Erfan Mohammadpour · Niki Mahdian · Athena Abdi

A faster remote processor does not always finish an application sooner. Its link may already be busy, or sending one subtask there may delay another branch of the graph. MARGO studies these decisions for a vehicle that can use its own processor, an edge server and a nearby helper vehicle.

The method learns an initial policy across workloads. On a target workload, it adapts one shared policy while retaining the best schedule found for each application graph. Graph features describe the dependencies. Resource clocks tell the decoder how earlier placements have changed the queues.

[Read the paper](paper/MARGO_LNCS.pdf) · [Full manuscript and appendix](paper/MARGO_Full.pdf) · [LaTeX source](paper/lncs) · [Result tables](results/paper) · [Reproduction status](docs/REPRODUCIBILITY.md)

## What is available

This repository brings together the paper, its reported summary results and the recovered local implementation of the queue, channel, energy and policy components. The source snapshot includes experimental adaptation variants. Its correspondence to the final CRANE training run has yet to be established. The final training launcher, verified checkpoint and complete raw evaluation logs remain missing from this release.

The numbers below are transcribed from the manuscript. Updating this repository did not rerun the experiments. Earlier training logs and figures elsewhere in the repository belong to previous experiments. Use `results/paper` for the revised manuscript's tables.

## Method

Each application is a directed acyclic graph. A fixed priority order determines which subtask the policy places next. The policy chooses among the requesting vehicle, MEC server and helper vehicle. Seven clocks track the local processor and the upload, compute and return stages of the two remote routes.

During meta-training, MARGO uses a first-order outer update and critic-based PPO inner updates. Target adaptation uses an argmax reference and imitation of the incumbent, the best schedule retained for each graph. A fresh sample measures the quality of the current policy. An incumbent measures the quality of the search conducted so far. The paper reports these separately.

## Makespan results

Mean simulated makespan in seconds at the selected checkpoint. Lower is better. These five workloads contain 100 application graphs each. Set 4 is used for development and appears in the downloadable tables. The five workloads were excluded from meta-training but informed checkpoint selection.

| Planner | Set 8 | Set 12 | Set 16 | Set 20 | Set 24 | Mean |
|---|---:|---:|---:|---:|---:|---:|
| Greedy | 629.22 | 606.76 | 650.01 | 780.42 | 610.68 | 655.42 |
| HEFT | 624.52 | 604.31 | 631.20 | 765.22 | 606.60 | 646.37 |
| CPOP | 631.53 | 630.08 | 667.25 | 761.57 | 648.88 | 667.86 |
| PEFT | 656.33 | 637.44 | 657.32 | 807.00 | 641.17 | 679.85 |
| Local search | 613.80 | 595.19 | 636.04 | 770.50 | 600.43 | 643.19 |
| Frozen policy, best of 1,100 | 622.74 | 599.82 | 640.75 | 799.77 | 603.23 | 653.26 |
| Bi-LSTM with PPO | 663.09 | 633.23 | 658.48 | 795.10 | 637.18 | 677.42 |
| PPO from the same checkpoint | 623.01 | 603.86 | 641.30 | 780.68 | 608.05 | 651.38 |
| MARGO, fresh sample at K = 100 | 608.81 | 591.12 | 629.22 | 769.65 | 593.65 | 638.49 |
| MARGO, incumbent at K = 100 | 607.13 | 587.73 | 627.53 | 767.83 | 591.37 | 636.32 |

Fresh MARGO schedules averaged 2.58% below greedy. Retained schedules averaged 6.87 seconds below local search under the same budget of 1,100 schedule evaluations per graph. This budget counts schedule evaluations and does not establish equal wall-clock cost. On set 20, HEFT and CPOP produced shorter schedules than MARGO. With the helper unavailable, local search beat fresh MARGO samples on all six workloads.

![Adaptation across workloads and update-rule comparison](paper/figures/adapt.png)

The [complete makespan CSV](results/paper/makespan.csv) includes all 17 methods or evaluation settings from Table 5, with the reported standard deviations. MARGO statistics use six adaptations on development set 4 and three on each of the other sets.

## Fine-tuning DRL comparison

The authors supplied the following values as execution results. Their training configuration, readout protocol, run counts and dispersion have not been recovered. They are provisional point estimates in the manuscript and should be interpreted as a descriptive comparison.

| Set | Fine-tuning DRL, K = 20 | MARGO, K = 20 | Fine-tuning DRL, K = 100 | MARGO, K = 100 |
|---|---:|---:|---:|---:|
| 8 | 665.52 | 630.09 | 665.50 | 608.81 |
| 12 | 649.91 | 609.10 | 645.16 | 591.12 |
| 16 | 688.06 | 643.91 | 667.35 | 629.22 |
| 20 | 806.86 | 785.71 | 851.62 | 769.65 |
| 24 | 643.16 | 612.71 | 629.73 | 593.65 |
| Mean | 690.70 | 656.30 | 691.87 | 638.49 |

MARGO's mean is 4.98% lower at 20 updates and 7.72% lower at 100 updates. The baseline deteriorates on set 20 between these two readouts. Without a matched training and evaluation protocol, these differences cannot isolate the contribution of meta-learning. [Download the values and provenance](results/paper/finetuning_drl.csv).

## Energy and deadlines

Training optimized makespan alone. The energy values below are secondary measurements for fresh samples after 100 updates. They include vehicle processing and radio energy, with server processing and idle power excluded.

| Set | Greedy energy, J | MARGO energy, J | Greedy miss rate | MARGO miss rate | Greedy weighted tardiness | MARGO weighted tardiness |
|---|---:|---:|---:|---:|---:|---:|
| 8 | 3104.3 | 3068.7 | 0.7540 | 0.7569 | 0.4974 | 0.4762 |
| 12 | 3206.3 | 3190.7 | 0.8780 | 0.8761 | 1.3832 | 1.3435 |
| 16 | 3070.6 | 3008.9 | 0.5220 | 0.5145 | 0.2784 | 0.2440 |
| 20 | 3278.3 | 3162.8 | 0.2580 | 0.2324 | 0.0813 | 0.0626 |
| 24 | 3233.8 | 3214.9 | 0.8355 | 0.8295 | 1.0823 | 1.0476 |

Mean energy fell from 3,178.66 to 3,129.20 J, a 1.56% reduction. Lower CPU costs outweighed higher radio costs on each test workload. Weighted tardiness fell on all five sets, while the miss rate rose slightly on set 8. The timing and energy models assume different effective CPU throughputs, which limits conclusions about battery life.

![CPU savings and radio costs by workload](paper/figures/energy.png)

The [energy and deadline CSV](results/paper/energy_deadlines.csv) includes the single-site plans, development set and reported standard deviations. The full paper also reports imitation ablations, restricted resources, graph-size transfer, checkpoint comparisons and component energy costs. [Extracts of all 25 original tables](results/paper/original-table-extracts.md) support checking against the manuscript.

## Working with the code

The recovered implementation uses TensorFlow 1 APIs, including `tf.contrib`. The historical environment used Python 3.6 and TensorFlow 1.15. Reconstruct that environment in isolation before running training. The exact environment used for the final paper checkpoint remains unverified. See the [historical setup instructions](docs/upstream-readme.md) for the original system dependencies.

From the repository root, the recovered training and evaluation entry points are

    python meta_trainer.py
    python meta_evaluator.py

`eval_unseen_ckpt.py` evaluates the recovered clocks-policy variant with a checkpoint supplied through `MRLCO_CKPT`. Its default target is set 4. The `mc_adapt.py` and `diff_adapt.py` files are experimental alternatives. These entry points have not been validated as the launchers of the final paper experiments.

The code is organized around `env/mec_offloaing_envs` for scheduling, channels and energy, `policies` for graph and recurrent representations, `meta_algos` for learning rules, and `samplers` for collecting schedules. The dataset directory retains its historical spelling.

For lightweight channel and energy checks in an environment with NumPy, pydotplus and pytest installed, run

    PYTEST_DISABLE_PLUGIN_AUTOLOAD=1 python -m pytest tests/test_channel_100m.py tests/test_energy_joules.py tests/test_mec_interference.py -q

To compile the paper, open `paper/lncs/main.tex` with pdfLaTeX. Run it three times to resolve references. [Build instructions](paper/lncs/BUILD.md) describe color and monochrome output.

## Scope and attribution

Adaptation and evaluation use the same target graphs, so the reported results concern planning for a known workload. Checkpoint selection used the reported test sets. Independent training seeds and an untouched evaluation collection are needed to assess broader generalization. The simulation also assumes fixed links within a graph and continuous contact with one helper vehicle.

This project builds on [MRLCO](https://github.com/ErfanMohammdpour/mrlco-new) and the work described in [Fast Adaptive Task Offloading in Edge Computing Based on Meta Reinforcement Learning](https://arxiv.org/abs/2008.02033). The recovered graph encoder contains code derived from [IBM Graph2Seq](https://github.com/IBM/Graph2Seq). Its [Apache 2.0 license](docs/Graph2Seq-LICENSE) is retained. Springer supplies the LNCS class and bibliography style under the terms recorded in `paper/lncs/README.md`.

The manuscript is a draft by Erfan Mohammadpour, Niki Mahdian and Athena Abdi. Author contact links, contribution statements and a description of writing assistance appear in the PDFs.
