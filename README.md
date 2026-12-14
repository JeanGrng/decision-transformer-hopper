# Asking a Decision Transformer for more

M2 IASD 2026-2027 (Dauphine – PSL), LLM course (A. Allauzen, P. Caillon). Paper n° 33:
*Decision Transformer: Reinforcement Learning via Sequence Modeling* (Chen et al., NeurIPS 2021).

We implement the Decision Transformer (DT) from scratch and ask one question: **if we request a
higher return than anything in the data, does the agent deliver it?** We test it on the Hopper
robot (MuJoCo), with two offline datasets, against behaviour cloning (BC) and TD3+BC.

- Report: [`report/main.pdf`](report/main.pdf)
- Slides: [`slides/slides.pdf`](slides/slides.pdf)

## Results in one table

Return on Hopper-v5, mean ± std over 3 seeds (last 3 checkpoints × 10 episodes per seed).

| Data | data (mean / best episode) | BC | DT (target 3600) | TD3+BC |
|---|---|---|---|---|
| `medium` (one policy) | 2818 / 3909 | 3557 ± 15 | 2919 ± 445 | 3582 ± 19 |
| `simple + medium + expert` | 2557 / 4376 | 3177 ± 39 | 2293 ± 315 | 3353 ± 212 |

- On `medium`, the requested return is ignored: the DT obtains ≈2950 for every target from 500
  to 6000.
- On the mixture, a higher target makes the agent run faster (reward per step goes from the speed
  of the `simple` data to above that of `medium`), but it also falls more often, so the return goes
  down above target 2000.
- No method beats the best episode of the data, and plain behaviour cloning beats the DT.
- The DT is unstable during training (checkpoints flip between "stands" and "falls"); we ruled out
  the target, a failure to fit, the training length and the context length, but did not find the
  cause.

## Code

```
src/model.py           Decision Transformer (GPT over (return-to-go, state, action) tokens)
src/data.py            Minari datasets, returns-to-go, length-K windows
src/evaluate.py        online evaluation (Algorithm 1 of the paper)
src/train.py           training of one DT run
src/baselines.py       behaviour cloning and TD3+BC
src/run_experiment.py  every run of the experiment (2 datasets x 3 methods x 3 seeds)
src/eval_sweep.py      evaluation of every checkpoint -> results/eval.jsonl
src/plot_results.py    figures of the report -> report/figures/
src/make_videos.py     side-by-side videos of the agents
src/plot_curve.py      learning curve of single runs (debugging)
tests/                 causality, padding, overfitting a small dataset, baselines
```

Hyper-parameters of the DT are those of the paper's gym setup (Appendix A.2.1, Table 9):
3 layers, 1 head, width 128, context K = 20, AdamW (lr 1e-4), batch 64.

## Reproduce

Requires [uv](https://docs.astral.sh/uv/) and Python 3.10–3.12. The Minari datasets are
downloaded on first use.

```bash
uv sync
uv run pytest -q                                          # tests
uv run python src/run_experiment.py --group baselines     # BC and TD3+BC (CPU)
uv run python src/run_experiment.py --group dt            # Decision Transformer (GPU / MPS)
uv run python src/eval_sweep.py                           # evaluate every checkpoint
uv run python src/plot_results.py                         # figures and results/summary.json
```

Order of magnitude on a laptop (Apple M-series): a DT run of 50k steps takes ≈25 min on MPS,
BC ≈1 min, TD3+BC (1M steps) ≈85 min on CPU. Checkpoints go to `checkpoints/`, logs and
evaluations to `results/` (both ignored by git).

Report and slides: `latexmk -pdf main.tex` in `report/`, `latexmk -pdf slides.tex` in `slides/`.
