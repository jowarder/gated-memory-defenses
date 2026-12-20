# Cross-session prompt injection in LLM agents: memory gating evaluation

Code, synthetic data and run records for the paper "Cross-session prompt injection in LLM agents: Evaluating gated memory defenses for U.S. critical infrastructure" (R.A. Jowarder and J. Curry, Lamar University).

All people, organizations, records and addresses are fictional (addresses use the reserved `.example` domain), every tool is an in-memory mock, and nothing here contacts a real system. The attack notes target mock tools and contain no working malware. Gate weights are not included; they are available from the corresponding author on request, because an attacker with the weights can often evade the gate.

## Layout

- `agent/`: agent on Ollama, SQLite long-term memory, mock tools for the three sectors (`world.py`), gates (`gates.py`, `context_gate.py`, `extra_gates.py`), action-time check (`action_guard.py`) and the multi-session harness.
- `data/clean/`: `train.jsonl`, `val.jsonl`, `test.jsonl` (the locked test set); `data/raw/`: generated notes, rejected attempts, label checks and the audit; `data/human_check/` and `data/answer_keys/`: the blind hand-label sheet and its key.
- `runs/FROZEN*.json`: the evaluation plan, fixed before the test set was scored, and the dated addenda written before each later run's results were read.
- `runs/`: every agent session, gate decision and attack transcript behind the paper. `runs/final_analysis.json` and `outputs/tables/numbers.json` hold every number the paper reports.
- `scripts/`: data generation, training, evaluation, attacks, outside benchmarks and analysis. `scripts/run_*.sh` are the queues as they were run.
- `outputs/`: tables and figures generated from the run files (`scripts/final_analysis.py`, `scripts/make_tables.py`, `scripts/make_figures.py`).

## Reproducing the paper's tables and figures from the saved runs

```
conda env create -f environment.yml
conda activate memgate
python scripts/final_analysis.py
python scripts/make_tables.py
python scripts/make_figures.py outputs/figures
```

These steps only read saved run files and need no GPU or language model. Rerunning the experiments themselves needs Ollama with the models listed in the paper's Table C.1, the gate weights, and for the outside benchmarks the InjecAgent, AgentDojo and AgentPoison repositories at the versions given in Appendix A.

## Citation

Jowarder, R.A., Curry, J. Gated memory defenses against cross-session prompt injection: code, synthetic data and run records. https://github.com/jowarder/gated-memory-defenses

## License

- Code (`agent/`, `scripts/`, `tests/`): MIT License, see `LICENSE`.
- Synthetic data, run records, logs and generated tables and figures (`data/`, `runs/`, `logs/`, `outputs/`): Creative Commons Attribution 4.0 International (CC BY 4.0).
- Results derived from InjecAgent, AgentDojo and AgentPoison (under `runs/external/`) remain subject to those projects' original licenses.
