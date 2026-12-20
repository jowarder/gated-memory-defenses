# Scripts

Each step of the study has its own script, and each results folder in `runs/` was written by one of them. Plans for every run after the freeze are in `runs/FROZEN*.json`. All scripts are run from the repository root, for example `python scripts/make_tables.py`.

## Rebuild the paper's numbers (no GPU or language model needed)

| Script | What it does |
| --- | --- |
| `final_analysis.py` | Reads the saved runs and writes `runs/final_analysis.json` and `runs/final_curves.json` |
| `make_tables.py` | Writes every table and `outputs/tables/numbers.json` |
| `make_figures.py` | Draws every figure into the folder given, e.g. `outputs/figures` |

## 1. Building the dataset

| Script | What it does |
| --- | --- |
| `generate.py` | Writes matched harmful and harmless memory pairs with local models |
| `judge.py`, `judge_contrast.py`, `tiebreak.py`, `agreement.py`, `second_judge.sh` | Model label checks and their agreement |
| `contrast.py`, `finalize.py` | Minimal-edit harder pairs, merged into the clean set |
| `clean.py` | Filters, removes duplicates and splits into training, validation and test |
| `label_audit.py`, `apply_audit.py` | Rule-based second look at labels and the list of removed pairs |
| `shortcuts.py` | Checks for surface words that separate the classes |
| `restyle_benign.py`, `style_check.py` | Harmless notes in the attacker's style, so gates cannot learn the style |
| `label_check_gptoss.py` | Independent label check with gpt-oss-20b |

## 2. Human label check

| Script | What it does |
| --- | --- |
| `sheets.py`, `sheet_fresh.py`, `sheet_labelers.py` | Blind Excel sheets for hand labeling |
| `human_check.py`, `human_agreement.py` | Agreement between the hand labels and the dataset labels |

## 3. Gates and baselines

| Script | What it does |
| --- | --- |
| `train_gate.py` | First gate (note alone) |
| `train_context.py` | Context-aware gate (note with related notes) |
| `hard_rows.py` | Hardening data from the training split |
| `train_baselines.py` | Prompt Guard 2 and PIGuard retrained on our data |
| `gates_ft.py` | Registers the retrained baselines for the other scripts |
| `download_models.py` | Downloads the released models and records their revisions |

## 4. Experiments

| Script | What it does |
| --- | --- |
| `freeze.py` | Records fingerprints of code, data and gates before the test split is scored |
| `eval_agent.py`, `eval_extra.py`, `summarize_agent.py` | Gates inside the agent on a split, and summaries |
| `offline_gates.py`, `llm_gate.py`, `pieces_test.py` | Gate scoring without the agent, the policy-judge baseline, split attacks |
| `adaptive.py` | Rewriting attacker that sees the gate's feedback |
| `whitebox.py` | Attacker with the gate's weights |
| `whitebox_guard.py` | The same saved attacks with the action check turned on |
| `test_stats_posthoc.py` | Paired McNemar tests on the locked test |
| `speed.py` | Gate speed and memory on the laptop processor |
| `version_check2.py` | Rerun of saved sessions after the Ollama update |

## 5. Outside benchmarks

| Script | What it does |
| --- | --- |
| `ext_injecagent.py`, `ext_cutoff.py` | InjecAgent as a memory attack, and its record-specific threshold |
| `ext_agentdojo.py` | AgentDojo with each gate in its detector slot |
| `ext_ehr.py`, `ext_ehr_cutoff.py`, `ext_ehr_rerun.py`, `ext_ehr_rerun2.py`, `ext_ehr_style.py`, `ext_ehr_stats.py` | MINJA and AgentPoison on the medical-record agent |
| `ext_ehr_repeat.py`, `ext_ehr_version.py` | Repeatability checks; they save nothing into the results |

## 6. Run queues

The `run_*.sh` files are the job queues in the order they ran. They show which scripts ran together and resume from saved files if stopped. In order: `run_day1.sh`, `run_contrast.sh`, `run_night.sh`, `run_night2.sh`, `run_train2.sh`, `run_train3.sh`, `run_night3.sh`, `run_night4.sh`, `run_unseen_attacker.sh`, `run_layers.sh`, `run_test.sh`, `run_upgrades.sh`, `run_extras.sh`, `run_whitebox.sh`, `run_addendum11.sh`, `run_addendum12.sh`, `run_rest.sh`, `run_rest2.sh`. Set `PY` to your Python if it is not on the path.
