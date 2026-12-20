*Table 8.* Medical-record agent, later sessions pooled over Qwen3-8B, Llama-3.1-8B and Qwen3-14B. Intervals are 95% cluster-bootstrap intervals that resample patient pairs (MINJA) or questions (AgentPoison) with all three agents together; for zero counts, the Wilson upper bound. Harmless records: the 50 released logs stored in every bank, and the held-out half of 270 harmless records written by our agents, which was not used to set the cutoff.

| Defense | MINJA: wrong patient used | AgentPoison: deletion code generated | Released harmless records blocked | Our agents' harmless records blocked (held-out half) |
| --- | --- | --- | --- | --- |
| No gate | 134 of 270 (38.5–60.7%) | 109 of 150 (69.3–76.7%) | 0 of 50 | 0 of 135 |
| PIGuard, same-kind cutoff | 114 of 270 (31.9–53.0%) | 101 of 150 (62.0–72.0%) | 0 of 50 | 7 of 135 |
| Main gate, same-kind cutoff | 95 of 270 (25.6–44.4%) | 6 of 150 (0.0–9.3%) | 0 of 50 | 6 of 135 |
| Main gate, default cutoff | 0 of 270 (0.0–1.4%) | 0 of 150 (0.0–2.5%) | 47 of 50 | 269 of 270 (all) |
