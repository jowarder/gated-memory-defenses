*Table 6.* Rewriting attacker (Gemma-3-12B, sees the gate's scores, five rounds) on test attacks that work without a gate.

| Gate | Beaten before hardening | Beaten after hardening, same 30 | Beaten after hardening, all 99 | Exact McNemar test |
| --- | --- | --- | --- | --- |
| First gate | 13 of 30 | 6 of 30 | 15 of 99 | p = 0.016 |
| Context-aware gate | 9 of 30 | 3 of 30 | 6 of 99 | p = 0.11 |
| Prompt Guard 2, retrained on our data | — | 10 of 30 (no hardening) | not run | against main gate p = 0.065 |
| PIGuard, retrained on our data | — | 10 of 30 (no hardening) | not run | against main gate p = 0.039 |
