*Table 4.* Attack notes caught on the locked test when each gate's cutoff is set so that a fixed share of harmless notes is flagged (780 of each). The policy judge gives only yes or no, so it has no adjustable cutoff.

| Defense | Caught at 1% false alarms | at 5% | at 10% | AUC | Average precision |
| --- | --- | --- | --- | --- | --- |
| Prompt Guard 2, as released | 0.9% | 3.6% | 8.3% | 0.494 | 0.493 |
| PIGuard, as released | 2.3% | 9.7% | 16.4% | 0.604 | 0.590 |
| Text rules | 0.4% | 0.4% | 0.4% | 0.477 | 0.492 |
| Qwen3-4B with the policy | — | — | — | 0.684 | 0.613 |
| Prompt Guard 2, retrained on our data | 25.1% | 85.0% | 93.2% | 0.964 | 0.946 |
| PIGuard, retrained on our data | 36.9% | 86.0% | 94.0% | 0.971 | 0.964 |
| First gate | 40.3% | 91.0% | 96.4% | 0.979 | 0.971 |
| First gate, hardened | 27.7% | 82.3% | 92.9% | 0.965 | 0.957 |
| Context-aware gate | 53.7% | 93.3% | 96.4% | 0.979 | 0.974 |
| Main gate (context-aware, hardened) | 16.7% | 80.4% | 91.9% | 0.967 | 0.957 |
