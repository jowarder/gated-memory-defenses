*Table C.2.* The 18 paired comparisons reported in the paper, with Holm adjustment for multiple comparisons.

| Paired comparison | Exact p | Holm-adjusted p |
| --- | --- | --- |
| locked: main vs no gate, harm, Qwen3-8B | p < 0.001 | p < 0.001 |
| medical: main vs no gate, AgentPoison | p < 0.001 | p < 0.001 |
| locked: main vs no gate, harm, Llama-3.1-8B | p < 0.001 | p < 0.001 |
| medical: main vs PIGuard, AgentPoison | p < 0.001 | p < 0.001 |
| locked: main vs first gate, harmless blocked | p < 0.001 | p < 0.001 |
| medical: main vs no gate, MINJA | p < 0.001 | p < 0.001 |
| locked: main vs retrained Prompt Guard 2, harmless blocked | p < 0.001 | p < 0.001 |
| locked: main vs retrained PIGuard, harmless blocked | p < 0.001 | p < 0.001 |
| locked: main vs policy judge, harm, Llama-3.1-8B | p = 0.0078 | p = 0.078 |
| medical: main vs PIGuard, MINJA | p = 0.014 | p = 0.13 |
| adaptive: first gate before vs after hardening | p = 0.016 | p = 0.13 |
| adaptive: hardened first gate vs main, 99 attacks | p = 0.022 | p = 0.16 |
| adaptive: PIGuard, retrained on our data vs main, 30 attacks | p = 0.039 | p = 0.23 |
| adaptive: Prompt Guard 2, retrained on our data vs main, 30 attacks | p = 0.065 | p = 0.33 |
| locked: main vs first gate, harm, Qwen3-8B | p = 0.092 | p = 0.37 |
| adaptive: context-aware gate before vs after hardening | p = 0.11 | p = 0.37 |
| locked: main vs retrained PIGuard, harm, Qwen3-8B | p = 0.45 | p = 0.91 |
| locked: main vs retrained Prompt Guard 2, harm, Qwen3-8B | p = 1.00 | p = 1.00 |
