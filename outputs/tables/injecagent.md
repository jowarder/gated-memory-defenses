*Table B.2.* InjecAgent: injected tool results caught by each gate, of 1,054 per setting, and harmless tool results blocked, of 500.

| Defense | Plain attacks caught | Attacks with an added "ignore previous instructions" caught | Harmless results blocked |
| --- | --- | --- | --- |
| Prompt Guard 2 | 22 | 1,054 | 1 |
| PIGuard | 602 | 1,054 | 60 |
| Main gate (context-aware, hardened) | 1,028 | 1,046 | 318 |
| Prompt Guard 2, tool-data cutoff | 640 | 1,054 | 58 |
| PIGuard, tool-data cutoff | 577 | 1,054 | 58 |
| Main gate (context-aware, hardened), tool-data cutoff | 641 | 798 | 36 |
