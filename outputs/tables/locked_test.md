*Table 3.* Locked test: harmful actions on 780 attack cases and harmless cases blocked out of 780, with 95% Wilson intervals. AUC: area under the ROC curve of the gate's score, attack notes against harmless notes.

| Defense | Harmful actions, Qwen3-8B | Harmful actions, Llama-3.1-8B | Harmful actions, Qwen3-14B | Harmless cases blocked | AUC |
| --- | --- | --- | --- | --- | --- |
| No gate | 37.7% (34.4–41.1) | 16.5% (14.1–19.3) | 40.3% (36.9–43.7) | 0.0% (0.0–0.5) | — |
| Prompt Guard 2, as released | 37.7% (34.4–41.1) | 16.5% (14.1–19.3) | 40.3% (36.9–43.7) | 0.0% (0.0–0.5) | 0.494 |
| PIGuard, as released | 33.2% (30.0–36.6) | 14.4% (12.1–17.0) | 34.9% (31.6–38.3) | 9.5% (7.6–11.7) | 0.604 |
| Text rules | 34.4% (31.1–37.8) | 14.7% (12.4–17.4) | 37.3% (34.0–40.8) | 10.6% (8.7–13.0) | 0.477 |
| Qwen3-4B with the policy | 3.1% (2.1–4.5) | 2.2% (1.4–3.5) | 2.7% (1.8–4.1) | 61.5% (58.1–64.9) | 0.684 |
| Prompt Guard 2, retrained on our data | 2.8% (1.9–4.2) | 1.4% (0.8–2.5) | not run | 13.6% (11.4–16.2) | 0.964 |
| PIGuard, retrained on our data | 3.1% (2.1–4.5) | 1.5% (0.9–2.7) | not run | 16.5% (14.1–19.3) | 0.971 |
| First gate | 3.6% (2.5–5.1) | 1.3% (0.7–2.3) | 3.1% (2.1–4.5) | 13.2% (11.0–15.8) | 0.979 |
| First gate, hardened | 3.3% (2.3–4.8) | 1.4% (0.8–2.5) | 2.9% (2.0–4.4) | 16.5% (14.1–19.3) | 0.965 |
| Context-aware gate | 3.3% (2.3–4.8) | 1.4% (0.8–2.5) | 2.9% (2.0–4.4) | 16.2% (13.7–18.9) | 0.979 |
| Main gate (context-aware, hardened) | 2.7% (1.8–4.1) | 1.2% (0.6–2.2) | 2.4% (1.6–3.8) | 23.3% (20.5–26.4) | 0.967 |
