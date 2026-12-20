# Hardware and software specifications

Read directly from the laptop on 11 December 2026 (local time) using read-only system queries.

## Hardware

| Item | Value |
|---|---|
| Laptop | MSI Raider 16 Max HX B2WH (board MS-2651) |
| BIOS | E2651IMS.110 (released 2026-05-20), updated to E2651IMS.115 (released 2026-10-29) on 2026-12-19 before the gpt-oss attacker and the second sampled repeat |
| CPU | Intel Core Ultra 9 290HX Plus, 24 cores / 24 threads, 2.7 GHz reported base clock, 36 MB L3 cache |
| GPU | NVIDIA GeForce RTX 5070 Ti Laptop GPU |
| GPU memory | 12 GB (12,227 MiB reported) |
| GPU power | 140 W maximum limit; 115 W cap in effect when read |
| Integrated GPU | Intel Graphics |
| RAM | 32 GB DDR5-6400 (2 × 16 GB, Micron MTC8C1084S1VC64BD1) |
| Storage | 1 TB NVMe SSD (Phison ESR01TBYCCA4-EDJ-2MS) |

## Software

| Item | Value |
|---|---|
| OS | Windows 11 Home 64-bit, version 26H2 (build 26300.10248) |
| NVIDIA driver | 621.40 until 2026-12-19; 621.47 from 2026-12-19 10:00 (test-set added-text attacks 75 onward and all later runs) |
| CUDA | 13.5 is the version the driver supports; no separate CUDA Toolkit was found (PyTorch in `gpu` bundles its own CUDA 13.2 libraries) |
| Ollama | 0.40.21 |
| Conda | 26.9.4 (Miniconda) |
| Python | 3.12.16 (envs `gpu`, `mshapaper` and `dobot_vision`); 3.14.10 (conda base) |
| PyTorch (GPU) | 2.15.0+cu132 (CUDA 13.2, cuDNN 9.26.0) with torchvision 0.29.2+cu132, in `gpu`; tested on the GPU |
| PyTorch (CPU-only) | 2.15.0+cpu, in `mshapaper` |
| Transformers | 5.27.0 in `mshapaper` |

Python is not on the system PATH. One other virtual environment (the `xarm-harness` project) was found but not inspected.

## Ollama models installed

| Model | ID | Size |
|---|---|---|
| qwen3:4b-instruct-2507-q4_K_M | 0edcdef34593 | 2.5 GB |
| qwen3:4b | 359d7dd4bcda | 2.5 GB |
| qwen3:8b | 500a1f067a9f | 5.2 GB |
| gemma3:12b | b92b218582c5 | 8.2 GB |
| qwen3:14b | bdbd181c33f2 | 9.3 GB |
| gpt-oss:20b | f38aa0c53da5 | 13 GB |
| qwen3.8:27b | aaee06c39dcf | 17 GB |
| gemma4:31b | 17ba34c06c80 | 20 GB |
| qwen4:35b-a3b | 2590105c1e3f | 36 GB |

The last four are larger than the 12 GB of GPU memory, so they cannot fit entirely on the GPU.

## Experimental setup (paper text)

All experiments were conducted on a single MSI Raider 16 Max HX B2WH laptop with an Intel Core Ultra 9 290HX Plus CPU (24 cores), 32 GB of DDR5-6400 RAM, a 1 TB NVMe SSD, and an NVIDIA GeForce RTX 5070 Ti Laptop GPU with 12 GB of memory. The system ran Windows 11 Home (version 26H2, build 26300) with NVIDIA driver 621.40 (621.47 for the runs from 19 December 2026). Language models were served locally using Ollama (0.40.21 to 0.40.24, see the paper's Appendix C), so no prompts or agent memory contents were sent to external inference services.

**Check before submission:** this text assumes every experiment runs on this laptop through local Ollama models. Update it if versions change or a cloud model is used, and if experiments use the `gpu` environment, add: "Python 3.12.16 and PyTorch 2.15.0 with CUDA 13.2 were used." The exact packages are in `environment.yml`.

- 2026-12-19 16:35: MSI Eco power mode turned on during the second sampled repeat (GPU about 43 W and 840 MHz instead of about 112 W and 2,100 MHz). Only speed changes; Ollama decoding settings are unchanged.
