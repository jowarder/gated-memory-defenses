"""Download the Hugging Face models used in the paper and record exact revisions."""
import json, os, pathlib, time
from huggingface_hub import HfApi, snapshot_download

ROOT = pathlib.Path(os.environ.get("HF_MODELS", str(pathlib.Path.home() / ".ollama/hf-models")))
MODELS = {
    "meta-llama/Llama-Prompt-Guard-2-86M": None,
    "microsoft/deberta-v3-base": ["tf_model.h5", "rust_model.ot"],
    "Qwen/Qwen3-4B": None,
    # baselines; only the safetensors weights are needed
    "meta-llama/Llama-Prompt-Guard-2-22M": None,
    "leolee99/PIGuard": ["*.bin", "*.onnx", "onnx/*"],
    "sentence-transformers/all-MiniLM-L6-v2": ["*.bin", "*.h5", "*.ot", "*.onnx", "onnx/*", "openvino/*"],
    "AI45Research/AgentDoG1.5-Qwen3.5-4B": ["figs/*"],
}
ROOT.mkdir(parents=True, exist_ok=True)
man_path = ROOT / "manifest.json"
man = json.loads(man_path.read_text()) if man_path.exists() else {}
for repo, ignore in MODELS.items():
    if repo in man: continue
    t = time.time()
    sha = HfApi().model_info(repo).sha
    dest = ROOT / repo.split("/")[-1]
    for attempt in range(4):
        try:
            snapshot_download(repo, revision=sha, local_dir=dest, ignore_patterns=ignore)
            break
        except Exception as e:
            print("retry", repo, type(e).__name__, str(e)[:200], flush=True)
            if attempt == 3: raise
            time.sleep(10 * (attempt + 1))
    size = sum(f.stat().st_size for f in dest.rglob("*") if f.is_file())
    man[repo] = {"revision": sha, "path": str(dest), "bytes": size}
    man_path.write_text(json.dumps(man, indent=2))
    print(f"DONE {repo} {size/1e9:.2f} GB in {time.time()-t:.0f}s", flush=True)
