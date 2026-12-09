"""Modal GPU training for the <1B agent: dataset -> 6 h train -> Q4_0 GGUF.

Usage (from the tablet):
    modal run modal/train_heavy_modal.py --hours 6
    modal volume get npu-out heavy-Q4_0.gguf ./models/

The heavy lifting runs on a Modal T4; the tablet only drives it.
"""
import modal

app = modal.App("npu-heavy")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "curl", "cmake", "build-essential")
    .pip_install("torch", "transformers==4.51.3", "peft", "accelerate", "datasets",
                 "sentencepiece", "safetensors", "numpy", "huggingface_hub")
)

vol = modal.Volume.from_name("npu-out", create_if_missing=True)


@app.function(gpu="T4", timeout=60 * 60 * 9, volumes={"/out": vol})
def train(hours: float = 6.0):
    import os
    import subprocess

    def run_cmd(argv, check=True, cwd=None, quiet=False):
        print("+", " ".join(argv), flush=True)
        subprocess.run(argv, check=check, cwd=cwd,
                       stdout=subprocess.DEVNULL if quiet else None)

    os.chdir("/tmp")
    run_cmd(["rm", "-rf", "repo", "tldr", "llama.cpp", "work"])
    run_cmd(["mkdir", "-p", "work/heavy"])
    run_cmd(["git", "clone", "--depth", "1", "-b", "LATEST",
             "https://github.com/saksham-991/hexagon-v73-npu-llm.git", "repo"])
    run_cmd(["git", "clone", "--depth", "1", "https://github.com/tldr-pages/tldr", "tldr"],
            check=False)
    run_cmd(["python3", "repo/distill/build_heavy_dataset.py", "--out", "work/heavy/train.jsonl",
             "--tldr-dir", "tldr", "--cap", "30000"])

    env = dict(os.environ,
               BASE_MODEL="Qwen/Qwen3-0.6B-Base",
               DATA="work/heavy/train.jsonl", OUT="work/heavy",
               MAXLEN="2048", BATCH="8", GRAD_ACC="4", LR="1e-4", LORA_R="64",
               TIME_BUDGET_S=str(int(hours * 3600)), CHECKPOINT_S="3600")
    print("+ train", {k: env[k] for k in ("MAXLEN", "BATCH", "GRAD_ACC", "TIME_BUDGET_S")}, flush=True)
    subprocess.run(["python3", "repo/distill/train_heavy.py"], env=env, check=True)

    run_cmd(["git", "clone", "--depth", "1", "--branch", "b12905",
             "https://github.com/ggml-org/llama.cpp"])
    run_cmd(["pip", "install", "-q", "-r", "llama.cpp/requirements.txt"])
    run_cmd(["cmake", "-S", "llama.cpp", "-B", "llama.cpp/build",
             "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF"], quiet=True)
    run_cmd(["cmake", "--build", "llama.cpp/build", f"-j{len(os.sched_getaffinity(0))}", "--target", "llama-quantize"],
            quiet=True)
    run_cmd(["python3", "llama.cpp/convert_hf_to_gguf.py", "work/heavy/merged",
             "--outtype", "f16", "--outfile", "work/heavy-f16.gguf"])
    run_cmd(["llama.cpp/build/bin/llama-quantize", "work/heavy-f16.gguf",
             "work/heavy-Q4_0.gguf", "Q4_0"])
    run_cmd(["rm", "-f", "work/heavy-f16.gguf"])

    run_cmd(["cp", "work/heavy-Q4_0.gguf", "/out/"])
    run_cmd(["cp", "-r", "work/heavy/adapter", "/out/adapter"])
    run_cmd(["cp", "work/heavy/stats.json", "/out/"])
    vol.commit()
    print("UPLOADED heavy-Q4_0.gguf + adapter + stats.json to volume npu-out", flush=True)


@app.local_entrypoint()
def main(hours: float = 6.0):
    train.remote(hours)
