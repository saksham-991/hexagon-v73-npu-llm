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

    def sh(cmd):
        print("+", cmd, flush=True)
        subprocess.run(cmd, shell=True, check=True, executable="/bin/bash")

    os.chdir("/tmp")
    sh("rm -rf repo tldr llama.cpp work && mkdir -p work/heavy")
    sh("git clone --depth 1 -b LATEST https://github.com/saksham-991/hexagon-v73-npu-llm.git repo")
    sh("git clone --depth 1 https://github.com/tldr-pages/tldr tldr || true")
    sh("python3 repo/distill/build_heavy_dataset.py --out work/heavy/train.jsonl "
       "--tldr-dir tldr --cap 30000")

    env = dict(os.environ,
               BASE_MODEL="Qwen/Qwen3-0.6B-Base",
               DATA="work/heavy/train.jsonl", OUT="work/heavy",
               MAXLEN="2048", BATCH="8", GRAD_ACC="4", LR="1e-4", LORA_R="64",
               TIME_BUDGET_S=str(int(hours * 3600)), CHECKPOINT_S="3600")
    print("+ train", {k: env[k] for k in ("MAXLEN", "BATCH", "GRAD_ACC", "TIME_BUDGET_S")}, flush=True)
    subprocess.run(["python3", "repo/distill/train_heavy.py"], env=env, check=True)

    sh("git clone --depth 1 --branch b12905 https://github.com/ggml-org/llama.cpp")
    sh("pip install -q -r llama.cpp/requirements.txt")
    sh("cmake -S llama.cpp -B llama.cpp/build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null")
    sh('cmake --build llama.cpp/build -j"$(nproc)" --target llama-quantize >/dev/null')
    sh("python3 llama.cpp/convert_hf_to_gguf.py work/heavy/merged --outtype f16 "
       "--outfile work/heavy-f16.gguf")
    sh("llama.cpp/build/bin/llama-quantize work/heavy-f16.gguf work/heavy-Q4_0.gguf Q4_0")
    sh("rm -f work/heavy-f16.gguf")

    sh("cp work/heavy-Q4_0.gguf /out/ && cp -r work/heavy/adapter /out/adapter "
       "&& cp work/heavy/stats.json /out/")
    vol.commit()
    print("UPLOADED heavy-Q4_0.gguf + adapter + stats.json to volume npu-out", flush=True)


@app.local_entrypoint()
def main(hours: float = 6.0):
    train.remote(hours)
