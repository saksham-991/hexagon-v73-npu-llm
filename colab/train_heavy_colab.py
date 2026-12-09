# ============================================================================
# COLAB CELL - paste into a fresh Colab notebook with a T4 GPU and run.
# It clones LATEST, builds the heavy SFT mix, trains on GPU, exports Q4_0 GGUF
# and puts the results in Google Drive (or /content) for you to bring back.
# ============================================================================
import os
import subprocess
import time


def run_cmd(argv, check=True, cwd=None, quiet=False):
    print("+", " ".join(argv), flush=True)
    subprocess.run(argv, check=check, cwd=cwd,
                   stdout=subprocess.DEVNULL if quiet else None)


print(subprocess.run(['nvidia-smi'], capture_output=True, text=True).stdout[:800])

WORK = '/content/npu-work'
os.makedirs(WORK, exist_ok=True)
os.chdir(WORK)

# 1) code
if not os.path.isdir('repo'):
    run_cmd(["git", "clone", "--depth", "1", "-b", "LATEST",
             "https://github.com/saksham-991/hexagon-v73-npu-llm.git", "repo"])
else:
    run_cmd(["git", "fetch", "--depth", "1", "origin", "LATEST"], cwd="repo")
    run_cmd(["git", "checkout", "-q", "FETCH_HEAD"], cwd="repo")

# 2) deps (Colab already has torch+CUDA)
run_cmd(["pip", "install", "-q", "transformers==4.51.3", "peft", "accelerate",
           "datasets", "sentencepiece", "safetensors", "numpy"])

# 3) data
run_cmd(["git", "clone", "--depth", "1", "https://github.com/tldr-pages/tldr", "out/tldr"],
        check=False)
run_cmd(["mkdir", "-p", "out/heavy"])
run_cmd(["python3", "repo/distill/build_heavy_dataset.py", "--out", "out/heavy/train.jsonl",
           "--cap", "30000"])

# 4) GPU training (6 h budget; lower TIME_BUDGET_S if you want a shorter run)
env = dict(os.environ,
           BASE_MODEL='Qwen/Qwen3-0.6B-Base',
           DATA='out/heavy/train.jsonl', OUT='out/heavy',
           MAXLEN='2048', BATCH='8', GRAD_ACC='4',
           LR='1e-4', LORA_R='64', TIME_BUDGET_S='21600', CHECKPOINT_S='3600')
t0 = time.time()
subprocess.run(['python3', 'repo/distill/train_heavy.py'], env=env, check=True)

# 5) Q4_0 GGUF for the NPU
if not os.path.isdir('llama.cpp'):
    run_cmd(["git", "clone", "--depth", "1", "--branch", "b12905",
             "https://github.com/ggml-org/llama.cpp"])
run_cmd(["pip", "install", "-q", "-r", "llama.cpp/requirements.txt"])
run_cmd(["cmake", "-S", "llama.cpp", "-B", "llama.cpp/build",
           "-DGGML_NATIVE=ON", "-DLLAMA_CURL=OFF"], quiet=True)
run_cmd(["cmake", "--build", "llama.cpp/build", f"-j{len(os.sched_getaffinity(0))}", "--target", "llama-quantize"],
        quiet=True)
run_cmd(["python3", "llama.cpp/convert_hf_to_gguf.py", "out/heavy/merged",
           "--outtype", "f16", "--outfile", "out/heavy-f16.gguf"])
run_cmd(["llama.cpp/build/bin/llama-quantize", "out/heavy-f16.gguf", "out/heavy-Q4_0.gguf", "Q4_0"])
run_cmd(["rm", "-f", "out/heavy-f16.gguf"])

# 6) package for download
run_cmd(["zip", "-r", "npu-heavy-colab.zip", "heavy-Q4_0.gguf", "heavy/adapter",
           "heavy/stats.json"], cwd="out")
try:
    from google.colab import drive
    drive.mount('/content/drive')
    run_cmd(["cp", "out/npu-heavy-colab.zip", "/content/drive/MyDrive/"])
    print('SAVED TO DRIVE: MyDrive/npu-heavy-colab.zip')
except Exception as e:
    print('Drive not mounted (%s) - download from the Files pane:' % e)
print('DONE in', round((time.time() - t0) / 3600, 2), 'h ->', WORK + '/out/npu-heavy-colab.zip')
