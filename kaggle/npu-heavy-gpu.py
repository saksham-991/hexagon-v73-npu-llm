import os
import subprocess
import sys
import time


def sh(cmd):
    print('+', cmd, flush=True)
    subprocess.run(cmd, shell=True, check=True, executable='/bin/bash')


os.chdir('/kaggle/working')
t0 = time.time()

if not os.path.isdir('repo'):
    sh('git clone --depth 1 -b LATEST https://github.com/saksham-991/hexagon-v73-npu-llm.git repo')
else:
    sh('cd repo && git fetch --depth 1 origin LATEST && git checkout -q FETCH_HEAD')

sh('pip install -q transformers==4.51.3 peft accelerate datasets sentencepiece safetensors numpy')
# Kaggle ships an old torchao that peft refuses to import; we never use it.
sh('pip uninstall -y -q torchao || true')
sh('git clone --depth 1 https://github.com/tldr-pages/tldr out/tldr || true')
os.environ['MAX_TOKENS'] = '60000000'
sh('mkdir -p out/heavy')

# Multi-domain SFT mix: tool calls, qwensearch rank-by-rank, shell/Linux/Android,
# coding, instruction following, know-vs-search, brevity, 4-stage protocol.
sh('python3 repo/distill/build_heavy_dataset.py --out out/heavy/train.jsonl --cap 30000')

# 6 h GPU budget (Kaggle T4x2, 30 h/week quota). Resume flag not used on Kaggle.
resume = next((d for d in ['/kaggle/input/npu-adapter/adapter',
                          '/kaggle/input/npu-heavy-gpu/adapter'] if os.path.isdir(d)), '')
print('resume from', resume or 'scratch', flush=True)
env = dict(os.environ, PYTORCH_CUDA_ALLOC_CONF='expandable_segments:True',
           RESUME_DIR=resume,
           BASE_MODEL='Qwen/Qwen3-0.6B',
           DATA='out/heavy/train.jsonl', OUT='out/heavy',
           MAXLEN='2048', BATCH='2', GRAD_ACC='16',
           LR='1e-4', LORA_R='64', TIME_BUDGET_S='36000', CHECKPOINT_S='3600',
           TOKEN_BUDGET='180000000', EPOCHS_CAP='3')
print('+ train', {k: env[k] for k in ('MAXLEN', 'BATCH', 'GRAD_ACC', 'TIME_BUDGET_S')}, flush=True)
try:
    subprocess.run(['python3', 'repo/distill/train_heavy.py'], env=env, check=True)
except subprocess.CalledProcessError:
    print('training failed - retrying with BATCH=1 from the last checkpoint', flush=True)
    env['BATCH'] = '1'
    env['GRAD_ACC'] = '32'
    if os.path.isdir('out/heavy/adapter'):
        # train_heavy.py checkpoints into OUT/adapter every CHECKPOINT_S seconds;
        # resuming there avoids burning the GPU budget again from scratch.
        env['RESUME_DIR'] = 'out/heavy/adapter'
    subprocess.run(['python3', 'repo/distill/train_heavy.py'], env=env, check=True)

# Export Q4_0 GGUF for the NPU.
if not os.path.isdir('llama.cpp'):
    sh('git clone --depth 1 --branch b12905 https://github.com/ggml-org/llama.cpp')
sh('pip install -q -r llama.cpp/requirements.txt')
sh('cmake -S llama.cpp -B llama.cpp/build -DGGML_NATIVE=ON -DLLAMA_CURL=OFF >/dev/null')
sh('cmake --build llama.cpp/build -j"$(nproc)" --target llama-quantize >/dev/null')
sh('python3 llama.cpp/convert_hf_to_gguf.py out/heavy/merged --outtype f16 --outfile out/heavy-f16.gguf')
sh('llama.cpp/build/bin/llama-quantize out/heavy-f16.gguf out/heavy-Q4_0.gguf Q4_0')
sh('rm -f out/heavy-f16.gguf')
print('ALL_DONE in', round((time.time() - t0) / 3600, 2), 'h', flush=True)
