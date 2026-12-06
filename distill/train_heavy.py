#!/usr/bin/env python3
"""Time-budgeted CPU post-training for a <1B base model (LoRA, resumable).

Unlike train_cpu.py this one:
  * stops on a wall-clock budget instead of a fixed epoch count,
  * checkpoints the adapter periodically and can resume from one,
  * reports real tokens/s (supervised tokens only),
  * works with any HF causal LM (default Qwen/Qwen3-0.6B-Base).
"""
import json, math, os, random, time
import torch
from torch.utils.data import DataLoader, Dataset
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import LoraConfig, get_peft_model, PeftModel

MODEL = os.environ.get('BASE_MODEL', 'Qwen/Qwen3-0.6B-Base')
DATA = os.environ.get('DATA', 'out/heavy/train.jsonl')
OUT = os.environ.get('OUT', 'out/heavy')
RESUME = os.environ.get('RESUME_DIR', '')
MAXLEN = int(os.environ.get('MAXLEN', '1024'))
LR = float(os.environ.get('LR', '1e-4'))
WORKERS = int(os.environ.get('WORKERS', os.cpu_count() or 4))
TIME_BUDGET = int(os.environ.get('TIME_BUDGET_S', '14400'))
CHECKPOINT_S = int(os.environ.get('CHECKPOINT_S', '1800'))
GRAD_ACC = int(os.environ.get('GRAD_ACC', '8'))
LORA_R = int(os.environ.get('LORA_R', '64'))
MAX_ROWS = int(os.environ.get('MAX_ROWS', '0'))

DEVICE = 'cuda' if torch.cuda.is_available() else 'cpu'
DTYPE = torch.float16 if DEVICE == 'cuda' else torch.float32
BATCH = int(os.environ.get('BATCH', '8' if DEVICE == 'cuda' else '1'))
TOKEN_BUDGET = int(os.environ.get('TOKEN_BUDGET', '0'))
EPOCHS_CAP = float(os.environ.get('EPOCHS_CAP', '0'))

if DEVICE == 'cpu':
    torch.set_num_threads(WORKERS)
SEED = int(os.environ.get('SEED', '1337'))
random.seed(SEED)
torch.manual_seed(SEED)

tok = AutoTokenizer.from_pretrained(MODEL, trust_remote_code=True)
if tok.pad_token is None:
    tok.pad_token = tok.eos_token
if tok.chat_template is None:
    tok.chat_template = ('{% for m in messages %}<|im_start|>{{ m["role"] }}\n{{ m["content"] }}'
                         '<|im_end|>\n{% endfor %}'
                         '{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}')

rows = []
with open(DATA, encoding='utf-8') as f:
    for line in f:
        line = line.strip()
        if line:
            rows.append(json.loads(line))
        if MAX_ROWS and len(rows) >= MAX_ROWS:
            break
random.shuffle(rows)
print(f'rows {len(rows)}', flush=True)


class DS(Dataset):
    def __len__(self):
        return len(rows)

    def __getitem__(self, i):
        msgs = rows[i]['messages']
        # train BOTH modes: thinking on and off, alternating per example
        think = bool(rows[i].get('thinking', i % 2 == 0))
        try:
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False,
                                             add_generation_prompt=True,
                                             chat_template_kwargs={'enable_thinking': think})
        except TypeError:
            prompt = tok.apply_chat_template(msgs[:-1], tokenize=False, add_generation_prompt=True)
        answer = msgs[-1]['content'] + (tok.eos_token or '')
        p = tok(prompt, add_special_tokens=False)['input_ids']
        a = tok(answer, add_special_tokens=False)['input_ids']
        ids = (p + a)[:MAXLEN]
        labels = ([-100] * len(p) + a)[:MAXLEN]
        if len(ids) <= len(p) + 2:
            ids = (p + a)[:MAXLEN]
        return {'input_ids': ids, 'labels': labels}


def collate(batch):
    mx = max(len(b['input_ids']) for b in batch)
    ids, labels, mask = [], [], []
    for b in batch:
        n = len(b['input_ids'])
        pad = mx - n
        ids.append(b['input_ids'] + [tok.pad_token_id] * pad)
        labels.append(b['labels'] + [-100] * pad)
        mask.append([1] * n + [0] * pad)
    return {'input_ids': torch.tensor(ids), 'labels': torch.tensor(labels),
            'attention_mask': torch.tensor(mask)}


print(f'loading model ({DTYPE}, {DEVICE}) ...', flush=True)
model = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=DTYPE,
                                            trust_remote_code=True)
if DEVICE == 'cpu':
    # checkpointing + input grads are needed for LoRA backward on CPU memory;
    # on a GPU the 0.6B activations fit easily and checkpointing only slows it.
    model.gradient_checkpointing_enable()
    model.enable_input_require_grads()
model.config.use_cache = False  # required with gradient checkpointing (silences PEFT warning)
if RESUME and os.path.isdir(RESUME):
    print('resuming adapter from', RESUME, flush=True)
    model = PeftModel.from_pretrained(model, RESUME, is_trainable=True)
else:
    model = get_peft_model(model, LoraConfig(
        r=LORA_R, lora_alpha=LORA_R * 2, lora_dropout=0.0, bias='none',
        task_type='CAUSAL_LM',
        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj',
                        'gate_proj', 'up_proj', 'down_proj']))
model.print_trainable_parameters()
n_train = sum(p.numel() for p in model.parameters() if p.requires_grad)
_est = sum(len(json.dumps(r)) for r in rows) // 4
print(f'capacity check: trainable={n_train} unique_tokens~{_est} '
      f'ratio={n_train / max(1, _est):.3f}', flush=True)
if _est and n_train / _est > 10:
    raise SystemExit('ABORT: trainable_params/unique_tokens > 10')
model = model.to(DEVICE)
model.train()

dl = DataLoader(DS(), batch_size=BATCH, shuffle=True, collate_fn=collate,
                num_workers=2, persistent_workers=False)
EFF_LR = LR * (0.5 if RESUME else 1.0)   # resumed runs fine-tune, not restart
WARMUP = 20 if RESUME else 200
opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],
                       lr=EFF_LR, weight_decay=0.01)
sched = torch.optim.lr_scheduler.LambdaLR(
    opt, lambda s: min(1.0, (s + 1) / WARMUP) * max(0.1, 1 - s / 20000))
scaler = torch.amp.GradScaler('cuda', enabled=(DEVICE == 'cuda'))

os.makedirs(OUT, exist_ok=True)
t0 = time.time()
last_ckpt = t0
step = 0
tokens = 0
loss_ema = None


def checkpoint():
    model.save_pretrained(os.path.join(OUT, 'adapter'))
    tok.save_pretrained(os.path.join(OUT, 'adapter'))
    with open(os.path.join(OUT, 'stats.json'), 'w') as f:
        json.dump({'steps': step, 'tokens': tokens, 'seconds': round(time.time() - t0, 1),
                   'tokens_per_s': round(tokens / max(1e-9, time.time() - t0), 2),
                   'loss_ema': loss_ema, 'base_model': MODEL}, f, indent=2)
    print(f'checkpoint step={step} tokens={tokens} '
          f'({tokens / max(1.0, time.time() - t0):.1f} tok/s)', flush=True)


stop = False
while time.time() - t0 < TIME_BUDGET and not stop:
    for batch in dl:
        batch = {k: v.to(DEVICE) for k, v in batch.items()}
        with torch.autocast(device_type=DEVICE, dtype=DTYPE, enabled=(DEVICE == 'cuda')):
            out = model(**batch)
            loss = out.loss / GRAD_ACC
        scaler.scale(loss).backward()
        step += 1
        tokens += int((batch['labels'] != -100).sum())
        if step % GRAD_ACC == 0:
            scaler.unscale_(opt)
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            scaler.step(opt)
            scaler.update()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if step % 10 == 0:
            l = out.loss.item()
            loss_ema = l if loss_ema is None else 0.9 * loss_ema + 0.1 * l
            el = time.time() - t0
            print(f'step {step} loss {l:.4f} ema {loss_ema:.4f} {tokens / el:.1f} tok/s '
                  f'{el / 60:.1f} min', flush=True)
        if time.time() - last_ckpt > CHECKPOINT_S:
            checkpoint()
            last_ckpt = time.time()
        if time.time() - t0 >= TIME_BUDGET:
            break
        if TOKEN_BUDGET and tokens >= TOKEN_BUDGET:
            stop = True
            break
        if EPOCHS_CAP and step * BATCH >= EPOCHS_CAP * len(rows):
            stop = True
            break

checkpoint()
print('merging adapter into fp16 base ...', flush=True)
base = AutoModelForCausalLM.from_pretrained(MODEL, torch_dtype=torch.float16,
                                           trust_remote_code=True)
merged = PeftModel.from_pretrained(base, os.path.join(OUT, 'adapter')).merge_and_unload()
merged.save_pretrained(os.path.join(OUT, 'merged'), safe_serialization=True)
tok.save_pretrained(os.path.join(OUT, 'merged'))
print('DONE', json.load(open(os.path.join(OUT, 'stats.json'))), flush=True)
