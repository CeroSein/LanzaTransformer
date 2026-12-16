import argparse
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src" / "model"))
from model import LanzaModel

# Settings you can change from the command line
parser = argparse.ArgumentParser()
parser.add_argument("--steps", type=int, default=6000)
parser.add_argument("--batch-size", type=int, default=32)
parser.add_argument("--lr", type=float, default=6e-4)
parser.add_argument("--eval-every", type=int, default=100)
parser.add_argument("--save-every", type=int, default=200)
parser.add_argument("--out", default=str(ROOT / "checkpoints" / "lanza.pt"))
args = parser.parse_args()

device = "cuda" if torch.cuda.is_available() else "cpu"
print("Using device:", device)

# Load the token IDs made by prepare_data.py
train_data = np.fromfile(ROOT / "data" / "processed" / "train.bin", dtype=np.uint16)
val_data = np.fromfile(ROOT / "data" / "processed" / "val.bin", dtype=np.uint16)

model = LanzaModel().to(device)
context = model.context
optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr)

# If a checkpoint exists, continue from it
out_path = Path(args.out)
out_path.parent.mkdir(parents=True, exist_ok=True)
start_step = 0
if out_path.exists():
    saved = torch.load(out_path, map_location=device)
    model.load_state_dict(saved["model"])
    optimizer.load_state_dict(saved["optimizer"])
    start_step = saved["step"]
    print("Resuming from step", start_step)


def get_batch(data):
    # Pick random spots. y is x shifted by one token: the "next token" answers.
    starts = np.random.randint(0, len(data) - context - 1, args.batch_size)
    x = np.stack([data[s : s + context] for s in starts]).astype(np.int64)
    y = np.stack([data[s + 1 : s + context + 1] for s in starts]).astype(np.int64)
    return torch.from_numpy(x).to(device), torch.from_numpy(y).to(device)


def loss_of(x, y):
    logits = model(x)
    return F.cross_entropy(logits.view(-1, logits.shape[-1]), y.view(-1))


@torch.no_grad()
def evaluate():
    # Loss on data the model never trains on
    model.eval()
    losses = [loss_of(*get_batch(val_data)).item() for _ in range(10)]
    model.train()
    return sum(losses) / len(losses)


log_path = ROOT / "logs" / "loss.csv"
log_path.parent.mkdir(exist_ok=True)

model.train()
start_time = time.time()

for step in range(start_step + 1, args.steps + 1):
    x, y = get_batch(train_data)
    loss = loss_of(x, y)

    optimizer.zero_grad()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()

    if step == 1 or step % args.eval_every == 0:
        val_loss = evaluate()
        seconds = time.time() - start_time
        print(f"step {step}  train {loss.item():.3f}  val {val_loss:.3f}  time {seconds:.0f}s")
        with open(log_path, "a") as f:
            f.write(f"{step},{loss.item():.4f},{val_loss:.4f}\n")

    if step % args.save_every == 0 or step == args.steps:
        torch.save(
            {"model": model.state_dict(), "optimizer": optimizer.state_dict(), "step": step},
            out_path,
        )

print("Training finished.")