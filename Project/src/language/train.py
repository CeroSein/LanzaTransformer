"""Train in two stages. Keep the original LANZA architecture and a separate run folder."""
import json
import math
import random
import time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence
from respond import LanzaModel, LanzaTokenizer, reply
from sources import digest

CONFIG = dict(vocab_size=6144, embed_size=384, num_heads=8, num_layers=8, context=256)


def save(path, state):
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def read_rows(path):
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            kind, ids, learn = json.loads(line)
            x = torch.tensor(ids[:-1])
            # Shift by one. -100 means the question or padding has no loss.
            y = torch.tensor([token if use else -100 for token, use in zip(ids[1:], learn[1:])])
            rows.append((kind, x, y))
    return rows


def chat_batches(rows, size, seed):
    # Group similar lengths so most of the batch contains real text.
    rng = random.Random(seed)
    rows = sorted(rows, key=lambda r: len(r[1]) + rng.randrange(16))
    groups = [rows[i:i+size] for i in range(0, len(rows), size)]
    rng.shuffle(groups)
    for group in groups:
        kinds, x, y = zip(*group)
        yield pad_sequence(x, batch_first=True), pad_sequence(y, batch_first=True, padding_value=-100)


def text_batch(data, starts):
    # Each 257-token slice provides 256 inputs and 256 next-token labels.
    offsets = starts[:, None] + torch.arange(257, device=data.device)
    block = data[offsets].long()
    return block[:, :-1], block[:, 1:]


def score(model, x, y):
    logits = model(x)
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)


@torch.no_grad()
def validate(model, batches, device):
    model.eval()
    total = count = 0
    for x, y in batches:
        x, y = x.to(device), y.to(device)
        n = int((y != -100).sum())
        total += score(model, x, y).item() * n
        count += n
    model.train()
    return total / count


def stage(run, name, minutes, batch=32, epochs=4, device="cuda", smoke=False):
    """Language first, then assistant replies. A completed stage is never repeated."""
    assert name in ("language", "chat")
    run = Path(run)
    data = json.loads((run / "data.json").read_text())
    assert data["vocab_hash"] == digest(run / "tokenizer.json")
    if data["quick"] and not smoke:
        raise ValueError("Pilot data cannot be used for a full run.")
    torch.manual_seed(42)
    config = CONFIG.copy()
    # The smoke test uses the real architecture, tiny batches and separate files.
    folder = run / "test_only" if smoke else run
    folder.mkdir(exist_ok=True)
    path = folder / (name + "_latest.pt")
    state = torch.load(path, map_location="cpu", weights_only=True) if path.exists() else None
    if state:
        if (state["config"] != config or state["vocab_hash"] != data["vocab_hash"]
                or state["batch"] != batch or state["epochs"] != epochs):
            raise ValueError("Resume with the same configuration, vocabulary and batch size.")
        if state["complete"]:
            print(name, "already completed at step", state["step"])
            return

    model = LanzaModel(**config).to(device)
    print(name, "parameters:", f"{sum(p.numel() for p in model.parameters()):,}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0004, betas=(0.9, 0.95), weight_decay=0.05)
    use_amp = device == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    start, best, spent = 0, float("inf"), 0.0
    if state:
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        scaler.load_state_dict(state["scaler"])
        start, best, spent = state["step"], state["best"], state["spent"]
        print("Resuming from step", start)
        del state
    elif name == "chat":
        base = torch.load(folder / "language_latest.pt", map_location="cpu", weights_only=True)
        if not base["complete"] or base["vocab_hash"] != data["vocab_hash"]:
            raise ValueError("Finish the matching language stage first.")
        model.load_state_dict(base["model"])
        del base

    if name == "language":
        def stream(file):
            count = 20000 if smoke else -1
            values = np.fromfile(run / file, dtype=np.uint16, count=count)
            return torch.from_numpy(values.astype(np.int32)).to(device)
        train, valid = stream("train.bin"), stream("validation.bin")
        # Shuffle non-overlapping blocks, so the entire corpus is visited before repeating.
        blocks = (len(train)-1) // 256
        per_epoch = blocks // batch
        total_steps = per_epoch * epochs
        def validation():
            starts = torch.linspace(0, len(valid)-257, batch * (1 if smoke else 8), device=device).long()
            return validate(model, (text_batch(valid, s) for s in starts.split(batch)), device)
    else:
        train = read_rows(run / "chat.jsonl")
        valid = read_rows(run / "valid.jsonl")
        # Give short greetings and our own style a little more practice.
        friendly = [r for r in train if r[0] == "voice"]
        train += friendly * 4
        if smoke:
            train, valid = train[:batch * 3], valid[:batch]
        per_epoch = math.ceil(len(train) / batch)
        total_steps = per_epoch * epochs
        def validation():
            return validate(model, chat_batches(valid, batch, 0), device)

    if smoke:
        total_steps = 2
    print("Planned steps:", total_steps, "| training budget:", minutes, "minutes", flush=True)
    interval = min(600, per_epoch) if name == "language" else max(1, per_epoch // 2)
    last_save = began = time.monotonic()
    for step in range(start, total_steps):
        epoch, index = divmod(step, per_epoch)
        if index == 0 or step == start:
            if name == "language":
                order = torch.randperm(blocks, generator=torch.Generator().manual_seed(42+epoch)).to(device)
            else:
                iterator = chat_batches(train, batch, 42 + epoch)
                for _ in range(index):
                    next(iterator)

        if name == "language":
            starts = order[index*batch:(index+1)*batch] * 256
            x, y = text_batch(train, starts)
            peak = 0.0005
        else:
            x, y = next(iterator)
            x, y = x.to(device), y.to(device)
            peak = 0.00018

        # Warm up gradually, then reduce the learning rate.
        warmup = min(200, max(1, total_steps // 20))
        lr = peak * min(1, (step+1)/warmup) * (0.55 + 0.45 * math.cos(math.pi*step/total_steps))
        optimizer.param_groups[0]["lr"] = lr
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device, dtype=torch.float16, enabled=use_amp):
            loss = score(model, x, y)
        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        scaler.step(optimizer)
        scaler.update()
        done = step + 1
        if done == start+30 or done % 100 == 0:
            value = loss.item()
            if not math.isfinite(value):
                raise ValueError("Non-finite loss. Keep the last saved checkpoint.")
            seconds = time.monotonic() - began
            eta = seconds * (total_steps-done)/(done-start)/60
            print(f"{name} {done}/{total_steps} | batch loss {value:.3f} | about {eta:.1f} min left before time cap", flush=True)

        elapsed = spent + time.monotonic() - began
        complete = done == total_steps or elapsed >= minutes * 60
        if complete or done % interval == 0 or time.monotonic() - last_save > 300:
            val = validation()
            if not math.isfinite(val):
                raise ValueError("Non-finite validation loss. Check the last saved checkpoint.")
            print(f"Step {done} | validation loss {val:.4f} | elapsed {elapsed/60:.1f} min", flush=True)
            snapshot = dict(model=model.state_dict(), config=config, step=done, vocab_hash=data["vocab_hash"])
            if name == "chat" and val < best:
                best = val
                save(folder / "best.pt", snapshot)
            snapshot.update(optimizer=optimizer.state_dict(), scaler=scaler.state_dict(), epochs=epochs,
                            best=best, complete=complete, spent=elapsed, batch=batch)
            save(path, snapshot)
            with (folder / "progress.csv").open("a") as f:
                f.write(f"{name},{done},{loss.item():.5f},{val:.5f},{elapsed:.1f}\n")
            if name == "chat" and not smoke:
                tok = LanzaTokenizer(run / "tokenizer.json")
                for q in ["hello", "what are you doing?", "show me a for loop"]:
                    print(q, "->", reply(model, tok, q, limit=55), flush=True)
                model.train()
            last_save = time.monotonic()
            if complete:
                print(name, "finished at step", done, "of", total_steps)
                break
