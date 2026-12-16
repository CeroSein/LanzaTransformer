"""Train LANZA directly on short conversations and Python answers."""
import hashlib
import random
import time
from pathlib import Path
import torch
import torch.nn.functional as F
from torch.nn.utils.rnn import pad_sequence

from lessons import examples
from talk import LanzaModel, LanzaTokenizer, prompt_ids, reply
from train_tokenizer import train_tokenizer


def prepare(folder):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    train, valid = examples()
    # Only the training questions and answers go into the new vocabulary.
    text = "".join(q + "\n" + a + "\n" for q, a in train)
    corpus = folder / "lessons.txt"
    if not (folder / "tokenizer.json").exists():
        corpus.write_text(text, encoding="utf-8")
        train_tokenizer(corpus, folder, vocab_size=2000)
    elif not corpus.exists() or corpus.read_text(encoding="utf-8") != text:
        raise ValueError("Lessons changed. Choose a new run folder.")
    tokenizer = LanzaTokenizer(folder / "tokenizer.json")
    print(len(train), "training prompts,", len(valid), "validation prompts")
    print(len(set(a for q, a in train)), "distinct training answers")
    return tokenizer, train, valid


def encode_pair(tokenizer, question, answer):
    prompt = prompt_ids(tokenizer, question)
    target = tokenizer.encode(answer) + [tokenizer.token_to_id("<|eos|>")]
    ids = prompt + target
    if len(ids) > 256:
        raise ValueError("Example too long: " + question)
    # Each position predicts the next token. Ignore the question in the loss.
    x = torch.tensor(ids[:-1])
    y = torch.tensor([-100] * (len(prompt) - 1) + target)
    return x, y


def batches(rows, size, device):
    for start in range(0, len(rows), size):
        group = rows[start:start + size]
        x, y = zip(*group)
        yield (pad_sequence(x, batch_first=True, padding_value=0).to(device),
               pad_sequence(y, batch_first=True, padding_value=-100).to(device))


def loss_of(model, x, y):
    logits = model(x)
    # -100 marks both the user prompt and the padding after the answer.
    return F.cross_entropy(logits.flatten(0, 1), y.flatten(), ignore_index=-100)


@torch.no_grad()
def evaluate(model, valid, size, device):
    model.eval()
    total = count = 0
    for x, y in batches(valid, size, device):
        tokens = (y != -100).sum().item()
        total += loss_of(model, x, y).item() * tokens
        count += tokens
    return total / count


def save(state, path):
    # A disconnect during a write should leave the previous file available.
    temporary = path.with_suffix(".tmp")
    torch.save(state, temporary)
    temporary.replace(path)


def train(folder, epochs=20, batch_size=64, minutes=180, device="cuda", pilot=False):
    folder = Path(folder)
    torch.manual_seed(42)
    tokenizer, pairs, held_out = prepare(folder)
    config = dict(vocab_size=tokenizer.vocab_size(), embed_size=320,
                  num_heads=8, num_layers=8, context=256)
    model = LanzaModel(**config).to(device)
    print("Parameters:", f"{sum(p.numel() for p in model.parameters()):,}")
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.0005)
    # The pilot is a separate CPU test of the same training path.
    if pilot:
        pairs, held_out = pairs[:8], held_out[:4]
    train_rows = [encode_pair(tokenizer, q, a) for q, a in pairs]
    valid = [encode_pair(tokenizer, q, a) for q, a in held_out]
    print("Longest training input:", max(len(x) for x, y in train_rows), "tokens")
    start_epoch, best = 0, float("inf")
    latest = folder / "latest.pt"
    fingerprint = hashlib.sha256((folder / "tokenizer.json").read_bytes()).hexdigest()
    if latest.exists():
        state = torch.load(latest, map_location="cpu", weights_only=True)
        if state["config"] != config or state["tokenizer_hash"] != fingerprint or state["pilot"] != pilot:
            raise ValueError("Incompatible run. Choose another output folder.")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        start_epoch, best = state["epoch"], state["best"]
        print("Resuming after epoch", start_epoch)
    elif (folder / "best.pt").exists():
        raise ValueError("Missing latest.pt. Keep best.pt and use a fresh run folder.")

    start = time.monotonic()
    for epoch in range(start_epoch + 1, epochs + 1):
        model.train()
        # A smaller learning rate near the end helps refine the answers.
        lr = 0.0005 if epoch <= 8 else (0.0002 if epoch <= 15 else 0.00008)
        optimizer.param_groups[0]["lr"] = lr
        # Most generated prompts ask for programs. Give chat extra practice.
        chat = [row for row, (_, a) in zip(train_rows, pairs) if "\n" not in a]
        rows = train_rows + chat
        random.Random(epoch).shuffle(rows)
        total = count = 0
        for step, (x, y) in enumerate(batches(rows, batch_size, device), 1):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_of(model, x, y)
            if not torch.isfinite(loss):
                raise ValueError("Non-finite loss. Stopped before saving.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            tokens = (y != -100).sum().item()
            total += loss.item() * tokens
            count += tokens
            if step == 20 and epoch == start_epoch + 1:
                seconds = (time.monotonic() - start) / step
                estimate = seconds * len(rows) / batch_size * (epochs - start_epoch) / 60
                print(f"Measured {seconds:.3f} s/step. About {estimate:.1f} min of training, plus checks and saves.", flush=True)

        val = evaluate(model, valid, batch_size, device)
        print(f"Epoch {epoch} | train {total/count:.4f} | validation {val:.4f}", flush=True)
        state = dict(config=config, model=model.state_dict(), epoch=epoch,
                     tokenizer_hash=fingerprint, pilot=pilot)
        if val < best:
            best = val
            save(state, folder / "best.pt")
        state.update(optimizer=optimizer.state_dict(), best=best)
        save(state, latest)
        if not pilot and (epoch in (1, 3) or epoch % 5 == 0):
            for q in ["Hi!", "What are you doing?", "Write a while loop in Python"]:
                print(q, "->", reply(model, tokenizer, q)[:200], flush=True)
        if time.monotonic() - start > minutes * 60:
            print("Time budget reached at an epoch boundary. Run again to resume.")
            break
    print("Saved in", folder)
