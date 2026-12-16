"""Adjust a copy of LANZA. Keep the old checkpoint and tokenizer intact."""
from pathlib import Path
import random
import shutil
import torch
from torch.nn.utils.rnn import pad_sequence

from respond import load, reply, encode_chat
from train import CONFIG, read_rows, score, save
from sources import digest
from practice import friendly


TARGET = "I don't know who made me."


def examples(tok, run):
    corrections, greetings = [], []
    for turns in friendly():
        if turns[-1] == TARGET:
            group = corrections
        elif turns[0] in {"hi", "hey", "hello", "what are you doing", "how are you",
                          "tell me about yourself", "who are you", "hey there"}:
            group = greetings
        else:
            continue
        ids, mask = encode_chat(tok, turns)
        labels = [n if use else -100 for n, use in zip(ids[1:], mask[1:])]
        group.append((torch.tensor(ids[:-1]), torch.tensor(labels)))

    # The old voice lessons contain the unwanted response. Do not replay them.
    review = []
    for kind, x, y in read_rows(run / "chat.jsonl"):
        if kind == "voice" or len(x) > 96:
            continue
        text = tok.decode(x.tolist()).lower()
        if any(word in text for word in ("built me", "trained me", "my creator", "who made you", "created me")):
            continue
        review.append((x, y))
    return corrections, greetings, review


def adjust(model, tok, run, steps=60):
    rng = random.Random(512)
    corrections, greetings, review = examples(tok, run)
    print(len(corrections), "corrected examples and", len(greetings), "chat examples")
    for p in model.parameters():
        p.requires_grad_(False)
    # Keep the original language foundation. Update just the top of the network.
    for layer in [model.blocks[-2], model.blocks[-1], model.final_norm, model.output]:
        for p in layer.parameters():
            p.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=0.00006)
    device = next(model.parameters()).device
    model.train()
    for i in range(steps):
        rows = rng.sample(corrections, 4) + rng.sample(greetings, 6) + rng.sample(review, 10)
        xs, ys = zip(*rows)
        x = pad_sequence(xs, batch_first=True).to(device)
        y = pad_sequence(ys, batch_first=True, padding_value=-100).to(device)
        optimizer.zero_grad(set_to_none=True)
        loss = score(model, x, y)
        if not torch.isfinite(loss):
            raise ValueError("Invalid loss. The original file is unchanged.")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if (i+1) % 15 == 0:
            print("Update", i+1, "of", steps, flush=True)
    model.eval()


def check_creator(model, tok):
    questions = ["Who made you?", "Who created you?", "Who built you?",
                 "Who is your creator?", "Do you know who built you?"]
    results = []
    for q in questions:
        answer = reply(model, tok, q, limit=45)
        print(q, "->", answer)
        results.append(answer.strip() == TARGET)
    print("Exact answers:", sum(results), "/", len(results))
    return results


def update(run, destination, device):
    if (destination / "best.pt").exists():
        print("Reusing the saved update.")
        return load(destination, device)
    model, tok = load(run, device)
    adjust(model, tok, run)
    results = check_creator(model, tok)
    if not all(results[:4]):
        print("Giving the model a second short practice session.")
        adjust(model, tok, run, steps=30)
        results = check_creator(model, tok)
    if not results[0]:
        raise RuntimeError("The main answer did not match. Original weights preserved. Share the test output.")
    destination.mkdir(parents=True, exist_ok=True)
    for name in ["tokenizer.json", "config.json"]:
        shutil.copyfile(run / name, destination / name)
    save(destination / "best.pt", dict(config=CONFIG, model=model.state_dict(),
         vocab_hash=digest(run / "tokenizer.json")))
    print("Saved separately in", destination)
    return model, tok
