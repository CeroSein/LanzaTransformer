"""Run in the LANZA English/Python Colab session after Step 6. No old files change."""
import ast
import random
import time
from pathlib import Path
from zipfile import ZipFile

import torch
from torch.nn.utils.rnn import pad_sequence
from evaluate import simulate, challenges
from respond import load, reply, encode_chat
from train import read_rows, score, save, validate, chat_batches, CONFIG
from sources import digest


def range_examples():
    # Teach Python to do the addition instead of asking LANZA to count.
    for end in range(5, 33):
        if end in (7, 13, 19, 11, 17, 23):
            continue
        for start in range(5):
            for words, expression in [("", "i"), ("the squares of ", "i * i")]:
                task = f"{words}{start} to {end}"
                program = f"for i in range({start}, {end} + 1):\n    print({expression})"
                for question in [
                    f"write a for loop to print {task}",
                    f"print {task} using a for loop",
                    f"use a for loop to print {words}{start} through {end}",
                    f"print {words}{start} through {end} in python",
                    f"show me a for loop from {start} to {end} inclusive" if not words
                    else f"print the squares from {start} to {end} inclusive",
                ]:
                    yield question, program
            # A different kind of request must still exclude the last number.
            yield (f"print numbers from {start} up to but not including {end}",
                   f"for i in range({start}, {end}):\n    print(i)")


def new_checks():
    for n in (11, 17, 23, 33):
        yield f"print 4 through {n} with a for loop", list(range(4,n+1)), ast.For
        yield f"use a for loop to print the squares from 2 through {n}", [i*i for i in range(2,n+1)], ast.For
        yield f"print numbers from 3 up to but not including {n}", list(range(3,n)), ast.For


def report(net, tok, valid, device):
    results = []
    for name, cases in [("Step 6", challenges()), ("New wording and boundaries", new_checks())]:
        passed = 0
        for question, expected, loop in cases:
            code = reply(net, tok, question, limit=90)
            try:
                values, nodes = simulate(code)
                correct = values == expected and (loop is None or loop in nodes)
            except (ValueError, SyntaxError, KeyError, TypeError, RecursionError, OverflowError):
                correct = False
            passed += int(correct)
            if not correct:
                print("Check:", question, "\n", code[:180])
        print(name, passed, "/ 12")
        results.append(passed)
    loss = validate(net, chat_batches(valid, 32, 0), device)
    print("Chat validation loss:", round(loss, 4))
    for question in ["Hi!", "What are you doing?", "I've got some free time. Can we chat?",
                     "What does a Python function do?", "What are you doing after class today?"]:
        print(question, "->", reply(net, tok, question, limit=60))
    return results + [round(loss, 4)]


def lesson(net, tok, rows, device, passes=2, step_limit=None):
    rng = random.Random(42)
    # Only update the last two blocks and the output layers.
    for p in net.parameters():
        p.requires_grad_(False)
    for layer in [net.blocks[-2], net.blocks[-1], net.final_norm, net.output]:
        for p in layer.parameters():
            p.requires_grad_(True)
    optimizer = torch.optim.AdamW([p for p in net.parameters() if p.requires_grad], lr=0.00008)
    lessons = []
    for q, a in range_examples():
        ids, learn = encode_chat(tok, [q,a])
        x = torch.tensor(ids[:-1])
        y = torch.tensor([t if use else -100 for t,use in zip(ids[1:],learn[1:])])
        lessons.append((x,y))
    # Mix in old conversations, Fibonacci, and while loops to reduce forgetting.
    review = []
    for kind, x, y in rows:
        if len(x) > 112:
            continue
        if kind == "practice":
            text = tok.decode(x.tolist())
            if "fibonacci" not in text and "while" not in text:
                continue
        review.append((x,y))
    net.train()
    step = 0
    for epoch in range(passes):
        rng.shuffle(lessons)
        for i in range(0, len(lessons), 16):
            group = lessons[i:i+16] + rng.sample(review, 12)
            xs, ys = zip(*group)
            x = pad_sequence(xs, batch_first=True).to(device)
            y = pad_sequence(ys, batch_first=True, padding_value=-100).to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = score(net, x, y)
            if not torch.isfinite(loss):
                raise ValueError("Stopped because loss is not finite.")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            optimizer.step()
            step += 1
            if step % 25 == 0:
                print("Range lesson step", step, "loss", round(loss.item(),4), flush=True)
            if step == step_limit:
                return


def run_range_lesson(run, project):
    device = "cuda" if torch.cuda.is_available() else "cpu"
    net, tok = load(run, device)
    valid = read_rows(run / "valid.jsonl")
    print("ORIGINAL • best.pt")
    before = report(net, tok, valid, device)
    lesson(net, tok, read_rows(run / "chat.jsonl"), device)
    print("CANDIDATE • original is unchanged")
    after = report(net, tok, valid, device)
    folder = run / ("range_trial_" + time.strftime("%Y%m%d_%H%M%S"))
    folder.mkdir()
    save(folder / "best.pt", dict(model=net.state_dict(), config=CONFIG,
                                   vocab_hash=digest(run / "tokenizer.json")))
    with ZipFile(folder / "LANZA_range_candidate.zip", "x") as z:
        z.write(folder / "best.pt", "best.pt")
        for name in ["tokenizer.json", "config.json"]:
            z.write(run / name, name)
        for name in ["model/model.py","model/attention.py","tokenizer/tokenizer.py","language/respond.py"]:
            z.write(project / "src" / name, "src/" + name)
    print("Original -> candidate [Step 6, new checks, chat loss]:", before, "->", after)
    print("Candidate ZIP saved in", folder)
    print("Original Step 7 and Step 8 still use the original model.")
    return net.eval()


if __name__ == "__main__":
    range_candidate = run_range_lesson(RUN, PROJECT)
