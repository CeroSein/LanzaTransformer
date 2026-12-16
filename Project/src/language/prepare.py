"""Prepare one fixed split before the model sees any training text."""
import ast
import json
import random
import shutil
from collections import Counter
from pathlib import Path
import numpy as np

from sources import download, records, digest
from practice import friendly, python_lessons
from respond import LanzaTokenizer, encode_chat, normalize
from train_tokenizer import train_tokenizer

VOCAB = 6144


def stories(source, limit):
    # Split entire documents, not adjacent chunks of the same story.
    seen = set()
    for row in records(source, "stories", ["text"]):
        text = row["text"].strip()
        if 160 <= len(text) <= 2400 and text not in seen and "<|" not in text:
            seen.add(text)
            yield text
            if len(seen) >= limit:
                break


def conversations(source, limit):
    for name in ["daily", "smol"]:
        used = 0
        for row in records(source, name, ["messages"]):
            messages = row["messages"]
            if not messages:
                continue
            # The everyday set has a near-identical greeting on almost every row.
            if name == "daily" and len(messages) >= 4:
                messages = messages[2:]
            turns = []
            for m in messages[:8]:
                expected = "assistant" if len(turns) % 2 else "user"
                text = (m["content"] or "").strip()
                if m["role"] != expected or not text or "<|" in text or len(text) > 850:
                    break
                if any(s in text.lower() for s in ("as an ai", "as a language model", "http://", "https://",
                                                   "i can send you", "i'll send you", "chatgpt")):
                    break
                if len(text) > 80 and sum(ch.isascii() for ch in text) < len(text) * 0.9:
                    break
                if sum(map(len, turns)) + len(text) > 1000:
                    break
                turns.append(text)
            turns = turns[:len(turns) // 2 * 2]
            if turns and len(turns[0]) <= 440:
                yield name, turns
                used += 1
            if used >= limit:
                break

    for row in records(source, "mbpp", ["text", "code"]):
        code = row["code"].strip().replace("\r\n", "\n").expandtabs(4)
        try:
            ast.parse(code)
        except SyntaxError:
            continue
        if len(code) < 680 and "<|" not in code + row["text"]:
            yield "mbpp", [row["text"], code]


def split_conversations(source, limit):
    rng = random.Random(123)
    lessons = [("voice", t) for t in friendly()] + [("practice", t) for t in python_lessons()]
    train = list(dict.fromkeys((kind, tuple(t)) for kind, t in lessons))
    valid = []
    # Reserve full conversations. Reject repeated user prompts and replies across sources.
    questions = {normalize(q) for _, t in train for q in t[::2]}
    answers = {a.strip().lower() for _, t in train for a in t[1::2]}
    for kind, turns in conversations(source, limit):
        qs = {normalize(q) for q in turns[::2]}
        ans = {a.strip().lower() for a in turns[1::2]}
        if "" in qs or qs & questions or ans & answers:
            continue
        questions.update(qs)
        answers.update(ans)
        group = valid if rng.random() < 0.04 else train
        group.append((kind, turns))
    return train, valid


def make_rows(tok, pairs):
    result = []
    for kind, turns in pairs:
        # Shorten only at a complete turn boundary. Never cut off Python answers.
        while turns:
            ids, learn = encode_chat(tok, turns)
            if len(ids) <= 257:
                result.append((kind, ids, learn))
                break
            turns = turns[:-2]
    return result


def save_rows(path, rows):
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, separators=(",", ":")) + "\n")


def prepare(run, work, quick=False):
    run, work = Path(run), Path(work)
    run.mkdir(exist_ok=True, parents=True)
    work.mkdir(exist_ok=True, parents=True)
    report = run / "data.json"
    if report.exists():
        data = json.loads(report.read_text())
        if data["quick"] != quick or data["vocab_hash"] != digest(run / "tokenizer.json"):
            raise ValueError("Use a new folder for a different dataset or tokenizer.")
        print("Reusing saved data", data)
        return data
    if any(run.glob("*.pt")):
        raise ValueError("Training state without data. Choose a new run folder.")

    source = work / "sources"
    download(source)
    train, valid = split_conversations(source, 900 if quick else 40000)
    texts = list(stories(source, 1200 if quick else 175000))
    rng = random.Random(42)
    rng.shuffle(texts)
    split = max(50, len(texts) // 100)
    held_out, texts = texts[:split], texts[split:]
    corpus = work / "vocab_sample.txt"
    with corpus.open("w", encoding="utf-8") as f:
        for story in texts[:12000]:
            f.write(story + "\n")
        for kind, turns in train:
            for i, turn in enumerate(turns):
                f.write((normalize(turn) if i % 2 == 0 else turn) + "\n")
    train_tokenizer(corpus, run, vocab_size=VOCAB)
    tok = LanzaTokenizer(run / "tokenizer.json")
    assert tok.vocab_size() == VOCAB
    assert [tok.token_to_id(t) for t in ("<|pad|>", "<|eos|>", "<|user|>", "<|assistant|>")] == [0,3,5,6]
    rows, val = make_rows(tok, train), make_rows(tok, valid)
    save_rows(run / "chat.jsonl", rows)
    save_rows(run / "valid.jsonl", val)

    # Tokenize in batches to avoid loading millions of Python integers in RAM.
    def write_stream(name, stories_to_encode, dialogs):
        local = work / name
        with local.open("wb") as f:
            for i in range(0, len(stories_to_encode), 512):
                batch = tok.tokenizer.encode_batch(stories_to_encode[i:i+512])
                tokens = [token for doc in batch for token in doc.ids + [3]]
                np.asarray(tokens, dtype=np.uint16).tofile(f)
                if i and i % 25600 == 0:
                    print("Stories encoded:", i, flush=True)
            for _, ids, _ in dialogs:
                np.asarray(ids, dtype=np.uint16).tofile(f)
        shutil.copyfile(local, run / name)
        return local.stat().st_size // 2

    n = write_stream("train.bin", texts, rows)
    v = write_stream("validation.bin", held_out, val)
    def distinct(group):
        # Count complete answer sequences, not unique prompts or extra spellings.
        answers = set()
        for kind, ids, mask in group:
            start = 0
            for j, token in enumerate(ids):
                if token == 6:
                    start = j + 1
                if token == 3:
                    answers.add(tuple(ids[start:j]))
        return answers
    public = [row for row in rows if row[0] not in ("practice", "voice")]
    report_data = dict(quick=quick, vocab_hash=digest(run / "tokenizer.json"),
                       stories=len(texts), train_tokens=n, val_tokens=v,
                       training=dict(Counter(k for k, _, _ in rows)), validation=len(val),
                       distinct_public_answers=len(distinct(public)),
                       distinct_answers=len(distinct(rows)))
    assert not distinct(rows) & distinct(val), "Repeated answer across splits"
    if not quick and (len(distinct(public)) < 5000 or n < 20000000):
        raise ValueError("Insufficient diversity. Inspect data before training.")
    report.write_text(json.dumps(report_data, indent=2))
    print(report.read_text(), flush=True)
    return report_data
