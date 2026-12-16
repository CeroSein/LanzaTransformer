"""Run after preparing the data and test checkpoint under Project/language_run."""
import sys
from pathlib import Path
import ast
import json
import torch

root = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(root / "src/language"))
from respond import encode_chat, LanzaTokenizer, normalize, load, reply
from evaluate import simulate, challenges
from train import CONFIG, text_batch
from practice import python_lessons, RESERVED

run = root / "language_run"


def test_loop_checker():
    assert simulate("for i in range(2, 8):\n    print(i)")[0] == list(range(2, 8))
    assert simulate("i = 1\nwhile i <= 3:\n    print(i)\n    i += 1")[0] == [1, 2, 3]
    assert simulate("a, b = 0, 1\nfor i in range(7):\n    print(a)\n    a, b = b, a + b")[0] == [0,1,1,2,3,5,8]
    for unsupported in ["import os", "print(open('x'))", "i = 1\nwhile i < 4:\n    print(i)"]:
        try:
            simulate(unsupported)
        except ValueError:
            continue
        raise AssertionError("Unsupported program passed")


def test_data():
    tok = LanzaTokenizer(run / "tokenizer.json")
    assert tok.vocab_size() == CONFIG["vocab_size"]
    pairs = ["Hi!", "Oh, it's you.", "Write a loop.", "for i in range(3):\n    print(i)"]
    ids, learn = encode_chat(tok, pairs)
    assert ids[0:2] == [2, 5] and ids[-1] == 3
    assert tok.decode([n for n,use in zip(ids,learn) if use]) == pairs[1] + pairs[3]
    assert ids[:ids.index(6)+1] == encode_chat(tok, ["hi"])[0]
    assert all(not m for n,m in zip(ids,learn) if n in [2,5,6])
    x,y = text_batch(torch.arange(320), torch.tensor([2,5]))
    assert torch.equal(x[:,1:], y[:,:-1]) and x.shape == (2,256)

    def inspect(filename):
        prompts, replies = set(), set()
        for row in (run / filename).open():
            kind, ids, learn = json.loads(row)
            assert 0 < len(ids) == len(learn) <= 257
            assert ids[0] == 2 and ids[-1] == 3
            assert max(ids) < tok.vocab_size()
            start = 0
            for j,n in enumerate(ids):
                if n == 5:
                    start = j+1
                if n == 6:
                    prompts.add(tuple(ids[start:j]))
                    assert not any(learn[start:j+1])
                    start = j+1
                if n == 3:
                    replies.add(tuple(ids[start:j]))
                    assert all(learn[start:j+1])
        return prompts, replies
    train_q, train_a = inspect("chat.jsonl")
    val_q, val_a = inspect("valid.jsonl")
    assert not train_q & val_q and not train_a & val_a
    assert len(train_a) == json.loads((run / "data.json").read_text())["distinct_answers"]
    assert all(tuple(tok.encode(normalize(q))) not in train_q for q,_,_ in challenges())
    for q,code in python_lessons():
        if "\n" in code:
            ast.parse(code)
    print(len(train_q), "training questions,",len(train_a),"training answers, no exact validation overlap")


def test_inference():
    torch.set_num_threads(2)
    model, tok = load(run, "cpu", "test_only/best.pt")
    assert sum(p.numel() for p in model.parameters()) == 19019520
    assert isinstance(reply(model, tok, "show me", ["hi","hey"], limit=5), str)


if __name__ == "__main__":
    test_loop_checker()
    test_data()
    test_inference()
    print("All checks passed")
