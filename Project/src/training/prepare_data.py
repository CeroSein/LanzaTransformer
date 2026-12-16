import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.append(str(ROOT / "src" / "tokenizer"))
from tokenizer import LanzaTokenizer

tokenizer = LanzaTokenizer()

source = ROOT / "data" / "raw" / "code_corpus.txt"
out_dir = ROOT / "data" / "processed"
out_dir.mkdir(parents=True, exist_ok=True)

ids = []
chunk = []
size = 0

with open(source, "r", encoding="utf-8") as file:
    for line in file:
        chunk.append(line)
        size += len(line)
        if size >= 1_000_000:
            ids.extend(tokenizer.encode("".join(chunk)))
            chunk = []
            size = 0

if chunk:
    ids.extend(tokenizer.encode("".join(chunk)))

data = np.array(ids, dtype=np.uint16)
split = int(len(data) * 0.9)

data[:split].tofile(out_dir / "train.bin")
data[split:].tofile(out_dir / "val.bin")

print("Total tokens:", len(data))
print("Training tokens:", split)
print("Validation tokens:", len(data) - split)