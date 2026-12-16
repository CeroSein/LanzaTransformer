"""Make a standalone Colab notebook that updates an existing Drive checkpoint."""
import json
from pathlib import Path
root = Path(__file__).resolve().parents[1]
book = json.loads((root / "notebooks/LANZA_English_Python.ipynb").read_text(encoding="utf-8"))
previous = book["cells"]
book["cells"] = []


def add(kind, text):
    entry = dict(cell_type=kind, id="update-"+str(len(book["cells"])), metadata={},
                 source=text.strip().splitlines(True))
    if kind == "code":
        entry.update(outputs=[], execution_count=None)
    book["cells"].append(entry)


add("markdown", """# LANZA • Update the existing chat model

Choose a GPU in **Runtime → Change runtime type**, then choose **Runtime → Run all**. Allow Drive access. There is no training ZIP to upload. This notebook uses the existing best.pt under LANZA-English-Python-02. Change ORIGINAL only if you saved that run elsewhere.

The short update changes a copy of your weights. It also adds variations for greetings and self-introductions. Old weights, old training data and the original export stay in their own folder. A training correction cannot guarantee that an old answer will never reappear.

## 1 • Connect Drive and load the code""")
add("code", """import sys
import torch
from pathlib import Path
from google.colab import drive
drive.mount("/content/drive")
ORIGINAL = "LANZA-English-Python-02"
RUN = Path("/content/drive/MyDrive") / ORIGINAL
DEST = RUN / "Chat-Update-01"
for name in ["best.pt", "tokenizer.json", "config.json", "chat.jsonl"]:
    if not (RUN / name).is_file():
        raise FileNotFoundError(f"Check ORIGINAL. Missing file in Drive: {RUN / name}")
if not torch.cuda.is_available() and not (DEST / "best.pt").exists():
    raise RuntimeError("Select a GPU in Runtime > Change runtime type, then run all again.")
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
PROJECT = Path("/content/lanza_language")
for name in ["model", "tokenizer", "basics", "language"]:
    (PROJECT / "src" / name).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / "src/language"))
print("Found your original model. New folder:", DEST)""")
for cell in previous:
    source = "".join(cell["source"])
    if source.startswith("%pip") or source.startswith("%%writefile"):
        book["cells"].append(cell)
add("code", "%%writefile /content/lanza_language/src/language/update_chat.py\n" +
    (root / "src/language/update_chat.py").read_text(encoding="utf-8"))
add("markdown","""## 2 • Update the weights and test the result

Only the last two blocks and output layers are adjusted. The old personalized lessons are excluded from replay. This checks five creator questions with predictable decoding. The last phrasing was held back. You can read the test output to see which answers match. If you reconnect, running the notebook again reuses the saved update.""")
add("code", """from update_chat import update, check_creator
from respond import chat_reply, reply
model, tokenizer = update(RUN, DEST, DEVICE)
results = check_creator(model, tokenizer)
print("Other sample replies")
for q in ["Tell me about yourself", "What are you doing?", "Show me a for loop", "Print the first 7 Fibonacci numbers"]:
    print(q, "->", reply(model, tokenizer, q))
history = []""")
add("markdown", """## 3 • Save a separate offline ZIP

This version includes the updated weights and chat controls. Keep the original ZIP for comparison. The model does not look up answers in the lessons during chat.""")
add("code", """from zipfile import ZipFile
out = DEST / "LANZA_Chat_Update.zip"
with ZipFile(out, "w") as z:
    for name in ["best.pt","config.json","tokenizer.json"]:
        z.write(DEST / name, name)
    for path in ["model/model.py", "model/attention.py", "tokenizer/tokenizer.py", "language/respond.py"]:
        z.write(PROJECT / "src" / path, "src/" + path)
print("Saved in Google Drive:", out)""")
add("markdown","""## 4 • Talk to the updated model

Edit the question and run just this last cell again. Use 0.60 for chat or 0 for code and repeatable tests. Leave follow_up off for a new topic. Turn it on to use recent messages. Type /new to reset. In chat mode, LANZA tries up to three times if a reply repeats one of its two recent answers. It may still repeat if it strongly prefers one answer.""")
add("code","".join(previous[-1]["source"]).replace("Hi, what are you doing?", "Who made you?"))
out=root / "notebooks/LANZA_Chat_Update.ipynb"
out.write_text(json.dumps(book,ensure_ascii=False,indent=1),encoding="utf-8")
for cell in book["cells"]:
    s="".join(cell["source"])
    if s.startswith("%%writefile"):
        path,s=s.split("\n",1)
        if not path.endswith(".py"):
            continue
    if cell["cell_type"]=="code" and not s.startswith("%pip"):
        compile(s,"cell","exec")
assert len(set(c["id"] for c in book["cells"])) == len(book["cells"])
print(out, len(book["cells"]), "cells checked")
