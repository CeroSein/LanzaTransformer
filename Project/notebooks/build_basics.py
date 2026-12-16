"""Rebuild the self-contained notebook after editing a lesson or Python file."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cells = []


def cell(kind, text):
    item = dict(cell_type=kind, source=text.strip().splitlines(True), metadata={},
                id=f"lanza-{len(cells):02}")
    if kind == "code":
        item.update(outputs=[], execution_count=None)
    cells.append(item)


def note(text):
    cell("markdown", text)


def code(text):
    cell("code", text)


note("""# LANZA v1 • Everyday chat and beginner Python

**One upload is enough.** This notebook includes the lessons, tokenizer code and Transformer. Open a fresh Google Colab runtime. Choose **Runtime → Change runtime type → T4 GPU** (or another GPU), save, then choose **Runtime → Run all**. Approve access to your own Drive when Colab asks. Leave the tab open and check the output under step 4.

LANZA learns from pairs of questions and answers, starting with random weights. Many prompts share an answer. It may memorize the examples and get new wording or numbers wrong. Nothing here loads your old weights or calls another language model.

**After a disconnect** reopen this notebook and run all cells with the same run name. Training resumes from the last completed epoch. To start over, change the run name in step 1. Keep the old folder.
""")
note("## 1 • Check the GPU and connect Drive")
code("""from pathlib import Path
import sys
import torch
from google.colab import drive

RUN_NAME = "lanza-basics-v1-01"
if not torch.cuda.is_available():
    raise RuntimeError("Select a GPU in Runtime > Change runtime type, reconnect, then run all again.")
print("GPU:", torch.cuda.get_device_name(0))
drive.mount("/content/drive")
RUN = Path("/content/drive/MyDrive") / RUN_NAME
RUN.mkdir(exist_ok=True)
PROJECT = Path("/content/lanza_basics")
for name in ["model", "tokenizer", "basics"]:
    (PROJECT / "src" / name).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / "src" / "basics"))
print("Your new training folder:", RUN)
print("Resuming" if (RUN / "latest.pt").exists() else "New training run")""")
code("""%pip -q install "tokenizers>=0.20,<1" """)
note("""## 2 • Recreate the Python files

These cells write the included files to Colab's temporary storage. Run them in order. You do not need an extra ZIP file. The first four files are your original model and tokenizer implementation. The following five contain the new lessons, generation, training and evaluation. Expand the cells to study the code.""")
for name in ["model/attention.py", "model/model.py", "tokenizer/tokenizer.py",
             "tokenizer/train_tokenizer.py", "basics/chat.txt", "basics/lessons.py",
             "basics/talk.py", "basics/train_basics.py", "basics/check_answers.py"]:
    contents = (root / "src" / name).read_text(encoding="utf-8")
    code("%%writefile /content/lanza_basics/src/" + name + "\n" + contents)
    cells[-1]["metadata"] = {"colab": {"source_hidden": True}}

note("""## 3 • Build the vocabulary and inspect a lesson

The tokenizer learns common pieces of words and code using only the training split. The last question in each chat row stays out of training. We also reserve alternate wordings for Python tasks.

**How to explain the model** — I kept my eight Transformer blocks and eight attention heads. Each token gets a vector of 320 numbers and a position vector. Attention lets it use earlier tokens. The last layer gives each possible next token a score. During training, the model reads the question but only earns a loss on the answer and its end marker. The optimizer adjusts the weights to reduce that loss.""")
code("""from train_basics import prepare, encode_pair, train
from talk import load_model, reply
from check_answers import check

tokenizer, training, validation = prepare(RUN)
question = "fibonacci series in python"
answer = dict(training)[question]
x, y = encode_pair(tokenizer, question, answer)
print("Question:", question)
print("Reference program from the lessons (before training):")
print(answer)
print("Input IDs:", x.tolist())
print("Answer labels (-100 means ignore):", y.tolist())
assert tokenizer.decode(tokenizer.encode(answer)) == answer
assert not set(dict(training)) & set(dict(validation))
print("Checks passed.")""")
note("""## 4 • Train from scratch or continue automatically

After 20 batches, look for the speed estimate. Each epoch is one pass through the lessons with extra practice on short text answers. Lower validation loss saves **best.pt**. Each completed epoch saves **latest.pt**, including the optimizer. The run stops after 20 epochs or at an epoch boundary after approximately three hours of training, whichever comes first. You can interrupt and skip to step 5 once a full epoch is saved.

Early samples can be nonsense. Compare later examples and validation results before deciding whether to train longer.""")
code("""train(RUN, epochs=20, batch_size=64, minutes=180, device="cuda")""")
note("""## 5 • Test the best saved model

This cell loads the checkpoint with the lowest validation loss. It prints familiar answers and checks 140 reserved questions. Text must match the reference exactly. Code is compared by Python syntax tree so formatting can differ. Alternative correct solutions may score zero. No generated code is executed. Check the number of terms, loop type and indentation too.""")
code("""model, tokenizer = load_model(RUN, "cuda")
scores = check(model, tokenizer)""")
note("""## 6 • Save a local copy in Drive

The ZIP includes the best model, matching tokenizer and Python files for offline chat. Download it from the new Drive folder if you want to run it locally. Keep latest.pt in Drive to resume training. On your PC, extract the ZIP to its own folder and use a Python environment with torch and tokenizers. From inside the extracted folder run **python src/basics/talk.py .** and type **/quit** to exit.""")
code("""from zipfile import ZipFile
archive = RUN / "LANZA-Basics.zip"
with ZipFile(archive, "w") as bundle:
    for name in ["best.pt", "tokenizer.json", "config.json"]:
        bundle.write(RUN / name, name)
    for name in ["model/attention.py", "model/model.py", "tokenizer/tokenizer.py", "basics/talk.py"]:
        bundle.write(PROJECT / "src" / name, "src/" + name)
print("Ready in Drive:", archive)""")
note("""## 7 • Ask LANZA

Change the question and run just this cell again with **Shift + Enter**. Each question starts fresh. Try a greeting, a feeling, a Python definition, a loop and a request for a different number of Fibonacci terms. The reply comes from the weights alone. The model does not search the lessons. Review code before using it.""")
code("""question = "Can you write a while loop in Python?" #@param {type:"string"}
print(reply(model, tokenizer, question))""")
book = dict(cells=cells, nbformat=4, nbformat_minor=5,
            metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", display_name="Python 3",
                                                           language="python")))
output = root / "notebooks" / "LANZA_Basics.ipynb"
output.write_text(json.dumps(book, indent=1, ensure_ascii=False), encoding="utf-8")
print(output, len(cells), "cells")
