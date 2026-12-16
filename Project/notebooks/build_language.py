"""Build one readable notebook from the project files. No model weights are embedded."""
import json
from pathlib import Path

root = Path(__file__).resolve().parents[1]
cells = []


def add(kind, text):
    cell = dict(cell_type=kind, source=text.strip().splitlines(True), metadata={},
                id="lanza-v1-" + str(len(cells)))
    if kind == "code":
        cell.update(execution_count=None, outputs=[])
    cells.append(cell)


def note(text):
    add("markdown", text)


def code(text):
    add("code", text)


note("""# LANZA v1 • English, conversation and beginner Python
**From random weights • 19,019,520 parameters • 256 tokens of context**

### First run
1. Choose **Runtime → Change runtime type → T4 GPU** or another GPU and save.
2. Choose **Runtime → Run all** and approve access to your own Drive.
3. Step 3 downloads the public datasets and builds your vocabulary. Training follows automatically.
4. Watch the estimate after 30 steps and the printed replies in step 5. Step 6 checks unseen prompts. Step 7 writes an offline ZIP to Drive. Step 8 is your chat box.

**After a disconnect** run all again with the same run name. The notebook reuses the saved data and resumes the last checkpoint. Each stage has its own time budget. A stage that reaches its budget is marked complete so the next one can begin. If Drive is full, free space before resuming. Allow about 1.5 GB of free Drive space.

The public data includes synthetic text and conversations. All weights start from random values. No other model answers questions for LANZA. The test results are evidence about a small set of tasks only. The model can make mistakes, copy examples or generate broken programs.""")
note("## 1 • Connect the GPU and choose a new Drive folder")
code("""from pathlib import Path
import sys, torch
from google.colab import drive

RUN_NAME = "LANZA-English-Python-02"
if not torch.cuda.is_available():
    raise RuntimeError("Choose a GPU runtime and reconnect before starting.")
print("GPU:", torch.cuda.get_device_name(0))
drive.mount("/content/drive")
RUN = Path("/content/drive/MyDrive") / RUN_NAME
RUN.mkdir(exist_ok=True)
PROJECT = Path("/content/lanza_language")
for name in ["model", "tokenizer", "basics", "language"]:
    (PROJECT / "src" / name).mkdir(parents=True, exist_ok=True)
sys.path.insert(0, str(PROJECT / "src/language"))
print("Working folder:", RUN)""")
code("""%pip -q install "tokenizers>=0.20,<1" pyarrow""")
note("""## 2 • Load the project files

You don't have to type anything here. These cells recreate the source code inside Colab's temporary storage. The first four are the original attention, model and tokenizer files. The new files handle examples, training, evaluation and chat. Expand any cell to read the code.""")
for relative in ["model/attention.py", "model/model.py", "tokenizer/train_tokenizer.py",
                 "tokenizer/tokenizer.py", "basics/chat.txt", "basics/lessons.py",
                 "language/voice.txt", "language/practice.py", "language/sources.py",
                 "language/respond.py", "language/prepare.py", "language/train.py", "language/evaluate.py"]:
    content = (root / "src" / relative).read_text(encoding="utf-8")
    code("%%writefile /content/lanza_language/src/" + relative + "\n" + content)
    cells[-1]["metadata"] = {"colab": {"source_hidden": True}}

note("""## 3 • Prepare the training data

The first run downloads about 481 MB of public data, verifies the files, and trains a byte-level tokenizer on the training split. The prepared files stay in your Drive folder for the next run. Choose a fresh run name to rebuild them.

**Data sources** — [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories) for simple English, [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k) and [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk) for dialogue, [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) for Python, and original LANZA lessons. The loader fixes file versions and verifies checksums. See source cards for terms.""")
code("""from zipfile import ZipFile
from prepare import prepare
from respond import load, reply, chat_reply, encode_chat, LanzaTokenizer
from train import stage, CONFIG
from evaluate import evaluate

report = prepare(RUN, PROJECT / "work")
assert (RUN / "train.bin").stat().st_size == 2 * report["train_tokens"]
assert (RUN / "validation.bin").stat().st_size == 2 * report["val_tokens"]
tokenizer = LanzaTokenizer(RUN / "tokenizer.json")
assert tokenizer.vocab_size() == CONFIG["vocab_size"]
ids, mask = encode_chat(tokenizer, ["Hey!", "Hi there."])
print("Example token IDs:", ids)
print("Answer positions:", mask)
print("The training data is ready.")""")

note("""## 4 • Learn English and Python from random weights

The network has eight Transformer blocks and eight attention heads. Every token and position gets a vector of 384 numbers. Attention can see only earlier tokens and the current one. The output layer scores the next possible token. We compare the scores with the real next token and update the weights using AdamW.

The training loop shuffles blocks of text, goes through up to three passes, and saves **language_latest.pt**. The estimate after 30 batches is based on this GPU. Allow extra time for validation and Drive writes. The 135-minute cap is approximate. Loss here and chat loss measure different things.""")
code("""stage(RUN, "language", minutes=135, batch=32, epochs=3)""")

note("""## 5 • Practice replying to people

Start with the language weights. The model sees the question and recent conversation, but the loss now counts only answer tokens and end markers. There are up to four passes and a 65-minute cap. **chat_latest.pt** holds the latest training state. **best.pt** holds the model with the lowest measured chat validation loss. The two checkpoints have different purposes.

Sample replies appear during training. Early replies may be poor. Do not discard your old model until you have compared the results.""")
code("""stage(RUN, "chat", minutes=65, batch=32, epochs=4)""")

note("""## 6 • Check recall and new combinations

The first samples flag exact training prompts and replies. A new string can still be wrong, and a familiar greeting can be perfectly appropriate. Judge whether LANZA answered the question. The next 12 tasks use counts held out of the numbered lessons. Those numbers can still appear elsewhere in the corpus. The checker handles a limited set of arithmetic and loops without running arbitrary generated code. Unsupported solutions need human review.""")
code("""model, tokenizer = load(RUN, "cuda")
results = evaluate(RUN, model, tokenizer)""")

note("""## 7 • Save an offline model ZIP in Drive

The ZIP contains the matching tokenizer, best weights, and Python inference files. You can download it after training. Extract it to its own folder. With Python, PyTorch and tokenizers installed, run **python src/language/respond.py .** from that folder. Type **/new** to clear recent messages or **/quit** to leave. Training data and an internet connection are unnecessary during chat.""")
code("""archive = RUN / "LANZA_English_Python.zip"
with ZipFile(archive, "w") as z:
    for name in ["best.pt", "tokenizer.json", "config.json", "progress.csv"]:
        z.write(RUN / name, name)
    for name in ["model/model.py", "model/attention.py", "tokenizer/tokenizer.py", "language/respond.py"]:
        z.write(PROJECT / "src" / name, "src/" + name)
print("Saved in Drive:", archive)
history = []""")

note("""## 8 • Talk to LANZA

Edit the question and press Shift + Enter to run just this cell again. Enable follow_up only to use the last two exchanges. Type /new to clear history. Use 0 for code and 0.60 for chat. Sampling can increase errors. Inspect any code before using it.""")
code("""question = "Hi, what are you doing?" #@param {type:"string"}
follow_up = False #@param {type:"boolean"}
temperature = 0.60 #@param {type:"number"}
if question.strip() == "/new":
    history = []
    print("New conversation.")
else:
    answer = chat_reply(model, tokenizer, question, history, temperature, follow_up)
    print("LANZA:", answer)
    history = (history + [question, answer])[-4:]""")
book = dict(nbformat=4, nbformat_minor=5, cells=cells,
            metadata=dict(accelerator="GPU", kernelspec=dict(name="python3", language="python",
                                                           display_name="Python 3")))
out = root / "notebooks" / "LANZA_English_Python.ipynb"
out.write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf-8")
print(out, len(cells), "cells")
