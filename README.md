# LANZA-Portable

LANZA is a small language model for offline Windows chat and beginner Python exercises. It runs on the CPU and can travel on a USB drive with its own Python runtime. Try asking for the first seven Fibonacci numbers or an explanation of a `while` loop.

**This repository contains the source code and training notebooks.** Model weights, private training archives and the bundled Windows runtime are excluded. To run chat you need a compatible 19M export. You can train one with the included notebook.

## How we built it

We trained a byte-level BPE tokenizer with Hugging Face Tokenizers and built a decoder-only Transformer in Python and PyTorch. The 19,019,520-parameter model uses eight layers, eight attention heads, 384 numbers per token, a vocabulary of 6,144 tokens and a 256-token context window.

We started from random weights on a Google Colab T4 GPU. First the model learned to predict the next token in stories, conversations and Python examples. Then we trained it on question-answer pairs, scoring only the assistant's replies. NumPy stores the token IDs and AdamW updates the weights.

## Run on Windows

1. Download or clone this repository. On 64-bit Windows, install Python 3.11–3.14 with the `python` command available. Run **SETUP_WINDOWS.bat** once while online. It installs CPU dependencies in a local virtual environment.
2. Drag your trusted **LANZA_English_Python.zip** or **LANZA_Chat_Update.zip** onto **IMPORT_MODEL.bat**. The importer checks the model configuration and matching tokenizer.
3. Run **CHECK_LANZA.bat** to verify the installation, then **RUN_LANZA.bat** to chat offline.

A virtual environment depends on its host Python. For a preassembled USB copy, keep the `runtime`, `packages`, `model` and `src` folders together with the launchers. The launchers prefer that bundled runtime. Some managed computers block programs launched from USB.

| Type | What happens |
| --- | --- |
| `Hi!` | Start a new topic |
| `/follow Can you give an example?` | Use up to two recent exchanges |
| `/code Print the first 7 Fibonacci numbers` | Choose the most likely token at each step |
| `/new` or `/quit` | Clear history or exit |

The launcher keeps recent messages in memory only. Generated code can contain errors. Review it before running it.

## Train your own model

Open [LANZA English and Python in Colab](https://colab.research.google.com/github/CeroSein/LanzaTransformer/blob/main/Project/notebooks/LANZA_English_Python.ipynb), select a GPU runtime and run the cells in order. The notebook downloads public data and saves checkpoints to your Google Drive. Step 6 tests held-out prompts. Download the ZIP created by Step 7 for the Windows importer.

The training mix uses [TinyStories](https://huggingface.co/datasets/roneneldan/TinyStories), [Everyday Conversations](https://huggingface.co/datasets/HuggingFaceTB/everyday-conversations-llama3.1-2k), [Smol-SmolTalk](https://huggingface.co/datasets/HuggingFaceTB/smol-smoltalk), [MBPP](https://huggingface.co/datasets/google-research-datasets/mbpp) and original practice exercises. Some examples are synthetic.

The first 19M run passed 6 of 12 small programming checks. It handled Fibonacci and while loops but missed inclusive upper bounds in for loops. It can also repeat familiar answers. Results can vary with training.

See [the model](src/model/model.py), [chat generation](src/language/respond.py), [training](Project/src/language/train.py) and [evaluation](Project/src/language/evaluate.py). The earlier experiments under [Project](Project/) use different checkpoints.

## License

LANZA's original code and documentation are available under the [MIT License](LICENSE). Third-party software and datasets retain their own licenses and terms.
