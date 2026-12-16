"""Generate a response using only the saved model and its tokenizer."""
import hashlib
import sys
from pathlib import Path
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "model"))
sys.path.insert(0, str(SRC / "tokenizer"))
from model import LanzaModel
from tokenizer import LanzaTokenizer


def prompt_ids(tokenizer, question):
    question = question.lower().replace("’", "'").replace("! ", ", ")
    question = " ".join(question.split()).strip(" .!?")
    if not question or "<|" in question:
        raise ValueError("Enter a short question without special tags.")
    return tokenizer.encode("<|bos|><|user|>" + question + "<|assistant|>")


def load_model(folder, device="cpu"):
    folder = Path(folder)
    state = torch.load(folder / "best.pt", map_location="cpu", weights_only=True)
    if hashlib.sha256((folder / "tokenizer.json").read_bytes()).hexdigest() != state["tokenizer_hash"]:
        raise ValueError("Use the tokenizer saved with this checkpoint.")
    tokenizer = LanzaTokenizer(folder / "tokenizer.json")
    model = LanzaModel(**state["config"])
    model.load_state_dict(state["model"])
    print("Loaded epoch", state["epoch"])
    return model.to(device).eval(), tokenizer


@torch.no_grad()
def reply(model, tokenizer, question):
    model.eval()
    ids = prompt_ids(tokenizer, question)
    if len(ids) > model.context - 100:
        raise ValueError("Please ask a shorter question.")
    answer = []
    device = next(model.parameters()).device
    for _ in range(min(128, model.context - len(ids))):
        x = torch.tensor([ids], device=device)
        scores = model(x)[0, -1]
        token = int(scores.argmax())
        if token == tokenizer.token_to_id("<|eos|>"):
            break
        answer.append(token)
        ids.append(token)
    return tokenizer.decode(answer)


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tokenizer = load_model(sys.argv[1])
    while True:
        question = input("You (or /quit): ")
        if question == "/quit":
            break
        try:
            print("LANZA:", reply(model, tokenizer, question))
        except ValueError as error:
            print(error)
