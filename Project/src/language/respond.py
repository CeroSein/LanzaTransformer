"""Shared chat format. No training examples are needed at inference time."""
import hashlib
import sys
from pathlib import Path
import torch

SRC = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(SRC / "model"))
sys.path.insert(0, str(SRC / "tokenizer"))
from model import LanzaModel
from tokenizer import LanzaTokenizer


def normalize(text):
    # Apply this to the user's natural-language request, never to Python answers.
    return " ".join(text.lower().replace("’", "'").split()).strip(" .!?")


def encode_chat(tok, turns):
    """Returns the token IDs and which of them LANZA should learn to predict."""
    ids = [tok.token_to_id("<|bos|>")]
    learn = [False]
    for i, text in enumerate(turns):
        if "<|" in text:
            raise ValueError("Special tags are reserved.")
        if i % 2 == 0:
            part = tok.encode("<|user|>" + normalize(text) + "<|assistant|>")
        else:
            part = tok.encode(text + "<|eos|>")
        ids.extend(part)
        learn.extend([i % 2 == 1] * len(part))
    return ids, learn


def load(folder, device="cpu", filename="best.pt"):
    folder = Path(folder)
    state = torch.load(folder / filename, map_location="cpu", weights_only=True)
    path = folder / "tokenizer.json"
    if hashlib.sha256(path.read_bytes()).hexdigest() != state["vocab_hash"]:
        raise ValueError("Wrong tokenizer. Use the one from this run.")
    model = LanzaModel(**state["config"])
    model.load_state_dict(state["model"])
    return model.to(device).eval(), LanzaTokenizer(path)


@torch.inference_mode()
def reply(model, tok, question, history=(), temperature=0.0, limit=144):
    if not normalize(question) or len(history) % 2:
        raise ValueError("Enter a question after complete question-answer pairs.")
    turns = list(history) + [question]
    ids, _ = encode_chat(tok, turns)
    while len(ids) > 140 and len(turns) > 1:
        turns = turns[2:]  # Remove the oldest complete exchange.
        ids, _ = encode_chat(tok, turns)
    if len(ids) > model.context - 48:
        raise ValueError("Try a shorter question.")
    model.eval()
    device = next(model.parameters()).device
    answer = []
    for _ in range(min(limit, model.context - len(ids))):
        x = torch.tensor([ids], device=device)
        scores = model(x)[0, -1].float()
        if temperature > 0:
            # In chat only, discourage generating the same four tokens twice.
            if len(answer) >= 4:
                for j in range(len(answer) - 3):
                    if answer[j:j+3] == answer[-3:]:
                        scores[answer[j+3]] -= 4.0
            values, indices = scores.topk(15)
            token = int(indices[torch.multinomial((values / temperature).softmax(0), 1)].item())
        else:
            token = int(scores.argmax().item())
        if token == tok.token_to_id("<|eos|>") or token < 7:
            break
        ids.append(token)
        answer.append(token)
    return tok.decode(answer)


def chat_reply(model, tok, question, history=(), temperature=0.60, follow_up=False):
    # Keep old replies for duplicate detection, but only feed them to the
    # model when the user explicitly asks a follow-up.
    context = history if follow_up else ()
    prior = {text.strip().lower() for text in history[1::2]}
    for _ in range(3):
        text = reply(model, tok, question, context, temperature)
        if temperature <= 0 or (text.strip() and text.strip().lower() not in prior):
            break
    return text


if __name__ == "__main__":
    torch.set_num_threads(2)
    model, tok = load(sys.argv[1] if len(sys.argv) > 1 else ".")
    history = []
    print("Use /follow for context, /code for exact decoding, /new to reset or /quit to exit.")
    while True:
        prompt = input("You: ")
        if prompt == "/quit":
            break
        if prompt == "/new":
            history = []
            continue
        try:
            follow_up = prompt.startswith("/follow ")
            code = prompt.startswith("/code ")
            if follow_up or code:
                prompt = prompt.split(" ", 1)[1]
            answer = chat_reply(model, tok, prompt, history, 0.0 if code else 0.60, follow_up)
            print("LANZA:", answer)
            history = (history + [prompt, answer])[-4:]
        except ValueError as error:
            print(error)
