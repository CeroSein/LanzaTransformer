"""LANZA portable launcher. All paths are relative to this file."""
from pathlib import Path
import sys
import hashlib
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parent
MODELS = ROOT / "model"
ACTIVE = MODELS / "active.txt"
print("LANZA  |  Local CPU chat\nLoading portable Python and PyTorch...", flush=True)
import torch
sys.path.insert(0, str(ROOT / "src" / "language"))
from respond import LanzaModel, LanzaTokenizer, chat_reply, load

torch.set_num_threads(2)


def install(archive):
    # Accept only the two data files from the user's own Colab export.
    with ZipFile(archive) as z:
        for name, limit in [("best.pt", 100000000), ("tokenizer.json", 2500000)]:
            if z.getinfo(name).file_size > limit:
                raise ValueError("Unexpected file size. Choose the LANZA model export.")
        data = z.read("best.pt")
        vocab = z.read("tokenizer.json")
    import io
    state = torch.load(io.BytesIO(data), map_location="cpu", weights_only=True)
    expected = dict(vocab_size=6144, embed_size=384, num_heads=8, num_layers=8, context=256)
    if state.get("config") != expected or state.get("vocab_hash") != hashlib.sha256(vocab).hexdigest():
        raise ValueError("The model or vocabulary does not match the 19M LANZA configuration.")
    if state.get("pilot") or state.get("step") in (1, 2):
        raise ValueError("Test checkpoints are not full training runs.")
    folder = MODELS / ("LANZA19-" + hashlib.sha256(data).hexdigest()[:16])
    folder.mkdir(parents=True, exist_ok=True)
    (folder / "best.pt").write_bytes(data)
    (folder / "tokenizer.json").write_bytes(vocab)
    model, tok = load(folder)
    if tok.vocab_size() != 6144:
        raise ValueError("Incorrect tokenizer size.")
    with torch.inference_mode():
        assert torch.isfinite(model(torch.tensor([[2, 5, 6]]))).all()
    temporary = ACTIVE.with_suffix(".tmp")
    temporary.write_text(folder.name, encoding="ascii")
    temporary.replace(ACTIVE)
    print("19M model installed and selected. You can now start RUN_LANZA.bat.")


def legacy_reply(model, tok, question):
    system = "You are a helpful, witty, subtly tsundere AI. Be accurate, natural and concise."
    ids = tok.encode(f"<|bos|><|system|>{system}<|user|>{question}<|assistant|>")
    result = []
    with torch.inference_mode():
        for _ in range(80):
            scores = model(torch.tensor([ids[-256:]]))[0, -1].float()
            scores[[0, 1, 2, 4, 5, 6]] = -torch.inf
            top, indices = scores.topk(30)
            token = int(indices[torch.multinomial((top / 0.75).softmax(0), 1)].item())
            if token == 3:
                break
            result.append(token)
            ids.append(token)
    return tok.decode(result)


def main():
    if "--import" in sys.argv:
        path = sys.argv[2] if len(sys.argv) > 2 and sys.argv[2] else input("Drag your Colab ZIP here and press Enter: ")
        install(Path(path.strip().strip('"')))
        return

    modern = ACTIVE.exists() and "--legacy" not in sys.argv
    if modern:
        folder = MODELS / ACTIVE.read_text(encoding="ascii").strip()
        if folder.resolve().parent != MODELS.resolve():
            raise ValueError("Invalid model location.")
        model, tok = load(folder)
        print("LANZA 19M ready. Use /code for code, /follow for a follow-up, /new to reset.")
    else:
        folder = MODELS / "Legacy"
        if not (folder / "lanza-chat.pt").is_file():
            print("No model installed. Drag your LANZA 19M export ZIP onto IMPORT_MODEL.bat.")
            print("See README.md for training and legacy model instructions.")
            sys.exit(1)
        state = torch.load(folder / "lanza-chat.pt", map_location="cpu", weights_only=True)
        model = LanzaModel()
        model.load_state_dict(state["model"])
        model.eval()
        tok = LanzaTokenizer(folder / "tokenizer.json")
        print("LANZA 8.44M | Earlier experimental model. Its answers can be unreliable.")
        print("For the 19M version, drag your Colab model ZIP onto IMPORT_MODEL.bat.")
    print("Type /quit to exit. Chats stay in memory only.")
    if "--check" in sys.argv:
        with torch.inference_mode():
            output = model(torch.tensor([[2,5,6]]))
            assert output.shape[-1] == tok.vocab_size() and torch.isfinite(output).all()
        if Path(sys.executable).resolve().parent == ROOT / "runtime":
            assert all(Path(p).resolve().is_relative_to(ROOT) for p in sys.path)
        print("Offline runtime and model check passed:", sum(p.numel() for p in model.parameters()))
        return
    history = []
    while True:
        question = input("\nYou > ").strip()
        if question.lower() in ("/quit", "exit", "quit"):
            break
        if question == "/new":
            history = []
            print("New conversation.")
            continue
        if not question:
            continue
        try:
            if modern:
                follow = question.startswith("/follow ")
                code = question.startswith("/code ")
                if follow or code:
                    question = question.split(" ", 1)[1]
                answer = chat_reply(model, tok, question, history, 0.0 if code else 0.60, follow)
                history = (history + [question, answer])[-4:]
            else:
                answer = legacy_reply(model, tok, question)
            print("LANZA >", answer)
        except ValueError as error:
            print(error)


if __name__ == "__main__":
    try:
        main()
    except (KeyboardInterrupt, EOFError):
        pass
    except Exception as error:
        print("LANZA could not continue:", error)
        sys.exit(1)