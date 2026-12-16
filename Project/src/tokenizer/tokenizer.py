
from pathlib import Path
from tokenizers import Tokenizer


ROOT = Path(__file__).resolve().parents[2]
TOKENIZER_PATH = ROOT / "artifacts" / "tokenizer" / "tokenizer.json"


class LanzaTokenizer:
    def __init__(self, tokenizer_path=TOKENIZER_PATH):
        if not tokenizer_path.exists():
            raise FileNotFoundError(
                f"LANZA tokenizer not found: {tokenizer_path}"
            )

        self.tokenizer = Tokenizer.from_file(str(tokenizer_path))

    def encode(self, text):
        """Convert text into token IDs."""
        if not isinstance(text, str):
            raise TypeError("Input must be a string.")

        return self.tokenizer.encode(text).ids

    def decode(self, token_ids):
        """Convert token IDs back into readable text."""
        return self.tokenizer.decode(token_ids)

    def vocab_size(self):
        return self.tokenizer.get_vocab_size()

    def token_to_id(self, token):
        return self.tokenizer.token_to_id(token)

    def id_to_token(self, token_id):
        return self.tokenizer.id_to_token(token_id)


if __name__ == "__main__":
    lanza = LanzaTokenizer()

    original_text = "def add(a, b):\n    return a + b"

    token_ids = lanza.encode(original_text)
    decoded_text = lanza.decode(token_ids)

    print("Vocabulary size:", lanza.vocab_size())
    print("Original text:", original_text)
    print("Token IDs:", token_ids)
    print("Decoded text:", decoded_text)

    assert original_text == decoded_text

    print("\nTokenizer test passed!")
