import torch
import torch.nn as nn

from attention import Block


class LanzaModel(nn.Module):
    def __init__(self, vocab_size=4000, embed_size=256, num_heads=8,
                 num_layers=8, context=256):
        super().__init__()
        self.context = context
        self.token_embedding = nn.Embedding(vocab_size, embed_size)
        self.position_embedding = nn.Embedding(context, embed_size)
        self.blocks = nn.ModuleList(
            [Block(embed_size, num_heads) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(embed_size)
        self.output = nn.Linear(embed_size, vocab_size)

    def forward(self, token_ids):
        length = token_ids.shape[1]
        positions = torch.arange(length, device=token_ids.device)

        x = self.token_embedding(token_ids) + self.position_embedding(positions)
        for block in self.blocks:
            x = block(x)
        return self.output(self.final_norm(x))


if __name__ == "__main__":
    model = LanzaModel()
    ids = torch.randint(0, 4000, (2, 10))
    logits = model(ids)

    total = sum(p.numel() for p in model.parameters())
    print("Logits shape:", logits.shape)
    print("Total parameters:", total)