import torch
import torch.nn as nn


class Block(nn.Module):
    def __init__(self, embed_size, num_heads):
        super().__init__()
        self.norm1 = nn.LayerNorm(embed_size)
        self.attention = nn.MultiheadAttention(embed_size, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(embed_size)
        self.feed_forward = nn.Sequential(
            nn.Linear(embed_size, 4 * embed_size),
            nn.GELU(),
            nn.Linear(4 * embed_size, embed_size),
        )

    def forward(self, x):
        length = x.shape[1]
        mask = torch.triu(torch.ones(length, length, device=x.device), diagonal=1).bool()

        y = self.norm1(x)
        out, _ = self.attention(y, y, y, attn_mask=mask, need_weights=False)
        x = x + out
        x = x + self.feed_forward(self.norm2(x))
        return x


if __name__ == "__main__":
    block = Block(embed_size=256, num_heads=8)
    x = torch.randn(1, 3, 256)
    print("Input shape: ", x.shape)
    print("Output shape:", block(x).shape)