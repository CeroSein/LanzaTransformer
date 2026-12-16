# Checks that the model cannot see future tokens.
# Idea: change the LAST token. The outputs before it must stay the same.

import sys
from pathlib import Path

import torch

# Tell Python where attention.py is, so we can import our Block
sys.path.append(str(Path(__file__).resolve().parents[1] / "src" / "model"))
from attention import Block

block = Block(embed_size=256, num_heads=8)
block.eval()  # testing mode, not training

# A fake sentence: 1 sentence, 5 tokens, 256 numbers each
original = torch.randn(1, 5, 256)

# Copy it and replace only the 5th token (counting starts at 0, so index 4)
changed = original.clone()
changed[0, 4] = torch.randn(256)

with torch.no_grad():  # we are not training, so no need to track gradients
    out1 = block(original)
    out2 = block(changed)

# [0, :4] means the first 4 tokens. [0, 4] means the 5th token.
past_same = torch.allclose(out1[0, :4], out2[0, :4], atol=1e-5)
last_same = torch.allclose(out1[0, 4], out2[0, 4], atol=1e-5)

print("First 4 outputs unchanged:", past_same)
print("5th output unchanged:     ", last_same)

if past_same and not last_same:
    print("PASS: the mask works, no peeking at the future.")
else:
    print("FAIL: something is wrong.")
