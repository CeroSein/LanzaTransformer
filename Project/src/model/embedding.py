import torch
import torch.nn as nn

vocab_size = 4000
embed_size = 256

embedding = nn.Embedding(vocab_size, embed_size)

token_ids = torch.tensor([344, 831, 14])
vectors = embedding(token_ids)

print("Shape:", vectors.shape)
print("First 5 numbers of 'def':", vectors[0][:5])