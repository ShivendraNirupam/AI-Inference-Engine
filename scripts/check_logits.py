import sys
import numpy as np
import torch
from transformers import AutoModelForCausalLM, AutoTokenizer

path, ids = sys.argv[1], [int(a) for a in sys.argv[2:]]
tok = AutoTokenizer.from_pretrained(path)
model = AutoModelForCausalLM.from_pretrained(path).float().eval()

with torch.no_grad():
    ref = model(torch.tensor([ids])).logits[0, -1].numpy()

mine = np.fromfile("logits.bin", dtype=np.float32)
assert mine.shape == ref.shape, (mine.shape, ref.shape)

print("prompt:", repr(tok.decode(ids)))
for i in np.argsort(-ref)[:5]:
    print(f"{i:6d}  ref {ref[i]:.4f} mine {mine[i]:.4f} {tok.decode([int(i)])!r}")

print("max difference:", np.abs(ref - mine).max())
print("PASS" if ref.argmax() == mine.argmax() and np.abs(ref - mine).max() < 0.05 else "FAIL")