import sys
import numpy as np
from datasets import load_dataset
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
rows = load_dataset("Salesforce/wikitext", "wikitext-2-raw-v1", split="test")["text"]
ids = tok.encode("".join(rows[:400]))[:2048]
np.array(ids, dtype=np.int32).tofile("tokens.bin")
print("saved", len(ids), "tokens")