import sys
from transformers import AutoTokenizer

tok = AutoTokenizer.from_pretrained(sys.argv[1])
args = sys.argv[3:]
if sys.argv[2] == "encode":
    print(*tok.encode(" ".join(args)))
else:
    print(tok.decode([int(a) for a in args]))