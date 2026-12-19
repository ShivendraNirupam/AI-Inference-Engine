import subprocess
import sys
from transformers import AutoTokenizer

exe, gguf, hf = sys.argv[1:4]
tok = AutoTokenizer.from_pretrained(hf)
tests = [
    "The capital of France is", "Hello, world! How are you?", "I'm sure they've said we'll go.",
    "x = 3.14159 * (y + 42)", "  two spaces\n\n\tand a tab  ", "line one\nline two\r\n\r\nend",
    "for (int i = 0; i < n; ++i) { sum += a[i]; }", "café naïve résumé", "नमस्ते दुनिया", "你好,世界", "🙂 ok",
]
bad = 0
for t in tests:
    with open("tok_test.txt", "wb") as f:
        f.write(t.encode("utf-8"))
    run = subprocess.run([exe, gguf, "tok_test.txt"], capture_output=True, text=True, check=True)
    mine = [int(x) for x in run.stdout.split()]
    ok = mine == tok.encode(t, add_special_tokens=False)
    bad += not ok
    print("ok  " if ok else "DIFF", ascii(t))
print("PASS" if bad == 0 else f"{bad} different")