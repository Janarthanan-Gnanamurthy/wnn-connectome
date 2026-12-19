"""final_round: plain substring search in the downloaded site chunks (text only, nothing executed).
usage: jsfind.py DIR before after needle [needle ...]"""
import sys, os, io
sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8", errors="replace")
d, before, after = sys.argv[1], int(sys.argv[2]), int(sys.argv[3]); needles = [n.lower() for n in sys.argv[4:]]
for root, _, files in os.walk(d):
    for fn in sorted(files):
        if not fn.endswith((".js", ".html", ".txt", ".json")) or fn.startswith("lb_") or fn.startswith("jy_") or fn.startswith("nikita"):
            continue
        p = os.path.join(root, fn)
        try:
            s = open(p, encoding="utf-8", errors="replace").read()
        except Exception as e:
            print("READ FAIL", fn, e); continue
        low = s.lower()
        for n in needles:
            i = 0; k = 0
            while True:
                i = low.find(n, i)
                if i < 0 or k >= 4: break
                print(f"--- {fn} @{i} [{n}]: " + s[max(0, i - before): i + len(n) + after].replace("\n", " "))
                i += len(n); k += 1
