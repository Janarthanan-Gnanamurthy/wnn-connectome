"""Replace gru_engine.c inside a submission zip (same weights / solution.py) and note it in BUILD_INFO.txt.
usage: python swap_engine.py IN.zip ENGINE.c OUT.zip [--define NAME ...]   (--define prepends '#define NAME 1', tests only)"""
import hashlib
import sys
import zipfile
from pathlib import Path

src, eng, dst = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
defs = [sys.argv[i + 1] for i, a in enumerate(sys.argv) if a == "--define"]
code = "".join(f"#define {d} 1\n" for d in defs) + eng.read_text()
md5 = hashlib.md5(code.encode()).hexdigest()
with zipfile.ZipFile(src) as zi, zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as zo:
    for it in zi.infolist():
        data = zi.read(it.filename)
        if it.filename == "gru_engine.c":
            data = code.encode()
        elif it.filename == "BUILD_INFO.txt":
            data += f"\ngru_engine.c replaced by {eng.name}{' + ' + ','.join(defs) if defs else ''} (md5 {md5})\n".encode()
        zo.writestr(it, data)
print(f"wrote {dst} ({dst.stat().st_size} bytes), engine md5 {md5}")
