import importlib, os, pathlib, subprocess, sys

REPO = "https://github.com/Arshil-Github/Implementation3DGS.git"
SCRIPT = "smoke.py"

def sh(*cmd, **kw):
    subprocess.run(cmd, check=True, **kw)

sh("git", "clone", "--depth", "1", REPO, "/tmp/repo")
sh("git", "-C", "/tmp/repo", "log", "-1", "--oneline")
sh(sys.executable, "-m", "pip", "install", "-q", "gsplat==1.5.3")

# gsplat 1.5.3 hardcodes C++17; newer PyTorch needs C++20
importlib.invalidate_caches()
root = pathlib.Path(importlib.util.find_spec("gsplat").origin).parent
backend = root / "cuda" / "_backend.py"
backend.write_text(backend.read_text().replace("-std=c++17", "-std=c++20"))

sh(sys.executable, SCRIPT, cwd="/tmp/repo",
   env={**os.environ, "CUDA_VISIBLE_DEVICES": "0"})