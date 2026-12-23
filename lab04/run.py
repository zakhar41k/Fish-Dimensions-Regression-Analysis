from pathlib import Path
from subprocess import run
from sys import argv, executable


def launch(*args):
    run([executable, "-m", *args], check=True)


launch("src.data")
launch("unittest", "discover", "-s", "tests")
if "--full" in argv:
    launch("src.train")
    launch("src.probes")
launch("src.evaluate")
print("\n".join(Path("reports/metrics.md").read_text(encoding="utf8").splitlines()[:5]))
