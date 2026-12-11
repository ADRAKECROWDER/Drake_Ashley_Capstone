"""Run local contracts before the required hosted AWS pipeline."""
import subprocess,sys
from pathlib import Path
root=Path(__file__).resolve().parent
result=subprocess.run([sys.executable,'-m','unittest','discover','-s','tests','-v'],cwd=root)
raise SystemExit(result.returncode)
