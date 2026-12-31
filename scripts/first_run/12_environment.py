"""Record the software and hardware behind the results, for the paper's reproducibility statement.

    py scripts/first_run/12_environment.py

Writes requirements-lock.txt (exact versions of the Python packages the code uses) and
scores/environment.json (Python, packages, Ollama and its Bespoke model, CPU, Git
state). It reads versions only: it loads no model and changes nothing else.
"""
import argparse
import importlib.metadata as metadata
import json
import platform
import subprocess
import sys
import urllib.request
from datetime import datetime, timezone
from pathlib import Path

# Packages the code imports, plus the ones that decide how text is tokenized and scored.
PACKAGES = ("torch", "transformers", "tokenizers", "safetensors", "huggingface_hub", "datasets", "numpy",
            "scipy", "scikit-learn", "pandas", "matplotlib", "Pillow", "PyYAML", "sentencepiece", "protobuf",
            "streamlit", "pytest")
OLLAMA_MODEL = "bespoke-minicheck:ctx8k"


def versions() -> dict[str, str]:
    found = {}
    for name in PACKAGES:
        try:
            found[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            continue
    return found


def ollama(base: str = "http://localhost:11434") -> dict[str, str]:
    """Ollama's version and the digest of the Bespoke model it serves, or why they are missing."""
    try:
        with urllib.request.urlopen(f"{base}/api/version", timeout=5) as response:
            out = {"version": json.loads(response.read())["version"]}
        with urllib.request.urlopen(f"{base}/api/tags", timeout=5) as response:
            models = json.loads(response.read())["models"]
    except OSError as error:
        return {"error": f"Ollama not reachable ({type(error).__name__})"}
    match = next((m for m in models if m["name"] == OLLAMA_MODEL), None)
    if match:
        out |= {"model": OLLAMA_MODEL, "digest": match["digest"],
                "quantization": match.get("details", {}).get("quantization_level", "")}
    return out


def git_state() -> dict[str, object]:
    def run(*args: str) -> str:
        return subprocess.run(["git", *args], capture_output=True, text=True, check=False).stdout.strip()

    return {"branch": run("branch", "--show-current"), "commit": run("rev-parse", "HEAD"),
            "uncommitted_files": len(run("status", "--porcelain").splitlines())}


def lock_lines(found: dict[str, str]) -> list[str]:
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%d")
    return [f"# Exact versions of the first run, the pipeline in scripts/first_run/ (Python {platform.python_version()}, {stamp}).",
            "# The second-round analyses in scripts/revised_analysis/ list their own versions in its README.md.",
            "# Written by scripts/first_run/12_environment.py. CPU builds; a GPU build of torch differs only in its suffix.",
            *[f"{name}=={version}" for name, version in sorted(found.items(), key=lambda item: item[0].lower())],
            ""]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, default=Path("scores/environment.json"))
    parser.add_argument("--lock", type=Path, default=Path("requirements-lock.txt"))
    args = parser.parse_args()
    found = versions()
    record = {
        "recorded_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "processor": platform.processor(),
        "packages": found,
        "ollama": ollama(),
        "git": git_state(),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(record, indent=2), encoding="utf-8")
    args.lock.write_text("\n".join(lock_lines(found)), encoding="utf-8")
    print(args.out)
    print(args.lock)


if __name__ == "__main__":
    main()
