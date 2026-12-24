"""Upload the demo to a CPU Hugging Face Space (needs a Hugging Face PRO account).

    hf auth login                                   # once
    python deploy/deploy_space.py --dry-run         # list the files, upload nothing
    python deploy/deploy_space.py                   # create or update <you>/gpt2-cuda
    python deploy/deploy_space.py --private         # only you can see it

Only the files in FILES are uploaded.
"""
import argparse
from pathlib import Path
import shutil
import tempfile

from huggingface_hub import HfApi

ROOT = Path(__file__).resolve().parents[1]

# path in the Space -> path (or glob) in this repo
FILES = {
    "README.md": "deploy/README.md",
    "requirements.txt": "deploy/requirements.txt",
    "app.py": "app.py",
    "calculator.py": "calculator.py",
    "gpt2_cuda/": "gpt2_cuda/*.py",
    "benchmarks/results/": "benchmarks/results/*.png",
    "benchmarks/results/e2e.csv": "benchmarks/results/e2e.csv",
}


def stage(dest):
    """Copy everything the Space needs into dest."""
    for target, source in FILES.items():
        matches = sorted(ROOT.glob(source))
        if not matches:
            raise FileNotFoundError(source)
        for path in matches:
            out = Path(dest) / target / path.name if target.endswith("/") else Path(dest) / target
            out.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(path, out)
    return sorted(p for p in Path(dest).rglob("*") if p.is_file())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", default="gpt2-cuda", help="Space name")
    ap.add_argument("--private", action="store_true", help="create the Space as private")
    ap.add_argument("--dry-run", action="store_true", help="list the files without uploading")
    args = ap.parse_args()

    with tempfile.TemporaryDirectory() as tmp:
        for path in stage(tmp):
            print(f"{path.stat().st_size:>8}  {path.relative_to(tmp)}")
        if args.dry_run:
            return
        api = HfApi()
        repo_id = f"{api.whoami()['name']}/{args.name}"
        api.create_repo(repo_id, repo_type="space", space_sdk="gradio", private=args.private, exist_ok=True)
        api.upload_folder(repo_id=repo_id, repo_type="space", folder_path=tmp, commit_message="Deploy demo")
        print(f"\nhttps://huggingface.co/spaces/{repo_id}")


if __name__ == "__main__":
    main()
