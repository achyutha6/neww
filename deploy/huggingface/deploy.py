"""Create (or update) a Docker Hugging Face Space and upload this project to it.

    set HF_TOKEN=hf_xxx            (PowerShell: $env:HF_TOKEN="hf_xxx")
    python deploy/huggingface/deploy.py --space <username>/hbu-tea-assistant [--private]

Optional: --anthropic-secret copies ANTHROPIC_API_KEY from your environment into the Space
secrets so the deployed app can use Claude as its VLM.
Prints the public URL: https://huggingface.co/spaces/<username>/<space>
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
IGNORE = [
    ".venv/*",
    ".git/*",
    "**/__pycache__/*",
    "*.pyc",
    ".pytest_cache/*",
    ".ruff_cache/*",
    ".coverage",
    "htmlcov/*",
    "outputs/*",
    "models/*",
    "data/datasets/*",
    "data/samples/*",
    "data/labeled/*",
    ".env",
    "*.log",
    "README.md",
    "Human_Behaviour_Understanding_Phase_Prompts.md",
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--space", required=True, help="<username>/<space-name>")
    ap.add_argument("--private", action="store_true")
    ap.add_argument("--anthropic-secret", action="store_true")
    args = ap.parse_args()
    token = os.environ.get("HF_TOKEN")
    if not token:
        print("HF_TOKEN is not set. Create a write token at https://huggingface.co/settings/tokens")
        return 2
    from huggingface_hub import HfApi

    api = HfApi(token=token)
    api.create_repo(args.space, repo_type="space", space_sdk="docker", private=args.private, exist_ok=True)
    api.upload_folder(
        folder_path=str(ROOT),
        repo_id=args.space,
        repo_type="space",
        ignore_patterns=IGNORE,
        commit_message="Deploy HBU tea assistant",
    )
    api.upload_file(
        path_or_fileobj=str(ROOT / "deploy" / "huggingface" / "README.md"),
        path_in_repo="README.md",
        repo_id=args.space,
        repo_type="space",
        commit_message="Space card",
    )
    api.upload_file(
        path_or_fileobj=str(ROOT / "README.md"),
        path_in_repo="docs/PROJECT_README.md",
        repo_id=args.space,
        repo_type="space",
        commit_message="Project README",
    )
    if args.anthropic_secret:
        key = os.environ.get("ANTHROPIC_API_KEY")
        if not key:
            print("--anthropic-secret given but ANTHROPIC_API_KEY is not set; skipping the secret")
        else:
            api.add_space_secret(args.space, "ANTHROPIC_API_KEY", key)
    print(f"Deployed. Build logs and app: https://huggingface.co/spaces/{args.space}")
    print(f"Direct app URL (after the build finishes): https://{args.space.replace('/', '-').lower()}.hf.space")
    return 0


if __name__ == "__main__":
    sys.exit(main())
