"""
One-command Hugging Face Hub upload script for HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated.

Requires a Hugging Face access token with WRITE permissions:
    huggingface-cli login   # or: hf auth login
Then run:
    python3 scripts/upload_to_hf.py
"""

import os
from huggingface_hub import HfApi

REPO_ID = "alifejon/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated"
STAGE_DIR = "hf_upload/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated"


def main():
    if not os.path.isdir(STAGE_DIR):
        raise FileNotFoundError(f"Staged model directory not found: {STAGE_DIR}")
    api = HfApi()
    me = api.whoami()
    role = (me.get("auth") or {}).get("accessToken", {}).get("role")
    print(f"Authenticated as: {me.get('name')} (token role={role})")
    if role == "read":
        raise PermissionError(
            "Current Hugging Face token is read-only. "
            "Please run `huggingface-cli login` with a Write token and retry."
        )
    url = api.create_repo(repo_id=REPO_ID, repo_type="model", exist_ok=True, private=False)
    print(f"Repository ready: {url}")
    res = api.upload_folder(
        folder_path=STAGE_DIR,
        repo_id=REPO_ID,
        repo_type="model",
        commit_message="Update to v2: Trust-Region KL-Anchored Selective-Gate Looped Transformer (beats Standard-24L on 5/6 OOD benchmarks, Mean 54.46% -> 55.25%)",
    )
    print(f"Upload complete: {res}")


if __name__ == "__main__":
    main()
