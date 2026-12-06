"""
One-command Hugging Face Hub upload script for improved Looped-TTC-v2 Korean LLMs:
  - hyperclovax : alifejon/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated (v2, +0.79%p Mean, -22% OOD Ko-PPL)
  - kanana      : alifejon/kanana-1.5-2.1b-looped-ttc-v2 (v2, +2.34%p Mean, +10.0%p ARC-E, 80.1% KoBEST)

Requires a Hugging Face access token with WRITE permissions:
    HF_TOKEN="hf_..." python3 scripts/upload_to_hf.py --model all
"""

import argparse
import os
from huggingface_hub import HfApi

TARGETS = {
    "hyperclovax": {
        "repo_id": "alifejon/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated",
        "stage_dir": "hf_upload/HyperCLOVA-X-SEED-0.5B-Looped-TTC-Gated",
        "msg": "Update to v2: KL-Anchored Selective-Gate Looped Transformer (+0.79%p Mean, +1.5%p KMMLU, +2.0%p ARC-E, -22% OOD Ko-PPL)",
    },
    "kanana": {
        "repo_id": "alifejon/kanana-1.5-2.1b-looped-ttc-v2",
        "stage_dir": "hf_upload/kanana-1.5-2.1b-looped-ttc-v2",
        "msg": "Upload Kanana-1.5-2.1B Looped-TTC-v2 (KL-Anchored SelectiveLoopGate, +0.59% params, +2.34%p Mean, +10.0%p ARC-E, 80.08% KoBEST)",
    },
}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, default="all", choices=["hyperclovax", "kanana", "all"])
    args = parser.parse_args()

    api = HfApi()
    me = api.whoami()
    role = (me.get("auth") or {}).get("accessToken", {}).get("role")
    print(f"Authenticated as: {me.get('name')} (token role={role})")
    if role == "read":
        raise PermissionError("Current Hugging Face token is read-only. Please provide a Write HF_TOKEN.")

    keys = ["hyperclovax", "kanana"] if args.model == "all" else [args.model]
    for k in keys:
        t = TARGETS[k]
        if not os.path.isdir(t["stage_dir"]):
            raise FileNotFoundError(f"Staged directory not found: {t['stage_dir']}")
        url = api.create_repo(repo_id=t["repo_id"], repo_type="model", exist_ok=True, private=False)
        print(f"\nUploading {k} -> {url}")
        res = api.upload_folder(
            folder_path=t["stage_dir"],
            repo_id=t["repo_id"],
            repo_type="model",
            commit_message=t["msg"],
        )
        print(f"Done: {res}")


if __name__ == "__main__":
    main()
