"""Download and SHA-256 verify the 15 ens_cv5_slsqp_check checkpoints from a private GitHub Release.

Environment variables (all optional if passed as CLI args):
  WEIGHTS_REPO      Private GitHub repo in 'owner/name' format
  WEIGHTS_TAG       Release tag (default: v1.0-ens-cv5-slsqp)
  WEIGHTS_GH_TOKEN  Read-only fine-grained PAT (Contents: Read-only on WEIGHTS_REPO),
                    typically injected via a GitHub Codespaces secret.
  WEIGHTS_DIR       Destination directory (default: deploy/weights)

Never prints or logs WEIGHTS_GH_TOKEN.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import urllib.error
import urllib.request
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = REPO_ROOT / "docs" / "bonus" / "weights_manifest.json"


def sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def github_api_json(url: str, token: str) -> dict:
    req = urllib.request.Request(
        url,
        headers={
            "Accept": "application/vnd.github+json",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "tagtree-dico-nli-downloader",
        },
    )
    with urllib.request.urlopen(req, timeout=60) as resp:
        return json.loads(resp.read().decode("utf-8"))


def download_asset(asset_api_url: str, token: str, dest: Path) -> None:
    tmp = dest.with_suffix(dest.suffix + ".part")
    req = urllib.request.Request(
        asset_api_url,
        headers={
            "Accept": "application/octet-stream",
            "Authorization": f"Bearer {token}",
            "X-GitHub-Api-Version": "2022-11-28",
            "User-Agent": "tagtree-dico-nli-downloader",
        },
    )
    with urllib.request.urlopen(req, timeout=600) as resp, tmp.open("wb") as out:
        while True:
            chunk = resp.read(1 << 20)
            if not chunk:
                break
            out.write(chunk)
    tmp.replace(dest)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Download & verify private DiCo-NLI ensemble weights.")
    p.add_argument("--repo", default=os.getenv("WEIGHTS_REPO", ""), help="owner/repo (private)")
    p.add_argument("--tag", default=os.getenv("WEIGHTS_TAG", "v1.0-ens-cv5-slsqp"))
    p.add_argument("--out-dir", type=Path, default=Path(os.getenv("WEIGHTS_DIR", str(REPO_ROOT / "deploy" / "weights"))))
    p.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    p.add_argument("--only-shard", choices=["deberta", "roberta", "modernbert"], default=None)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    manifest = json.loads(args.manifest.read_text(encoding="utf-8"))
    out_dir: Path = args.out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    wanted = [
        f for f in manifest["files"]
        if args.only_shard is None or f["backbone_key"] == args.only_shard
    ]

    # Check what is already present and valid before requiring network/token
    missing = []
    for entry in wanted:
        dest = out_dir / entry["release_asset_name"]
        if dest.exists() and sha256_file(dest).lower() == entry["sha256"].lower():
            print(f"[cached] {entry['release_asset_name']} (sha256 OK)", flush=True)
        else:
            missing.append(entry)

    if not missing:
        print(f"All {len(wanted)} checkpoints are already present and verified in {out_dir}.")
        return

    token = os.getenv("WEIGHTS_GH_TOKEN", "").strip()
    if not args.repo:
        print("ERROR: WEIGHTS_REPO (or --repo) is not set.", file=sys.stderr)
        sys.exit(1)
    if not token:
        print(
            "ERROR: WEIGHTS_GH_TOKEN is not set. Add a read-only fine-grained PAT "
            "as a GitHub Codespaces secret named WEIGHTS_GH_TOKEN.",
            file=sys.stderr,
        )
        sys.exit(1)

    release_url = f"https://api.github.com/repos/{args.repo}/releases/tags/{args.tag}"
    try:
        release = github_api_json(release_url, token)
    except urllib.error.HTTPError as exc:
        print(f"ERROR: GitHub API returned HTTP {exc.code} for {args.repo}@{args.tag}.", file=sys.stderr)
        sys.exit(1)

    assets_by_name = {a["name"]: a["url"] for a in release.get("assets", [])}
    for entry in missing:
        name = entry["release_asset_name"]
        if name not in assets_by_name:
            print(f"ERROR: Asset '{name}' not found in release {args.repo}@{args.tag}.", file=sys.stderr)
            sys.exit(1)
        dest = out_dir / name
        print(f"[download] {name} ({entry['size_mb']} MB)...", flush=True)
        download_asset(assets_by_name[name], token, dest)
        actual = sha256_file(dest).lower()
        if actual != entry["sha256"].lower():
            dest.unlink(missing_ok=True)
            print(
                f"ERROR: SHA-256 mismatch for {name}! Expected {entry['sha256']}, got {actual}.",
                file=sys.stderr,
            )
            sys.exit(1)
        print(f"[verified] {name} sha256={actual[:12]}...", flush=True)

    print(f"Successfully downloaded and verified {len(missing)}/{len(wanted)} checkpoints in {out_dir}.")


if __name__ == "__main__":
    main()
