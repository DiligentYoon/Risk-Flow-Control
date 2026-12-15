#!/usr/bin/python3 -ISB
"""Isaac Lab 2.3.2 version guard (project adapter template; F-VER-1 support).

Reads installed versions WITHOUT running the research interpreter: it parses
<env-prefix>/lib/python3*/site-packages/*.dist-info/METADATA and the IsaacLab repo VERSION file.
It also reports editable installs (direct_url.json "editable": true), because code they point to
is NOT covered by sealed snapshots (docs/PROTECTED_OPS.md §4).

  /usr/bin/python3 -I -S -B version_guard.py --env-prefix ~/Apps/miniconda3/envs/isaaclab \
      --isaaclab-repo ~/Repos/IsaacLab --lock version_lock.json
Exit 0 = all versions match; 1 = mismatch or missing (blocks runs); 2 = usage error.
"""
import argparse
import glob
import json
import os
import re
import sys


def norm(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def installed(prefix: str) -> dict:
    out = {}
    for d in glob.glob(os.path.join(prefix, "lib", "python3*", "site-packages", "*.dist-info")):
        meta = os.path.join(d, "METADATA")
        if not os.path.isfile(meta):
            continue
        name = version = None
        with open(meta, encoding="utf-8", errors="replace") as f:
            for line in f:
                if line.startswith("Name:"):
                    name = line.split(":", 1)[1].strip()
                elif line.startswith("Version:"):
                    version = line.split(":", 1)[1].strip()
                if name and version or line == "\n":
                    break
        editable = None
        du = os.path.join(d, "direct_url.json")
        if os.path.isfile(du):
            try:
                with open(du, encoding="utf-8") as f:
                    j = json.load(f)
                if j.get("dir_info", {}).get("editable"):
                    editable = j.get("url", "")
            except (OSError, ValueError):
                editable = "unreadable direct_url.json"
        if name and version:
            out[norm(name)] = {"version": version, "editable": editable}
    return out


def guard(lock: dict, have: dict, repo_version: str | None) -> tuple[list, list]:
    problems, warnings = [], []
    want_repo = lock.get("isaaclab_repo_version")
    if want_repo and repo_version != want_repo:
        problems.append(f"IsaacLab repo VERSION {repo_version!r} != locked {want_repo!r}")
    for name, want in lock["distributions"].items():
        got = have.get(norm(name))
        if got is None:
            problems.append(f"{name}: not installed (locked {want})")
        elif got["version"] != want:
            problems.append(f"{name}: installed {got['version']} != locked {want}")
    for name, info in sorted(have.items()):
        if info["editable"]:
            warnings.append(f"{name} is an editable install ({info['editable']}): not covered by sealed snapshots")
    return problems, warnings


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--env-prefix", required=True)
    ap.add_argument("--isaaclab-repo")
    ap.add_argument("--lock", required=True)
    ns = ap.parse_args(argv)
    with open(ns.lock, encoding="utf-8") as f:
        lock = json.load(f)
    repo_version = None
    if ns.isaaclab_repo:
        vp = os.path.join(os.path.expanduser(ns.isaaclab_repo), "VERSION")
        if os.path.isfile(vp):
            with open(vp, encoding="utf-8") as f:
                repo_version = f.read().strip()
    problems, warnings = guard(lock, installed(os.path.expanduser(ns.env_prefix)), repo_version)
    print(json.dumps({"ok": not problems, "problems": problems, "warnings": warnings}, indent=2))
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
