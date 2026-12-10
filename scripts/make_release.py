"""Bump the version, then commit, tag and push it, so the release workflow publishes a GitHub release.

Pass the part of the version to bump: patch (0.21.0 to 0.21.1), minor (0.21.0 to 0.22.0)
or major (0.21.0 to 1.0.0). Run it from the repository root, on an up-to-date main
with no uncommitted changes:

    make release BUMP=patch

uv bumps pyproject.toml and uv.lock. This script copies the new version into
constants.py, because the deployed API reads it from there, and regenerates
docs/openapi.json, which shows the version. If the tests fail, the edits are
undone and nothing is committed.
"""

import os
import re
import subprocess
import sys
from pathlib import Path

PROJECT_ROOT = Path(__file__).parent.parent
CONSTANTS_PATH = PROJECT_ROOT / "constants.py"
CHANGED_FILES = ["pyproject.toml", "uv.lock", "constants.py", "docs/openapi.json"]
BUMPS = ("patch", "minor", "major")


def run(*args: str, env: dict[str, str] | None = None) -> str:
    result = subprocess.run(args, cwd=PROJECT_ROOT, env=env, check=True, capture_output=True, text=True)
    return result.stdout.strip()


def fail(message: str) -> None:
    print(f"Release stopped. {message}", file=sys.stderr)
    sys.exit(1)


def check_repo() -> None:
    if run("git", "branch", "--show-current") != "main":
        fail("Switch to the main branch first.")
    if run("git", "status", "--porcelain"):
        fail("Commit or stash your changes first.")
    run("git", "fetch", "origin", "main")
    if run("git", "rev-parse", "HEAD") != run("git", "rev-parse", "origin/main"):
        fail("Your main differs from GitHub. Pull or push first.")


def bump_version(bump: str) -> str:
    # The Makefile sets UV_FROZEN, which would stop uv from updating uv.lock to the new version.
    env = {k: v for k, v in os.environ.items() if k != "UV_FROZEN"}
    version = run("uv", "version", "--bump", bump, "--no-sync", "--short", env=env)
    text = CONSTANTS_PATH.read_text()
    new_text, count = re.subn(r'^API_VERSION = ".*"$', f'API_VERSION = "{version}"', text, flags=re.MULTILINE)
    if count != 1:
        fail("Could not find API_VERSION in constants.py.")
    CONSTANTS_PATH.write_text(new_text)
    return version


def main() -> None:
    if len(sys.argv) != 2 or sys.argv[1] not in BUMPS:
        fail(f"Pass one of: {', '.join(BUMPS)}. For example: make release BUMP=patch")
    bump = sys.argv[1]

    check_repo()
    version = bump_version(bump)
    tag = f"v{version}"
    print(f"Bumped to {version}. Running checks...")

    try:
        run("uv", "run", "python", "-m", "scripts.make_openapi")
        run("uv", "run", "pytest", "-q")
    except subprocess.CalledProcessError as error:
        run("git", "checkout", "--", *CHANGED_FILES)
        print(error.stdout, error.stderr, sep="\n", file=sys.stderr)
        fail("Checks failed, so the version bump was undone.")

    run("git", "add", *CHANGED_FILES)
    run("git", "commit", "-m", f"Bump version to {version}")
    run("git", "tag", tag)
    run("git", "push", "origin", "main")
    run("git", "push", "origin", tag)
    print(f"Pushed {tag}. GitHub will publish the release in a minute or two.")


if __name__ == "__main__":
    main()
