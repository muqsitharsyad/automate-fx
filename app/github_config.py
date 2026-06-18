"""
Helpers for resolving GitHub repository settings.
"""
from __future__ import annotations

import os
import subprocess
from pathlib import Path


PLACEHOLDER_VALUES = {
    "",
    "your_github_token_here",
    "your_github_username_here",
    "your_repo_name_here",
    "your_owner_here",
    "your_repository_here",
}


def clean_github_value(value: str | None) -> str:
    """Return an empty string for unset/template GitHub configuration values."""
    cleaned = (value or "").strip().strip('"').strip("'")
    if cleaned.lower() in PLACEHOLDER_VALUES:
        return ""
    return cleaned


def split_owner_repo(owner: str, repo: str) -> tuple[str, str]:
    """Support either GITHUB_USERNAME + GITHUB_REPO or GITHUB_REPO=owner/repo."""
    owner = clean_github_value(owner)
    repo = clean_github_value(repo)

    if "/" in repo:
        repo_owner, repo_name = repo.split("/", 1)
        owner = owner or clean_github_value(repo_owner)
        repo = clean_github_value(repo_name.removesuffix(".git"))

    return owner, repo


def infer_repo_from_git_remote(root_dir: str | Path | None = None) -> tuple[str, str]:
    """Infer owner/repo from the local origin remote when available."""
    try:
        result = subprocess.run(
            ["git", "remote", "get-url", "origin"],
            cwd=Path(root_dir) if root_dir else None,
            capture_output=True,
            text=True,
            check=True,
        )
        remote = result.stdout.strip().removesuffix(".git")
        if "github.com/" not in remote:
            return "", ""

        path = remote.split("github.com/", 1)[1].strip("/")
        if ":" in path and "/" in path:
            path = path.split(":", 1)[1]
        owner, repo = path.split("/", 1)
        return split_owner_repo(owner, repo)
    except Exception:
        return "", ""


def resolve_github_config(
    settings: object | None = None,
    root_dir: str | Path | None = None,
) -> tuple[str, str, str]:
    """Resolve GitHub owner, repo, and token from settings/env/git remote."""
    inferred_owner, inferred_repo = infer_repo_from_git_remote(root_dir)

    settings_owner = clean_github_value(getattr(settings, "GITHUB_USERNAME", ""))
    settings_repo = clean_github_value(getattr(settings, "GITHUB_REPO", ""))
    settings_token = clean_github_value(getattr(settings, "GITHUB_TOKEN", ""))

    env_owner = clean_github_value(os.getenv("GITHUB_USERNAME", ""))
    env_repo = clean_github_value(os.getenv("GITHUB_REPO", ""))
    env_token = clean_github_value(os.getenv("GITHUB_TOKEN", ""))

    owner = settings_owner or env_owner or inferred_owner
    repo = settings_repo or env_repo or inferred_repo
    owner, repo = split_owner_repo(owner, repo)
    token = settings_token or env_token

    return owner, repo, token
