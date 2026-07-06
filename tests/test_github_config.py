from types import SimpleNamespace

import upload_mt5_training_data
from app.github_config import clean_github_value, resolve_github_config, split_owner_repo


def test_clean_github_value_treats_example_placeholders_as_unset():
    assert clean_github_value("your_github_username_here") == ""
    assert clean_github_value("your_repo_name_here") == ""


def test_split_owner_repo_accepts_full_repo_slug():
    assert split_owner_repo("", "muqsitharsyad/automate-fx") == (
        "muqsitharsyad",
        "automate-fx",
    )


def test_resolve_github_config_falls_back_when_settings_are_placeholders(monkeypatch):
    settings = SimpleNamespace(
        GITHUB_USERNAME="your_github_username_here",
        GITHUB_REPO="your_repo_name_here",
        GITHUB_TOKEN="your_github_token_here",
    )

    monkeypatch.setenv("GITHUB_USERNAME", "real-owner")
    monkeypatch.setenv("GITHUB_REPO", "real-repo")
    monkeypatch.setenv("GITHUB_TOKEN", "real-token")

    assert resolve_github_config(settings) == ("real-owner", "real-repo", "real-token")


def test_cloud_sync_skips_missing_local_pipeline_file(monkeypatch, tmp_path):
    monkeypatch.setattr(upload_mt5_training_data, "ROOT_DIR", tmp_path)

    import pytest
    with pytest.raises(FileNotFoundError):
        upload_mt5_training_data.sync_file_to_github(
            "owner",
            "repo",
            "token",
            "main",
            ".github/workflows/auto_train.yml",
        )
