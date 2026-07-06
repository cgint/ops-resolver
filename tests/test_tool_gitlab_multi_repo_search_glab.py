from __future__ import annotations

import subprocess

import pytest

import tool_gitlab_multi_repo_search_glab as mod


def test_gitlab_multi_repo_search_glab_discovers_groups_dedupes_projects_and_aggregates(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen_endpoints: list[str] = []

    def _fake_glab_api_json(endpoint: str, *, paginate: bool, timeout_s: int) -> list[dict]:
        del paginate, timeout_s
        seen_endpoints.append(endpoint)
        if endpoint == "groups?archived=false&per_page=100":
            return [
                {"id": 101, "name": "smec-platform"},
                {"id": 202, "name": "other-team"},
            ]
        if endpoint == "groups/101/projects?archived=false&include_subgroups=true&per_page=100":
            return [
                {"id": 1, "path_with_namespace": "smec/a", "web_url": "https://gitlab.example/smec/a"},
                {"id": 1, "path_with_namespace": "smec/a", "web_url": "https://gitlab.example/smec/a"},
                {"id": 2, "path_with_namespace": "smec/b", "web_url": "https://gitlab.example/smec/b"},
            ]
        raise AssertionError(f"unexpected endpoint: {endpoint}")

    def _fake_search_projects(project_list, **kwargs) -> tuple[list[mod.SearchHit], list, set[int]]:
        assert kwargs["query"] == "hello"
        assert len(project_list) == 2
        return (
            [
                mod.SearchHit(
                    project_id=1,
                    project_path_with_namespace="smec/a",
                    project_web_url="https://gitlab.example/smec/a",
                    filename="x.py",
                    ref="main",
                    startline=10,
                    data="hello",
                    blob_url="https://gitlab.example/smec/a/-/blob/main/x.py#L12",
                )
            ],
            [],
            {1},
        )

    monkeypatch.setattr(mod, "_glab_api_json", _fake_glab_api_json)
    monkeypatch.setattr(mod, "_search_projects", _fake_search_projects)

    result = mod.gitlab_multi_repo_search_glab(query="  hello  ")

    assert result.query == "hello"
    assert result.selected_group_ids == [101]
    assert result.projects_total == 2
    assert result.projects_searched == 2
    assert result.projects_with_hits == 1
    assert result.hits_total == 1
    assert result.hits[0].blob_url == "https://gitlab.example/smec/a/-/blob/main/x.py#L12"
    assert seen_endpoints == [
        "groups?archived=false&per_page=100",
        "groups/101/projects?archived=false&include_subgroups=true&per_page=100",
    ]


def test_search_project_retries_rate_limit_then_builds_hits(monkeypatch: pytest.MonkeyPatch) -> None:
    calls: list[list[str]] = []
    sleeps: list[float] = []

    responses = [
        subprocess.CompletedProcess(args=["glab"], returncode=1, stdout="", stderr="429 Too Many Requests"),
        subprocess.CompletedProcess(
            args=["glab"],
            returncode=0,
            stdout='[{"filename":"pkg/mod.py","ref":"main","startline":"7","data":"match"}]',
            stderr="",
        ),
    ]

    def _fake_run_glab(args: list[str], *, timeout_s: int) -> subprocess.CompletedProcess[str]:
        del timeout_s
        calls.append(args)
        return responses.pop(0)

    monkeypatch.setattr(mod, "_run_glab", _fake_run_glab)
    monkeypatch.setattr(mod.time, "sleep", lambda seconds: sleeps.append(seconds))
    monkeypatch.setattr(mod.random, "random", lambda: 0.0)

    project_id, hits, err = mod._search_project(
        {"id": 77, "path_with_namespace": "grp/proj", "web_url": "https://gitlab.example/grp/proj"},
        query="hello world",
        per_project_limit=5,
        timeout_s=9,
        max_retries=2,
        base_backoff_s=1.5,
    )

    assert project_id == 77
    assert err is None
    assert len(hits) == 1
    assert hits[0].project_path_with_namespace == "grp/proj"
    assert hits[0].startline == 7
    assert hits[0].blob_url == "https://gitlab.example/grp/proj/-/blob/main/pkg/mod.py#L9"
    assert calls == [
        ["glab", "api", "projects/77/search?scope=blobs&search=hello%20world"],
        ["glab", "api", "projects/77/search?scope=blobs&search=hello%20world"],
    ]
    assert sleeps == [1.5]


def test_search_project_returns_error_for_non_list_payload(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(
        mod,
        "_run_glab_search_with_retries",
        lambda *args, **kwargs: subprocess.CompletedProcess(args=["glab"], returncode=0, stdout='{"message":"bad"}', stderr=""),
    )

    project_id, hits, err = mod._search_project(
        {"id": 88, "path_with_namespace": "grp/proj", "web_url": "https://gitlab.example/grp/proj"},
        query="hello",
        per_project_limit=5,
        timeout_s=9,
        max_retries=0,
        base_backoff_s=1.0,
    )

    assert project_id == 88
    assert hits == []
    assert err is not None
    assert "Unexpected search response" in err.message
    assert err.project_path_with_namespace == "grp/proj"
