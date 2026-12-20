"""Validate Quarto config, slides, workflows, leak guards, and execute all docs/*.qmd chunks."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml

from edge_android.paths import get_project_root

_PY_BLOCK_RE = re.compile(r"```\{python[^}]*\}\n(.*?)```", re.DOTALL)
_SLIDE_LINK_RE = re.compile(r"\]\(([^)]+\.qmd)\)")


def _extract_sidebar_hrefs(items: list) -> list[str]:
    hrefs: list[str] = []
    for item in items:
        if isinstance(item, str):
            hrefs.append(item)
        elif isinstance(item, dict):
            if "href" in item and isinstance(item["href"], str):
                hrefs.append(item["href"])
            if "contents" in item and isinstance(item["contents"], list):
                hrefs.extend(_extract_sidebar_hrefs(item["contents"]))
    return hrefs


def test_quarto_config_and_links() -> None:
    root = get_project_root()
    cfg = yaml.safe_load((root / "_quarto.yml").read_text(encoding="utf-8"))
    assert cfg["project"]["type"] == "website"
    assert cfg["project"]["output-dir"] == "_site"
    render_list = cfg["project"].get("render", [])
    assert render_list and "glossary.qmd" in render_list

    sidebar_items = cfg["website"]["sidebar"]["contents"]
    navbar_items = cfg["website"]["navbar"]["left"]
    for rel_path in _extract_sidebar_hrefs(sidebar_items) + _extract_sidebar_hrefs(navbar_items):
        assert (root / rel_path).is_file(), f"Missing Quarto target: {rel_path}"


def test_slide_decks_exist_use_revealjs_and_have_notes() -> None:
    root = get_project_root()
    slides_dir = root / "slides"
    index_text = (slides_dir / "index.qmd").read_text(encoding="utf-8")
    linked_slides = _SLIDE_LINK_RE.findall(index_text)
    assert len(linked_slides) == 4
    for rel_name in linked_slides:
        slide_path = slides_dir / rel_name
        assert slide_path.is_file(), f"Missing slide deck: {rel_name}"
        text = slide_path.read_text(encoding="utf-8")
        fm = yaml.safe_load(text.split("---", 2)[1])
        assert "revealjs" in fm.get("format", {})
        assert "::: {.notes}" in text, f"Missing speaker notes in {rel_name}"


def test_github_workflow_yamls_are_valid() -> None:
    root = get_project_root()
    workflows = sorted((root / ".github" / "workflows").glob("*.yml"))
    assert len(workflows) == 4
    for wf_path in workflows:
        data = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
        assert isinstance(data, dict) and "name" in data and "jobs" in data


def test_no_local_file_uri_or_home_path_leaks() -> None:
    """Prevent local macOS file:// URIs or /Users/ paths from leaking into published docs."""
    root = get_project_root()
    targets = (
        [root / "index.qmd", root / "syllabus.qmd", root / "glossary.qmd", root / "README.md"]
        + sorted((root / "docs").glob("*.qmd"))
        + sorted((root / "slides").glob("*.qmd"))
        + sorted((root / "reports").glob("*.qmd"))
    )
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        assert "file://" not in text, f"Local file:// URI leak in {path.relative_to(root)}"
        assert "/Users/" not in text, f"Local /Users/ path leak in {path.relative_to(root)}"


def _lecture_qmds() -> list[Path]:
    return sorted((get_project_root() / "docs").glob("[0-9][0-9]-*.qmd"))


@pytest.mark.filterwarnings("ignore:FigureCanvasAgg is non-interactive:UserWarning")
@pytest.mark.parametrize("qmd_path", _lecture_qmds(), ids=lambda p: p.name)
def test_lecture_depth_and_python_chunks(
    qmd_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    content = qmd_path.read_text(encoding="utf-8")
    line_count = len(content.splitlines())
    assert line_count >= 160, f"{qmd_path.name} is too thin ({line_count} lines)"
    assert "```{mermaid}" in content, f"{qmd_path.name} must include a Mermaid diagram"
    assert ".callout-warning" in content, f"{qmd_path.name} must include production pitfalls"
    assert "<details>" in content, f"{qmd_path.name} must include collapsible hints/answers"
    assert "Tài liệu tham khảo" in content, f"{qmd_path.name} must include verified references"

    blocks = _PY_BLOCK_RE.findall(content)
    assert len(blocks) >= 2, f"Expected >= 2 python blocks in {qmd_path.name}"

    monkeypatch.setenv("MPLBACKEND", "Agg")
    docs_before = set(qmd_path.parent.iterdir())
    prev_cwd = Path.cwd()
    namespace: dict = {"__name__": "__main__"}
    try:
        os.chdir(qmd_path.parent)
        for idx, code in enumerate(blocks, start=1):
            compiled = compile(code, f"{qmd_path.name}#chunk{idx}", "exec")
            exec(compiled, namespace)
    finally:
        plt.close("all")
        os.chdir(prev_cwd)

    assert set(qmd_path.parent.iterdir()) == docs_before
