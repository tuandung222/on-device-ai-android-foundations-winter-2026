"""Validate Quarto config, 5 slides, workflows, hygiene guards & all 9 lecture Python chunks."""

from __future__ import annotations

import os
import re
from pathlib import Path

import matplotlib.pyplot as plt
import pytest
import yaml

from edge_android.paths import get_project_root

_PY_BLOCK_RE = re.compile(r"```\{python[^}]*\}\n(.*?)```", re.DOTALL)
_MERMAID_RE = re.compile(r"```\{mermaid\}\n(.*?)```", re.DOTALL)
_SLIDE_LINK_RE = re.compile(r"\]\((module-[^)]+\.qmd)\)")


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
    assert len(linked_slides) == 5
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
    """Prevent local macOS file:// URIs or /Users/ paths anywhere in tracked repo files."""
    root = get_project_root()
    targets = (
        [root / "index.qmd", root / "syllabus.qmd", root / "glossary.qmd", root / "README.X.md"]
        + sorted((root / "docs").glob("*.qmd"))
        + sorted((root / "slides").glob("*.qmd"))
        + sorted((root / "reports").glob("*.qmd"))
        + sorted((root / "src").rglob("*.py"))
        + sorted((root / "labs").glob("*.py"))
        + sorted((root / "tests").glob("*.py"))
        + sorted(p for p in (root / "android").rglob("*") if p.is_file())
    )
    for path in targets:
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        if path.name == "test_qmd_and_workflows.py":
            continue
        assert "file://" not in text, f"Local file:// URI leak in {path.relative_to(root)}"
        assert "/Users/" not in text, f"Local /Users/ path leak in {path.relative_to(root)}"
        assert "\u2014" not in text, f"Em-dash found in {path.relative_to(root)}"


def test_prose_terminology_and_rendering_hygiene() -> None:
    """Guard against empty backticks, Mermaid $0 math collisions, and banned calques."""
    root = get_project_root()
    doc_files = (
        [
            root / "index.qmd",
            root / "syllabus.qmd",
            root / "glossary.qmd",
            root / "README.X.md",
            root / "android" / "README.md",
        ]
        + sorted((root / "docs").glob("*.qmd"))
        + sorted((root / "slides").glob("*.qmd"))
        + sorted((root / "reports").glob("*.qmd"))
    )
    banned = [
        "zero-slop",
        "đảo dấu top-1",
        "điểm không nguyên",
        "đầu K/V",
        "đầu key/value",
        "sạch quyền riêng tư",
        "sạch PII",
        "Hồi quy Chất lượng",
        "bắt hồi quy",
        "phát hiện hồi quy",
        "chỉ báo `mean`",
        "Chỉ báo `mean`",
        "Chỉ báo **`mean`**",
        "chỉ tiêu free quota",
        "mô hình phân tích",
        "thu hồi tiến trình",
        "thu hồi toàn bộ tiến trình",
        "SoC dị thể",
        "kỹ thuật sản xuất",
        "mẫu mã",
        "chuyển hệ",
        "hạ bậc mô hình",
        "biên giới hợp lệ",
        "trang đọc sạch",
        "Quy tắc mang về",
        "trượt cổng",
        "cổng nào trượt",
        "đuôi trang",
        "ngây thơ",
        "lỗ hổng khoảng cách",
        "Phạm vi trung thực",
        "Giới hạn trung thực",
        "Lưu ý trung thực",
        "Ghi chú trung thực",
        "temp file duy nhất",
        "tối thiểu 10s",
        "crash kernel",
        "crash mức kernel",
        "hồ sơ phần cứng",
        "đường đứt khúc",
        "che mặt nạ token",
        "sập chất lượng",
        "mảng GC",
        "Để ý điều gì trước khi chạy",
        "Rút ra gì?",
        "tái sinh mỗi lần",
        "tính di động",
        "Ngân sách toàn app 4 GB",
        "Điểm thiên tài",
        "vượt bậc",
        "sống còn",
        "Đọc biểu đồ trong 3 giây",
        "Ẩn dụ nhanh để nhớ suốt khóa học",
        "Bức tranh toàn cảnh",
        "chìa khóa vàng",
        "cách mạng hóa",
    ]
    for path in doc_files:
        text = path.read_text(encoding="utf-8")
        for phrase in banned:
            assert phrase not in text, f"Banned term '{phrase}' in {path.relative_to(root)}"
        # Catch broken empty inline code spans like `` `` `` (excluding triple backticks).
        cleaned = re.sub(r"```.*?```", "", text, flags=re.DOTALL)
        assert "``" not in cleaned, f"Empty/broken backticks in {path.relative_to(root)}"
        for mermaid in _MERMAID_RE.findall(text):
            assert "$0" not in mermaid, f"Unescaped $0 inside Mermaid in {path.relative_to(root)}"
            assert mermaid.lstrip().startswith("%%| echo: false"), (
                f"Mermaid block missing '%%| echo: false' in {path.relative_to(root)}"
            )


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
    assert line_count >= 200, f"{qmd_path.name} is too thin ({line_count} lines)"
    assert "```{mermaid}" in content, f"{qmd_path.name} must include a Mermaid diagram"
    assert ".callout-warning" in content, f"{qmd_path.name} must include production pitfalls"
    assert ".callout-tip" in content, f"{qmd_path.name} must include a Cheat Sheet tip box"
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
