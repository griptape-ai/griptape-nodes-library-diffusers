"""Keep `docs/` in step with the manifest and in the format `dev/docs/node-doc-format.md` describes.

The editor's Docs panel finds a page by name: a node page is named after the node's class, a
workflow node page after its node type, and a workflow page after its template file. A page with
the wrong name is silently never shown, so these tests tie every page to the manifest in both
directions and check the shape of each page.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest
import yaml

REPO_ROOT = Path(__file__).parents[1]
DOCS_DIR = REPO_ROOT / "docs"
LIBRARY_JSON = REPO_ROOT / "griptape-nodes-library.json"

_FRONTMATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n", re.DOTALL)
_FENCE = re.compile(r"^(```|~~~).*?^\1", re.DOTALL | re.MULTILINE)
_LINK = re.compile(r"!?\[[^\]]*\]\(([^)\s]+)(?:\s+\"[^\"]*\")?\)")
_RAW_HTML = re.compile(r"</?[a-zA-Z][a-zA-Z0-9]*(?:\s[^>]*)?/?>")
_SHORTHAND = re.compile(r"\b(?:t2i|i2i|t2v|i2v|v2v)\b", re.IGNORECASE)
# Provider and pipeline names that contain the shorthand are labels, not prose.
_ALLOWED_LABELS = ("WAN I2V",)
_PAGE_FRONTMATTER_KEYS = {"description", "when_to_use"}


def _manifest() -> dict[str, Any]:
    return json.loads(LIBRARY_JSON.read_text(encoding="utf-8"))


def _node_classes() -> set[str]:
    return {node["class_name"] for node in _manifest()["nodes"]}


def _workflow_node_types() -> set[str]:
    return {node["node_type"] for node in _manifest().get("workflow_nodes", [])}


def _template_names() -> set[str]:
    return {Path(path).stem for path in _manifest().get("workflows", [])}


def _pages(folder: str) -> list[Path]:
    return sorted((DOCS_DIR / folder).glob("*.md"))


def _ids(paths: list[Path]) -> list[str]:
    return [path.name for path in paths]


def _split_frontmatter(text: str) -> tuple[dict[str, Any] | None, str]:
    match = _FRONTMATTER.match(text)
    if match is None:
        return None, text
    loaded = yaml.safe_load(match.group(1))
    if not isinstance(loaded, dict):
        return None, text
    return loaded, text[match.end() :]


def _prose(body: str) -> str:
    """The page body without fenced code blocks and inline code."""
    without_fences = _FENCE.sub("", body)
    return re.sub(r"`[^`\n]*`", "", without_fences)


def _all_pages() -> list[Path]:
    return sorted(DOCS_DIR.rglob("*.md"))


PAGE_FOLDERS = ["nodes", "workflow_nodes", "workflows"]
PAGES = [page for folder in PAGE_FOLDERS for page in _pages(folder)]


class TestPagesMatchManifest:
    @pytest.mark.parametrize("page", _pages("nodes"), ids=_ids(_pages("nodes")))
    def test_node_page_is_named_after_a_node_class(self, page: Path) -> None:
        assert page.stem in _node_classes(), (
            f"docs/nodes/{page.name} does not match any class_name in griptape-nodes-library.json. "
            "Name the page after the node's class, spelled exactly."
        )

    def test_every_node_has_a_page(self) -> None:
        documented = {page.stem for page in _pages("nodes")}
        missing = sorted(_node_classes() - documented)
        assert not missing, f"Nodes without a docs/nodes/<ClassName>.md page: {missing}"

    @pytest.mark.parametrize("page", _pages("workflow_nodes"), ids=_ids(_pages("workflow_nodes")))
    def test_workflow_node_page_is_named_after_a_node_type(self, page: Path) -> None:
        assert page.stem in _workflow_node_types(), (
            f"docs/workflow_nodes/{page.name} does not match any node_type in the manifest's workflow_nodes."
        )

    def test_every_workflow_node_has_a_page(self) -> None:
        documented = {page.stem for page in _pages("workflow_nodes")}
        missing = sorted(_workflow_node_types() - documented)
        assert not missing, f"Workflow nodes without a docs/workflow_nodes/<node_type>.md page: {missing}"

    @pytest.mark.parametrize("page", _pages("workflows"), ids=_ids(_pages("workflows")))
    def test_workflow_page_is_named_after_a_template(self, page: Path) -> None:
        assert page.stem in _template_names(), (
            f"docs/workflows/{page.name} does not match any template in the manifest's workflows list. "
            "Name the page after the template file without .py."
        )

    def test_every_template_has_a_page(self) -> None:
        documented = {page.stem for page in _pages("workflows")}
        missing = sorted(_template_names() - documented)
        assert not missing, f"Templates without a docs/workflows/<TemplateName>.md page: {missing}"

    def test_listed_templates_exist(self) -> None:
        missing = sorted(path for path in _manifest().get("workflows", []) if not (REPO_ROOT / path).is_file())
        assert not missing, f"Manifest workflows that are not files: {missing}"


class TestPageFormat:
    @pytest.mark.parametrize("page", PAGES, ids=[f"{p.parent.name}/{p.name}" for p in PAGES])
    def test_frontmatter_has_exactly_description_and_when_to_use(self, page: Path) -> None:
        frontmatter, _ = _split_frontmatter(page.read_text(encoding="utf-8"))
        assert frontmatter is not None, f"{page.relative_to(REPO_ROOT)} must start with a YAML frontmatter block."
        assert set(frontmatter) == _PAGE_FRONTMATTER_KEYS, (
            f"{page.relative_to(REPO_ROOT)} frontmatter keys are {sorted(frontmatter)}; "
            f"expected exactly {sorted(_PAGE_FRONTMATTER_KEYS)}."
        )
        for key in _PAGE_FRONTMATTER_KEYS:
            value = frontmatter[key]
            assert isinstance(value, str) and value.strip(), (
                f"{page.relative_to(REPO_ROOT)} frontmatter '{key}' must be a non-empty string."
            )

    @pytest.mark.parametrize("page", PAGES, ids=[f"{p.parent.name}/{p.name}" for p in PAGES])
    def test_page_has_no_h1(self, page: Path) -> None:
        _, body = _split_frontmatter(page.read_text(encoding="utf-8"))
        h1_lines = [line for line in _FENCE.sub("", body).splitlines() if re.match(r"#\s", line)]
        assert not h1_lines, f"{page.relative_to(REPO_ROOT)} has an H1 {h1_lines}. The panel titles the page."

    @pytest.mark.parametrize("page", PAGES, ids=[f"{p.parent.name}/{p.name}" for p in PAGES])
    def test_page_has_no_raw_html(self, page: Path) -> None:
        _, body = _split_frontmatter(page.read_text(encoding="utf-8"))
        found = _RAW_HTML.findall(_prose(body))
        assert not found, f"{page.relative_to(REPO_ROOT)} contains raw HTML, which the panel removes: {found}"

    @pytest.mark.parametrize("page", PAGES, ids=[f"{p.parent.name}/{p.name}" for p in PAGES])
    def test_page_spells_out_workflow_names(self, page: Path) -> None:
        _, body = _split_frontmatter(page.read_text(encoding="utf-8"))
        prose = _prose(body)
        for label in _ALLOWED_LABELS:
            prose = prose.replace(label, "")
        found = _SHORTHAND.findall(prose)
        assert not found, (
            f"{page.relative_to(REPO_ROOT)} uses shorthand {found}. "
            "Write Text-to-Image, Image-to-Image or Text-to-Video."
        )

    @pytest.mark.parametrize("page", PAGES, ids=[f"{p.parent.name}/{p.name}" for p in PAGES])
    def test_page_has_no_github_links(self, page: Path) -> None:
        text = page.read_text(encoding="utf-8")
        assert "github.com" not in text, f"{page.relative_to(REPO_ROOT)} links to GitHub. Keep that out of docs/."

    @pytest.mark.parametrize("page", PAGES, ids=[f"{p.parent.name}/{p.name}" for p in PAGES])
    def test_each_parameter_has_its_own_unique_heading(self, page: Path) -> None:
        _, body = _split_frontmatter(page.read_text(encoding="utf-8"))
        parameters_section = re.search(r"^## Parameters\s*$(.*?)(?=^## |\Z)", _FENCE.sub("", body), re.M | re.S)
        if parameters_section is None:
            return
        headings = re.findall(r"^###\s+(.+?)\s*$", parameters_section.group(1), re.M)
        names = [heading.strip("` ") for heading in headings]
        grouped = [name for name in names if not re.fullmatch(r"[A-Za-z0-9_]+", name)]
        assert not grouped, (
            f"{page.relative_to(REPO_ROOT)} has ### headings that are not a single parameter name: {grouped}. "
            "The panel matches a heading to one parameter, so give each parameter its own heading."
        )
        duplicates = sorted({name for name in names if names.count(name) > 1})
        assert not duplicates, f"{page.relative_to(REPO_ROOT)} repeats ### parameter headings: {duplicates}"


class TestLinks:
    ALL_PAGES = _all_pages()

    @pytest.mark.parametrize("page", ALL_PAGES, ids=[str(p.relative_to(DOCS_DIR)) for p in ALL_PAGES])
    def test_relative_links_and_images_resolve(self, page: Path) -> None:
        text = _FENCE.sub("", page.read_text(encoding="utf-8"))
        broken: list[str] = []
        for target in _LINK.findall(text):
            if re.match(r"[a-zA-Z][a-zA-Z0-9+.-]*:", target) or target.startswith("#"):
                continue
            path_part = target.split("#", 1)[0]
            if not path_part:
                continue
            if not (page.parent / path_part).resolve().exists():
                broken.append(target)
        assert not broken, f"{page.relative_to(REPO_ROOT)} has links that do not resolve: {broken}"
