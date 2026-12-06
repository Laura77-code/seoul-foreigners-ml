"""Check local Markdown/HTML links, source assets and aggregate documentation facts."""
from html.parser import HTMLParser
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]


def target_exists(owner, target):
    parsed = urlsplit(target.strip("<>"))
    if parsed.scheme or parsed.netloc:
        return
    path = (owner.parent / unquote(parsed.path)).resolve() if parsed.path else owner
    assert path.is_relative_to(ROOT), f"Link leaves repository: {owner}: {target}"
    assert path.exists(), f"Broken local link: {owner.relative_to(ROOT)} -> {target}"
    if parsed.fragment and path.suffix == ".md":
        headings = re.findall(r"^#+ (.+)$", path.read_text(encoding="utf-8"), re.M)
        anchors = {re.sub(r"[^\w\- ]", "", heading.lower()).replace(" ", "-") for heading in headings}
        assert unquote(parsed.fragment) in anchors, f"Broken section link: {owner.relative_to(ROOT)} -> {target}"


def check():
    files = [ROOT / "README.md", ROOT / "CONTRIBUTING.md"]
    for folder in ["docs", "report", "data/raw"]:
        files.extend((ROOT / folder).rglob("*.md"))
    count = 0
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert len(re.findall(r"^```", text, re.M)) % 2 == 0, f"Unclosed code block: {path}"
        for target in re.findall(r"\]\(([^)]+)\)", text):
            target_exists(path, target)
            count += 1
    class Links(HTMLParser):
        def __init__(self, owner):
            super().__init__()
            self.owner = owner
        def handle_starttag(self, tag, attrs):
            for key, value in attrs:
                if key in {"href", "src"} and value:
                    target_exists(self.owner, value)
    for path in (ROOT / "report/oss_demo").glob("*.html"):
        text = path.read_text(encoding="utf-8")
        Links(path).feed(text)
        assert 'lang="en"' in text and 'name="viewport"' in text, path
    for asset in ["workflow.svg", "fonts/jakarta.ttf", "fonts/fraunces.ttf",
                  "fonts/plusjakartasans-OFL.txt", "fonts/fraunces-OFL.txt"]:
        assert (ROOT / "src/seoul_foreigners_ml/assets" / asset).is_file(), asset
    assert not (ROOT / "MODEL_CONFIG.md").exists(), "Historical configuration belongs in docs/methodology"
    assert not (ROOT / "README_APPLY_CHANGES.md").exists(), "Historical instructions belong in the archive"
    print(f"[PASS] Documentation structure, {count} Markdown links, HTML links and packaged visual assets")


if __name__ == "__main__":
    check()
