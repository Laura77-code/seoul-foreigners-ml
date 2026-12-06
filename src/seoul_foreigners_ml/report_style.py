"""Shared, offline report styling derived from the team's ML presentation."""
from html import escape
from pathlib import Path
import shutil
import re

ASSETS = Path(__file__).parent / "assets"
NAVY, TEAL, ORANGE, SLATE = "#0F172A", "#0F766E", "#EA580C", "#475569"

CSS = """
@font-face{font-family:Jakarta;src:url('assets/fonts/jakarta.ttf');font-weight:200 800;font-display:swap}
@font-face{font-family:Fraunces;src:url('assets/fonts/fraunces.ttf');font-weight:100 900;font-display:swap}
:root{color-scheme:light;--ink:#0f172a;--muted:#475569;--teal:#0f766e;--orange:#c2410c;--line:#cbd5e1}
*{box-sizing:border-box}html{scroll-behavior:smooth;scroll-padding-top:24px}
body{margin:0;background:#f8fafc;color:var(--ink);font:16px/1.75 Jakarta,sans-serif}
main{max-width:1120px;margin:auto;padding:32px 32px 64px}nav{display:flex;gap:12px 24px;flex-wrap:wrap;padding:0 0 24px;border-bottom:1px solid var(--line)}
a{color:var(--teal);text-underline-offset:4px}a:hover{text-decoration-thickness:2px}a:focus-visible,summary:focus-visible{outline:3px solid var(--orange);outline-offset:5px}
::selection{background:#ccfbf1;color:#0f172a}h1,h2{font-family:Fraunces,Georgia,serif;font-weight:600;line-height:1.18;letter-spacing:-.025em;text-wrap:balance}
h1{font-size:clamp(38px,5.3vw,66px);max-width:20ch;margin:42px 0 22px}h2{font-size:clamp(28px,3.2vw,40px);margin:56px 0 18px}h3{font-size:19px;line-height:1.4;margin:32px 0 14px}
p,li{max-width:76ch}.lead{font-size:19px;line-height:1.65;max-width:72ch}.context{color:var(--muted);font-size:14px;max-width:85ch}
img{display:block;width:100%;height:auto;margin:24px 0 12px;background:white}figure{margin:24px 0}figcaption{color:var(--muted);font-size:14px;max-width:85ch}
.visual-scroll{overflow-x:auto}.visual-scroll figcaption{padding:4px 0 10px}.visual-scroll img{margin-top:0}
.table-wrap{overflow-x:auto;margin:24px 0}table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums;background:white}th,td{padding:13px 16px;text-align:left;border-bottom:1px solid #e2e8f0;vertical-align:top}thead th{border-bottom:2px solid var(--teal);font-weight:700}tbody th{font-weight:500}td.num{text-align:right;white-space:nowrap}
blockquote{margin:28px 0;padding:0 24px;border-left:1px solid var(--teal);font-size:18px;max-width:80ch}
pre{overflow:auto;padding:22px;background:#0f172a;color:#e2e8f0;border-radius:4px;line-height:1.65;font-size:14px}code{font-family:Consolas,monospace}p code,li code{font-size:.91em;background:#e2e8f0;padding:2px 5px}
details{border-top:1px solid var(--line);padding:18px 0}summary{cursor:pointer;font-weight:700}footer{margin-top:64px;padding-top:24px;border-top:1px solid var(--line);color:var(--muted);font-size:14px}
.split{display:grid;grid-template-columns:1.1fr 1fr;gap:36px;align-items:start}.split h2{margin-top:32px}.notice{background:#f0fdfa;padding:20px 24px;margin:24px 0}.notice p{margin:0}
@media(max-width:680px){main{padding:22px 18px 40px}nav{font-size:14px;gap:10px 16px}.split{grid-template-columns:1fr;gap:0}th,td{padding:10px 12px}h1{margin-top:30px}.lead{font-size:17px}blockquote{padding-left:16px;font-size:17px}.visual-scroll img{min-width:1000px}}
@media(prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""


def write_page(path, title, body):
    path.parent.mkdir(parents=True, exist_ok=True)
    fonts = path.parent / "assets/fonts"
    fonts.mkdir(parents=True, exist_ok=True)
    for font in (ASSETS / "fonts").glob("*"):
        shutil.copyfile(font, fonts / font.name)
    nav = navigation(path.parent, path.name)
    def accessible_figure(match):
        tag = match.group(0)
        src = re.search(r'src="([^"]+)"', tag).group(1)
        return '<figure class="visual-scroll">' + tag + '<figcaption><a href="' + src + '">Open figure at full resolution</a> · Pan horizontally on narrow screens.</figcaption></figure>'
    body = re.sub(r'<img\s[^>]+>', accessible_figure, body)
    footer = '<footer>2025 Seoul Survey · Aggregate research results · Code: MIT. Self-reported associations and model reliance do not establish causal effects. Test results use a previously inspected holdout.</footer>'
    document = f'<!doctype html><html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title><style>{CSS}</style></head><body><main>{nav}{body}{footer}</main></body></html>'
    path.write_text(document, encoding="utf-8")


def navigation(directory, current=None):
    pages = [("index.html", "Project overview"), ("results_interpretation.html", "What the results mean"), ("current_model_audit.html", "Variables and errors"),
             ("comparison.html", "Benchmark context")]
    links = [f'<a href="{target}">{label}</a>' for target, label in pages
             if target == current or (directory / target).exists()]
    links.append('<a href="https://github.com/Laura77-code/seoul-foreigners-ml">Source and full study</a>')
    return '<nav aria-label="Report navigation">' + ''.join(links) + '</nav>'


def refresh_navigation(directory):
    for path in directory.glob("*.html"):
        text = path.read_text(encoding="utf-8")
        text = re.sub(r'<nav aria-label="Report navigation">.*?</nav>', navigation(directory, path.name), text)
        path.write_text(text, encoding="utf-8")


def plot_style():
    import matplotlib.pyplot as plt
    from matplotlib import font_manager
    for font in (ASSETS / "fonts").glob("*.ttf"):
        font_manager.fontManager.addfont(str(font))
    plt.rcParams.update({"font.family": "Plus Jakarta Sans", "font.size": 10,
                         "text.color": NAVY, "axes.labelcolor": SLATE,
                         "xtick.color": SLATE, "ytick.color": NAVY,
                         "axes.titleweight": "semibold", "figure.facecolor": "white",
                         "axes.edgecolor": "#CBD5E1", "savefig.facecolor": "white"})
