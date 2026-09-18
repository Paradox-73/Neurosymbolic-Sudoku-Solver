"""Convert report/report.md to a self-contained report/report.html (images embedded)."""
import base64
import os
import re

import markdown

HERE = os.path.join(os.path.dirname(__file__), "..", "report")
CSS = """
body{font-family:Georgia,'Times New Roman',serif;max-width:820px;margin:40px auto;padding:0 20px;
     line-height:1.5;color:#111;background:#fff;font-size:15px}
h1{font-size:28px;margin-bottom:0}h2{border-bottom:1px solid #ccc;padding-bottom:4px;margin-top:32px}
table{border-collapse:collapse;margin:12px 0;font-size:13px}th,td{border:1px solid #bbb;padding:4px 8px}
th{background:#f1f1ee}pre{background:#f6f6f3;padding:10px;overflow-x:auto;font-size:12px}
code{font-family:Consolas,monospace;font-size:13px}img{max-width:100%;display:block;margin:10px auto}
@media print{body{margin:0;max-width:none}h2{page-break-after:avoid}table,img,pre{page-break-inside:avoid}}
"""

with open(os.path.join(HERE, "report.md"), encoding="utf-8") as f:
    body = markdown.markdown(f.read(), extensions=["tables", "fenced_code"])


def embed(m):
    with open(os.path.join(HERE, m.group(1)), "rb") as f:
        return 'src="data:image/png;base64,' + base64.b64encode(f.read()).decode() + '"'


body = re.sub(r'src="(figures/[^"]+\.png)"', embed, body)
with open(os.path.join(HERE, "report.html"), "w", encoding="utf-8") as f:
    f.write(f"<!doctype html><html><head><meta charset='utf-8'><title>Neurosymbolic Sudoku Solver"
            f"</title><style>{CSS}</style></head><body>{body}</body></html>")
print("wrote report/report.html")
