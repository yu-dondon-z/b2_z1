"""Printable local HTML edition of the Markdown report."""

import markdown
from paths import OUT
from html import escape


STYLE = """
*{box-sizing:border-box}
body{margin:auto;max-width:1100px;padding:30px 28px 52px;background:#fafbfc;color:#14283a;font:16px/1.86 system-ui,"Noto Sans CJK SC",sans-serif;overflow-wrap:anywhere}
header{display:flex;align-items:center;gap:20px;padding:10px 0;border-bottom:2px solid #31716d;font-size:15px;flex-wrap:wrap}
header strong{margin-right:auto;color:#1e685e}
h1,h2{line-height:1.4;color:#183456}
h1{font-size:clamp(25px,4vw,38px);margin:26px 0 4px}
h1+p{color:#57677a;margin-top:0}
h2{margin:38px 0 12px;border-left:4px solid #288272;padding-left:10px;font-size:23px}
p{margin-top:12px}li{margin:8px 0}
a{color:#165f9b;text-decoration:underline;text-underline-offset:3px}
a:hover{color:#187660}
table{width:100%;border-collapse:collapse;background:#fff;font-size:14px;line-height:1.55;font-variant-numeric:tabular-nums;white-space:nowrap}
th{background:#183958;color:#fff;font-weight:600}
th,td{text-align:right;padding:9px 11px;border-bottom:1px solid #d3dce3}
th:first-child,td:first-child{text-align:left}
tr:nth-child(even){background:#edf3f5}
tr:hover{background:#ddf5ea}
img{display:block;width:100%;height:auto;max-width:900px;margin:1em auto;border-radius:8px}
.tbl{overflow-x:auto;margin:16px 0}
@media(max-width:560px){body{padding:15px;font-size:15px}li{margin:6px 0}ol,ul{padding-left:24px}h2{font-size:20px}}
@page{size:A4 portrait;margin:12mm}
@media print{
body{padding:0;background:white;font-size:10pt;line-height:1.5}header{display:none}a{color:inherit}
h1{font-size:20pt}h2{margin:18px 0 8px;font-size:14pt;break-after:avoid}p,li{orphans:3;widows:3}
table{white-space:normal;font-size:8pt}th{color:#102d4e;background:#eceff1}th,td{padding:4px 3px}
.tbl{overflow:visible}img{max-height:130mm;object-fit:contain}tr,img{break-inside:avoid}}
"""


def main():
    doc = (OUT / "REPORT.md").read_text(encoding="utf-8")
    body = markdown.markdown(doc, extensions=["tables", "sane_lists"])
    body = body.replace("<table>", '<div class="tbl"><table>').replace("</table>", "</table></div>")
    assert body.count("<table>") >= 7
    title = escape(doc.splitlines()[0].lstrip("# "))
    html = f"""<!DOCTYPE html>
<html lang="zh-Hans"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>{title}</title><style>{STYLE}</style></head>
<body><header><strong>VD25　/　离线技术报告</strong><a href="index.html">返回交互看板</a><a href="REPORT.md">Markdown</a><a href="results.csv">导出明细</a></header>
<main>{body}</main></body></html>"""
    (OUT / "report.html").write_text(html, encoding="utf-8")
    print("tables", body.count("<table>"), "length", len(html))


if __name__ == "__main__":
    main()
