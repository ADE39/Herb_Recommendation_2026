"""一键生成研究报告 (两遍):
  第一遍: 生成 docx -> 填充目录(估算页码) -> 用 Word 导出 PDF, 从 PDF 中读出每个标题的真实页码;
  第二遍: 重新生成 -> 用真实页码填充目录 -> 去掉目录域起始段里的重复条目 -> 修正页脚页码域 -> 排版自检 -> 导出最终 PDF 预览。
用法: python -X utf8 report/build/build.py      (需要本机安装 Microsoft Word, 以及 pywin32 之外无需其它依赖; PDF 解析用 PyMuPDF)
"""
import json
import os
import re
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import fitz  # PyMuPDF

ROOT = Path(__file__).resolve().parent.parent.parent
BUILD = ROOT / "report" / "build"
OUT = ROOT / "中药处方推荐_研究报告.docx"
PREVIEW_PDF = ROOT / "report" / "研究报告_预览.pdf"
SCRIPTS = Path(r"C:\Users\德配天下\.zcode\cli\plugins\cache\zcode-plugins-official\documents\0.2.10\skills\docx\scripts")


def run(cmd, timeout=300):
    r = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    tail = (r.stdout + r.stderr).strip().splitlines()[-2:]
    print("  ->", " | ".join(tail))
    if r.returncode != 0:
        sys.exit("失败: %s" % cmd)


def kill_hidden_word():
    """结束后台导出遗留的隐藏 Word 进程 (只结束没有窗口的实例)。"""
    subprocess.run(["powershell", "-NoProfile", "-Command",
                    "Get-Process WINWORD -ErrorAction SilentlyContinue | Where-Object { -not $_.MainWindowTitle } | "
                    "ForEach-Object { Stop-Process -Id $_.Id -Force }"], capture_output=True)


def export_pdf(docx, pdf, timeout=150):
    """用 Word 以只读方式打开并导出 PDF。"""
    if pdf.exists():
        pdf.unlink()
    try:
        r = subprocess.run(["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(BUILD / "export_one.ps1"),
                            str(docx), str(pdf)], capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=timeout)
    except subprocess.TimeoutExpired:
        kill_hidden_word()
        sys.exit("Word 导出超时")
    if not pdf.exists():
        kill_hidden_word()
        sys.exit("Word 没有生成 PDF")
    kill_hidden_word()


def headings_from_pdf(pdf):
    """从 PDF 中读出标题及其所在页的页码标签 (字号 >= 14.5pt 的行: 一级 16pt, 二级 15pt)。"""
    out = []
    for page in fitz.open(pdf):
        label = None
        for b in page.get_text("dict")["blocks"]:
            for line in b.get("lines", []):
                spans = [s for s in line["spans"] if s["text"].strip()]
                if not spans:
                    continue
                text = "".join(s["text"] for s in spans).strip()
                size = max(s["size"] for s in spans)
                m = re.fullmatch(r"-\s*([0-9]+|[IVX]+)\s*-", text)
                if m:
                    label = m.group(1)
                    continue
                if page.number > 0 and size >= 14.5 and not re.fullmatch(r"目\s*录", text):
                    out.append({"level": 1 if size >= 15.5 else 2, "text": re.sub(r"\s+", "", text), "page": label})
    return out


def strip_duplicate_toc_entry(path):
    """目录填充脚本会把第一条目录项写进域代码的起始段落, 更新域之前会显示成两条重复条目; 这里删掉起始段落里的那条。"""
    with zipfile.ZipFile(path) as z:
        items = [(i, z.read(i.filename)) for i in z.infolist()]
    out, hit = [], 0
    for info, data in items:
        if info.filename == "word/document.xml":
            xml = data.decode("utf-8")
            m = re.search(r'<w:p><w:pPr><w:pStyle w:val="TOC1"/>.*?</w:p>', xml, flags=re.S)   # 第一个 TOC1 段落 = 域起始段落
            if m and 'fldCharType="begin"' in m.group(0):
                new = re.sub(r'<w:hyperlink\b.*?</w:hyperlink>', '', m.group(0), count=1, flags=re.S)
                if new != m.group(0):
                    hit += 1
                    xml = xml[:m.start()] + new + xml[m.end():]
            data = xml.encode("utf-8")
        out.append((info, data))
    tmp = BUILD / "_tmp_postfix.docx"
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        for info, data in out:
            z.writestr(info, data)
    replace_with_retry(tmp, path)
    print("  去掉目录域起始段落里的重复条目:", hit)


def replace_with_retry(src, dst, tries=8):
    """替换输出文件; 文件可能被杀毒软件或资源管理器短暂占用, 失败时重试。"""
    for k in range(tries):
        try:
            os.replace(str(src), str(dst))
            return
        except PermissionError:
            if k == tries - 1:
                raise
            time.sleep(2)


toc_script = [sys.executable, "-X", "utf8", str(SCRIPTS / "add_toc_placeholders.py"), str(OUT)]
footer_script = [sys.executable, "-X", "utf8", str(SCRIPTS / "fix_footer_fields.py"), str(OUT)]

for lock in ROOT.glob("~$*.docx"):          # 清理上次异常退出遗留的 Word 锁文件
    lock.unlink()
print("第一遍: 生成并导出, 读取真实页码")
run(["node", str(BUILD / "generate.js"), str(OUT)])
run(toc_script + ["--auto"])
run(footer_script)
export_pdf(OUT, BUILD / "pass1.pdf")
entries = headings_from_pdf(BUILD / "pass1.pdf")
print("  标题数:", len(entries), "| 前三条:", [(e["text"], e["page"]) for e in entries[:3]], "| 最后一条:", entries[-1] if entries else None)
if len(entries) != 50:
    sys.exit("标题数与预期 (50) 不符")

print("第二遍: 用真实页码生成最终文档")
run(["node", str(BUILD / "generate.js"), str(OUT)])
run(toc_script + ["--entries", json.dumps(entries, ensure_ascii=False)])
strip_duplicate_toc_entry(OUT)
run(footer_script)
run([sys.executable, "-X", "utf8", str(SCRIPTS / "postcheck.py"), str(OUT)])
export_pdf(OUT, PREVIEW_PDF)
final = headings_from_pdf(PREVIEW_PDF)
mismatch = [(a["text"], a["page"], b["page"]) for a, b in zip(entries, final) if a["page"] != b["page"]]
print("最终 PDF 页数:", fitz.open(PREVIEW_PDF).page_count, "| 目录页码与实际不符的条目:", mismatch if mismatch else "无")
print("完成:", OUT)
