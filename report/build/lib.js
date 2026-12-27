// 研究报告排版工具 (docx-js)。版式: 学术场景 —— 宋体/Times New Roman 正文, 黑体标题, 三线表, 1.5 倍行距。
const fs = require("fs");
const path = require("path");
const {
  Paragraph, TextRun, Table, TableRow, TableCell, ImageRun, Header, Footer, PageNumber,
  AlignmentType, HeadingLevel, WidthType, BorderStyle, ShadingType, TableLayoutType,
  TabStopType, Math: OMath, MathRun, MathFraction, MathSubScript, MathSuperScript, MathSum,
} = require("docx");

const FONT_BODY = { ascii: "Times New Roman", hAnsi: "Times New Roman", eastAsia: "SimSun" };
const FONT_HEAD = { ascii: "Times New Roman", hAnsi: "Times New Roman", eastAsia: "SimHei" };
const FONT_MONO = { ascii: "Courier New", hAnsi: "Courier New", eastAsia: "SimSun" };
const LINE = 360;                                   // 1.5 倍行距
const TEXT_W = 11906 - 1701 - 1417;                 // 正文宽度 (twips)

const NB = { style: BorderStyle.NONE, size: 0, color: "FFFFFF" };
const noBorders = { top: NB, bottom: NB, left: NB, right: NB };
const allNoBorders = { top: NB, bottom: NB, left: NB, right: NB, insideHorizontal: NB, insideVertical: NB };

let imageSizeFn;
try {
  const mod = require("image-size");
  imageSizeFn = mod.imageSize || mod.default || mod;
} catch (e) {
  imageSizeFn = null;
}

// ---------- 文本 ----------
const tx = (text, extra = {}) => new TextRun({ text, size: 24, font: FONT_BODY, color: "000000", ...extra });
const b = (text, extra = {}) => tx(text, { bold: true, ...extra });
const sub = (text, extra = {}) => tx(text, { subScript: true, ...extra });

function P(...parts) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 480 },
    spacing: { line: LINE, before: 0, after: 0 }, children: flatten(parts),
  });
}
// 与下一段(如公式)保持同页的正文段
function PK(...parts) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED, indent: { firstLine: 480 }, keepNext: true,
    spacing: { line: LINE, before: 0, after: 0 }, children: flatten(parts),
  });
}
// 无首行缩进的正文段 (关键词、表注等)
function PN(...parts) {
  return new Paragraph({
    alignment: AlignmentType.JUSTIFIED, spacing: { line: LINE, before: 0, after: 0 }, children: flatten(parts),
  });
}
function flatten(parts) {
  const out = [];
  for (const p of parts.flat(Infinity)) {
    if (p === null || p === undefined) continue;
    out.push(typeof p === "string" ? tx(p) : p);
  }
  return out;
}

// ---------- 标题 (keepNext: 标题不与后续内容分页) ----------
const heading = (level, text) => new Paragraph({
  heading: level, keepNext: true,
  children: [new TextRun({ text, bold: true, color: "000000", font: FONT_HEAD,
    size: level === HeadingLevel.HEADING_1 ? 32 : level === HeadingLevel.HEADING_2 ? 30 : 28 })],
});
const H1 = (t) => heading(HeadingLevel.HEADING_1, t);
// 位于新页首行的一级标题 (摘要、参考文献等): 段前距为 0, 避免浪费页面顶部空间
const H1top = (t) => new Paragraph({
  heading: HeadingLevel.HEADING_1, keepNext: true, spacing: { before: 0, after: 360, line: LINE },
  children: [new TextRun({ text: t, bold: true, color: "000000", font: FONT_HEAD, size: 32 })],
});
const H2 = (t) => heading(HeadingLevel.HEADING_2, t);
const H3 = (t) => heading(HeadingLevel.HEADING_3, t);

// ---------- 图表 ----------
const caption = (text, keepNext) => new Paragraph({
  alignment: AlignmentType.CENTER, keepNext: !!keepNext,
  spacing: { line: LINE, before: keepNext ? 120 : 60, after: keepNext ? 60 : 160 },
  children: [new TextRun({ text, size: 21, color: "000000", font: FONT_BODY })],
});

function figure(figDir, file, cap, widthPx) {
  const buf = fs.readFileSync(path.join(figDir, file));
  let w = 1000, h = 600;
  if (imageSizeFn) {
    const d = imageSizeFn(buf);
    w = d.width; h = d.height;
  }
  const height = Math.round(widthPx * h / w);
  return [
    new Paragraph({
      alignment: AlignmentType.CENTER, keepNext: true, spacing: { line: LINE, before: 160, after: 0 },
      children: [new ImageRun({ data: buf, transformation: { width: widthPx, height }, type: "png" })],
    }),
    caption(cap, false),
  ];
}

function cell(text, width, opts = {}) {
  const align = opts.align || AlignmentType.CENTER;
  const runs = Array.isArray(text)
    ? text.map((item) => (typeof item === "string"
        ? new TextRun({ text: item, size: 21, bold: !!opts.header, color: "000000", font: FONT_BODY })
        : item))
    : [new TextRun({ text: String(text), size: 21, bold: !!opts.header, color: "000000", font: FONT_BODY })];
  return new TableCell({
    width: { size: width, type: WidthType.PERCENTAGE },
    borders: opts.header ? { top: NB, left: NB, right: NB, bottom: { style: BorderStyle.SINGLE, size: 4, color: "000000" } } : undefined,
    margins: { top: 50, bottom: 50, left: 100, right: 100 },
    shading: opts.header ? { type: ShadingType.CLEAR, fill: "FFFFFF" } : undefined,
    children: [new Paragraph({ alignment: align, spacing: { line: opts.line || LINE, before: 0, after: 0 },
      children: runs })],
  });
}

/** 三线表: caption 在表上方; headers 列名; rows 行数据; widths 列宽(百分比); leftCols 需要左对齐的列下标 */
function table(cap, headers, rows, widths, leftCols = [], opts = {}) {
  const aligns = headers.map((_, i) => (leftCols.includes(i) ? AlignmentType.LEFT : AlignmentType.CENTER));
  const trs = [
    new TableRow({ tableHeader: true, cantSplit: true, children: headers.map((h, i) => cell(h, widths[i], { header: true, align: aligns[i], line: opts.line })) }),
    ...rows.map((r) => new TableRow({ cantSplit: true, children: r.map((c, i) => cell(c, widths[i], { align: aligns[i], line: opts.line })) })),
  ];
  return [
    caption(cap, true),
    new Table({
      width: { size: 100, type: WidthType.PERCENTAGE }, layout: TableLayoutType.FIXED,
      borders: { top: { style: BorderStyle.SINGLE, size: 8, color: "000000" }, bottom: { style: BorderStyle.SINGLE, size: 8, color: "000000" },
        left: NB, right: NB, insideHorizontal: NB, insideVertical: NB },
      rows: trs,
    }),
    new Paragraph({ spacing: { line: LINE, before: 0, after: 120 }, children: [] }),
  ];
}

// ---------- 公式 ----------
const mr = (s) => new MathRun(s);
const msub = (base, sub) => new MathSubScript({ children: [mr(base)], subScript: [mr(sub)] });
const mfrac = (num, den) => new MathFraction({ numerator: num, denominator: den });
const msum = (sub, children) => new MathSum({ children, subScript: sub ? [mr(sub)] : undefined });
const msup = (base, sup) => new MathSuperScript({ children: [mr(base)], superScript: [mr(sup)] });

function EQ(children, label) {
  return new Paragraph({
    alignment: AlignmentType.LEFT, spacing: { line: LINE, before: 120, after: 120 },
    tabStops: [{ type: TabStopType.CENTER, position: Math.round(TEXT_W / 2) }, { type: TabStopType.RIGHT, position: TEXT_W }],
    children: [new TextRun({ text: "\t", size: 24 }), new OMath({ children }), new TextRun({ text: "\t(" + label + ")", size: 24, font: FONT_BODY })],
  });
}

// ---------- 页眉页脚 ----------
function makeHeader(text) {
  return new Header({ children: [new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { line: 240, after: 0 },
    border: { bottom: { style: BorderStyle.SINGLE, size: 4, color: "000000", space: 1 } },
    children: [new TextRun({ text, size: 18, color: "333333", font: FONT_BODY })],
  })] });
}
function makeFooter() {
  return new Footer({ children: [new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { line: 240, after: 0 },
    children: [new TextRun({ text: "- ", size: 21, font: FONT_BODY }), new TextRun({ children: [PageNumber.CURRENT], size: 21, font: FONT_BODY }),
      new TextRun({ text: " -", size: 21, font: FONT_BODY })],
  })] });
}

// ---------- 封面 (R5: 纯白学术封面) ----------
function estimateTextWidth(text, pt) {
  let width = 0;
  for (const ch of text) {
    const code = ch.codePointAt(0);
    const isCJK = (code >= 0x4E00 && code <= 0x9FFF) || (code >= 0x3000 && code <= 0x303F) || (code >= 0xFF00 && code <= 0xFFEF);
    width += isCJK ? pt * 20 : pt * 11;
  }
  return width;
}

/** 在给定语义断行下, 计算能用到的最大字号 (不超过 preferredPt, 不低于 minPt) */
function calcTitleLayoutMixed(lines, maxWidthTwips, preferredPt = 36, minPt = 24) {
  let titlePt = preferredPt;
  while (titlePt > minPt && lines.some((l) => estimateTextWidth(l, titlePt) > maxWidthTwips)) titlePt -= 2;
  return { titlePt, titleLines: lines };
}

function calcR5MetaLayout(metaEntries, fontPt = 12) {
  const maxLabelLen = Math.max(...metaEntries.map((e) => [...e.label].length));
  // 百分比相对于封面外框单元格的可用宽度 (页面宽度减去左右模拟页边距)
  const innerW = 11906 - 1701 * 2;
  const labelNeedTw = (maxLabelLen + 1) * fontPt * 20 + 200;
  const valueNeedTw = 4600;
  const totalNeedTw = labelNeedTw + valueNeedTw;
  const tablePct = Math.min(80, Math.max(55, Math.ceil(totalNeedTw / innerW * 100)));
  const rawLabelPct = Math.ceil(labelNeedTw / (tablePct / 100 * innerW) * 100);
  return { tablePct, labelPct: Math.max(25, Math.min(45, rawLabelPct)) };
}

function buildR5MetaTable(metaEntries) {
  const { tablePct, labelPct } = calcR5MetaLayout(metaEntries);
  const valuePct = 100 - labelPct;
  const bottomBorder = { style: BorderStyle.SINGLE, size: 4, color: "000000" };
  return new Table({
    width: { size: tablePct, type: WidthType.PERCENTAGE }, alignment: AlignmentType.CENTER,
    layout: TableLayoutType.FIXED, borders: allNoBorders,
    rows: metaEntries.map((entry) => new TableRow({ children: [
      new TableCell({ width: { size: labelPct, type: WidthType.PERCENTAGE }, borders: noBorders,
        margins: { top: 60, bottom: 60, left: 0, right: 0 },
        children: [new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 60, after: 60, line: 400 },
          children: [new TextRun({ text: entry.label + "：", size: 24, color: "000000", font: FONT_BODY })] })] }),
      new TableCell({ width: { size: valuePct, type: WidthType.PERCENTAGE }, borders: { top: NB, left: NB, right: NB, bottom: bottomBorder },
        margins: { top: 60, bottom: 60, left: 80, right: 0 },
        children: [new Paragraph({ alignment: AlignmentType.LEFT, spacing: { before: 60, after: 60, line: 400 },
          children: [new TextRun({ text: entry.value, size: 24, color: "000000", font: FONT_BODY })] })] }),
    ] })),
  });
}

function buildCoverR5(config) {
  // 高度预算: 各元素高度之和 + 上留白 + 下留白 = 页面高度 16838。行高按 字号 x 1.4 估计 (宋体自然行距偏大, 留出余量)。
  const PAGE_H = 16838, TOP = 1500, BOTTOM_PAD = 1300;
  const simMarginLR = 1701;
  const contentW = 11906 - simMarginLR * 2;
  const { titlePt, titleLines } = calcTitleLayoutMixed(config.titleLines, contentW, 36, 24);
  const titleSize = titlePt * 2;
  const lh = (pt) => Math.ceil(pt * 28);
  const enLines = config.titleEN ? Math.ceil(estimateTextWidth(config.titleEN, 14) / contentW) : 0;

  const hSchool = config.schoolName ? lh(22) + 400 : 0;
  const hTitle = titleLines.length * lh(titlePt) + 120 * (titleLines.length - 1) + 240;
  const hEN = config.titleEN ? enLines * lh(14) + 200 : 0;
  const hSub = config.subtitle ? lh(15) + 200 : 0;
  const hMeta = config.meta.length * 520;
  const hFooter = config.footer ? lh(14) : 0;
  const spacers = 3 * 240;
  const free = PAGE_H - BOTTOM_PAD - (TOP + hSchool + hTitle + hEN + hSub + hMeta + hFooter + spacers);
  const midSpacing = Math.floor(free * 0.3);
  const bottomSpacing = free - midSpacing;

  const children = [];
  children.push(new Paragraph({ spacing: { before: TOP, line: 240 } }));
  if (config.schoolName) {
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 400, line: Math.ceil(22 * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: config.schoolName, size: 44, characterSpacing: 40, color: "000000", font: FONT_BODY })] }));
  }
  titleLines.forEach((line, i) => children.push(new Paragraph({
    alignment: AlignmentType.CENTER, spacing: { after: i < titleLines.length - 1 ? 120 : 240, line: Math.ceil(titlePt * 23), lineRule: "atLeast" },
    children: [new TextRun({ text: line, size: titleSize, bold: true, color: "000000", font: FONT_HEAD })],
  })));
  if (config.titleEN) {
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200, line: Math.ceil(14 * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: config.titleEN, size: 28, color: "000000", font: FONT_BODY })] }));
  }
  if (config.subtitle) {
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { after: 200, line: Math.ceil(15 * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: config.subtitle, size: 30, color: "000000", font: FONT_BODY })] }));
  }
  children.push(new Paragraph({ spacing: { before: midSpacing, line: 240 } }));
  children.push(buildR5MetaTable(config.meta));
  children.push(new Paragraph({ spacing: { before: bottomSpacing, line: 240 } }));
  if (config.footer) {
    children.push(new Paragraph({ alignment: AlignmentType.CENTER, spacing: { line: Math.ceil(14 * 23), lineRule: "atLeast" },
      children: [new TextRun({ text: config.footer, size: 28, color: "000000", font: FONT_BODY })] }));
  }
  return [new Table({
    width: { size: 100, type: WidthType.PERCENTAGE }, layout: TableLayoutType.FIXED, borders: allNoBorders,
    rows: [new TableRow({ height: { value: PAGE_H, rule: "exact" }, children: [new TableCell({
      shading: { type: ShadingType.CLEAR, fill: "FFFFFF" }, borders: noBorders, verticalAlign: "top",
      margins: { left: simMarginLR, right: simMarginLR }, children,
    })] })],
  })];
}

module.exports = {
  FONT_BODY, FONT_HEAD, FONT_MONO, LINE, TEXT_W,
  tx, b, sub, P, PK, PN, H1, H1top, H2, H3, caption, figure, table, EQ, mr, msub, msup, mfrac, msum,
  makeHeader, makeFooter, buildCoverR5,
};
