"""Build a PDF from evaluate_detection_metrics.py output plus a plain-text findings file.

Findings file format: '# ' heading, '- ' bullet, blank line = gap, anything else = paragraph.
"""

from __future__ import annotations

import argparse
import json
import textwrap
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.backends.backend_pdf import PdfPages  # noqa: E402

INK, INK2, GRID, SURFACE = "#0b0b0b", "#52514e", "#e4e3df", "#ffffff"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a"]  # reference palette slots 1-3
PAGE = (11.69, 8.27)  # A4 landscape, inches
SPLIT_NAMES = {"real35": "Real test photos (35 images, 1 item each)",
               "multi150": "Synthetic multi-item scenes (150 images, 732 items)"}
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "text.color": INK,
                     "axes.edgecolor": GRID, "axes.labelcolor": INK2, "xtick.color": INK2,
                     "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
                     "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False})


def fmt(value, digits=3):
    if value is None:
        return "–"
    return str(value) if isinstance(value, int) else f"{value:.{digits}f}"


def text_page(pdf, title: str, lines: list[str]) -> None:
    """Flow headed text onto as many pages as needed."""
    def new_page(heading):
        fig = plt.figure(figsize=PAGE)
        fig.text(0.05, 0.94, heading, fontsize=16, weight="bold")
        return fig, 0.89

    fig, y = new_page(title)
    for line in lines:
        if line.startswith("# "):
            chunks, size, weight, indent, gap = [line[2:]], 11.5, "bold", 0.05, 0.034
        elif line.startswith("- "):
            chunks = textwrap.wrap(line[2:], 150)
            chunks = ["•  " + chunks[0]] + ["    " + c for c in chunks[1:]] if chunks else []
            size, weight, indent, gap = 9, "normal", 0.06, 0.026
        elif not line.strip():
            y -= 0.012
            continue
        else:
            chunks, size, weight, indent, gap = textwrap.wrap(line, 155), 9, "normal", 0.05, 0.026
        for chunk in chunks:
            if y < 0.06:
                pdf.savefig(fig)
                plt.close(fig)
                fig, y = new_page(title + " (continued)")
            fig.text(indent, y, chunk, fontsize=size, weight=weight,
                     color=INK if weight == "bold" else INK2 if size < 9.5 and indent > 0.055 else INK)
            y -= gap
    pdf.savefig(fig)
    plt.close(fig)


def table_page(pdf, title: str, note: str, header: list[str], rows: list[list[str]],
               col_widths: list[float] | None = None) -> None:
    fig = plt.figure(figsize=PAGE)
    fig.text(0.04, 0.94, title, fontsize=14, weight="bold")
    fig.text(0.04, 0.905, note, fontsize=8.5, color=INK2, wrap=True)
    ax = fig.add_axes([0.04, 0.05, 0.92, 0.82])
    ax.axis("off")
    table = ax.table(cellText=rows, colLabels=header, loc="upper center", cellLoc="right",
                     colLoc="right", colWidths=col_widths)
    table.auto_set_font_size(False)
    table.set_fontsize(8)
    table.scale(1, 1.35)
    for (row, col), cell in table.get_celld().items():
        cell.set_edgecolor(GRID)
        cell.set_linewidth(0.5)
        if col == 0:
            cell.set_text_props(ha="left")
            cell._loc = "left"
        if row == 0:
            cell.set_height(cell.get_height() * 1.9)
            cell.set_text_props(weight="bold", color=INK)
            cell.set_facecolor("#f3f2ef")
    pdf.savefig(fig)
    plt.close(fig)


def summary_rows(report: dict, split: str) -> list[list[str]]:
    rows = []
    for label, entry in report["models"].items():
        s = entry["splits"][split]
        o, u = s["operating"]["overall"], s["ultralytics"]["nms_iou0.7 (app default)"]
        rows.append([label, fmt(o["tp"]), fmt(o["fp"]), fmt(o["fn"]), fmt(o["wrong_class"]),
                     fmt(o["precision"]), fmt(o["recall"]), fmt(o["f1"]), fmt(o["mean_iou"]),
                     fmt(o["mean_box_dice"]), fmt(o["dice_loss"]), fmt(o["tversky_loss"]),
                     fmt(u["map50"]), fmt(u["map50_95"]), f"{o['exact_images']}/{s['images']}"])
    return rows


def per_class_rows(report: dict, split: str) -> list[list[str]]:
    rows = []
    for label, entry in report["models"].items():
        s = entry["splits"][split]
        u = s["ultralytics"]["nms_iou0.7 (app default)"]["per_class"]
        for cls, short in (("plastic_bottle", "bottle"), ("metal_can", "can")):
            o = s["operating"]["per_class"][cls]
            v = u.get(cls, {})
            rows.append([f"{label} · {short}", fmt(o["tp"]), fmt(o["fp"]), fmt(o["fn"]),
                         fmt(o["precision"]), fmt(o["recall"]), fmt(o["f1"]), fmt(o["tversky_loss"]),
                         fmt(v.get("precision")), fmt(v.get("recall")), fmt(v.get("f1")),
                         fmt(v.get("map50")), fmt(v.get("map50_95"))])
    return rows


def nms_rows(report: dict, split: str) -> list[list[str]]:
    modes = list(next(iter(report["models"].values()))["splits"][split]["ultralytics"])
    rows = []
    for label, entry in report["models"].items():
        s = entry["splits"][split]
        row = [label]
        row += [fmt(s["ultralytics"][m]["map50_95"]) for m in modes]
        row += [fmt(s["operating_by_postprocess"][m]["overall"]["fp"]) for m in modes]
        row += [fmt(s["operating_by_postprocess"][m]["overall"]["f1"]) for m in modes]
        rows.append(row)
    return rows, modes


def chart_page(pdf, report: dict, focus: list[str]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=PAGE)
    fig.subplots_adjust(left=0.06, right=0.98, top=0.80, bottom=0.2, wspace=0.28)
    fig.text(0.04, 0.94, "How F1 and empty-frame false boxes move with the confidence threshold",
             fontsize=14, weight="bold")
    fig.text(0.04, 0.905, "One plain predict call at 640 px, NMS at IoU 0.7 (app default). Dashed line: "
             "the hosted display threshold 0.30.", fontsize=8.5, color=INK2)
    for ax, split in zip(axes[:2], ("real35", "multi150")):
        for colour, label in zip(SERIES, focus):
            curve = report["models"][label]["splits"][split]["curve"]
            ax.plot([p["conf"] for p in curve], [p["overall"]["f1"] for p in curve], color=colour,
                    lw=2, label=label)
        ax.set_title(SPLIT_NAMES[split], fontsize=9, color=INK, loc="left")
        ax.set_xlabel("Confidence threshold")
        ax.set_ylabel("F1 (= 1 − Dice loss)")
        ax.set_ylim(0, 1)
    ax = axes[2]
    for colour, label in zip(SERIES, focus):
        empty = report["models"][label]["empty"]
        curve = empty["curve"][1:]
        ax.plot([p["conf"] for p in curve], [p["frames_with_box"] for p in curve], color=colour, lw=2,
                label=label)
    ax.set_title(f"Held-out empty frames with any box (of {empty['frames']})", fontsize=9,
                 color=INK, loc="left")
    ax.set_xlabel("Confidence threshold")
    ax.set_ylabel("Frames with ≥1 false box")
    ax.yaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True))
    ax.set_ylim(-0.3, max(3, ax.get_ylim()[1]))
    ax.text(0.5, 0.5, "Lines at 0 overlap. The full scanner boxed\n3–143 of 160 empty frames "
            "(2026-11-03 note).", transform=ax.transAxes, ha="center", fontsize=8, color=INK2,
            bbox={"facecolor": SURFACE, "edgecolor": "none", "pad": 3})
    for a in axes:
        a.axvline(report["operating_conf"], color=INK2, lw=0.8, ls="--")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="lower center", ncol=3, frameon=False)
    pdf.savefig(fig)
    plt.close(fig)


def map_bars_page(pdf, report: dict) -> None:
    labels = list(report["models"])
    fig, ax = plt.subplots(figsize=PAGE)
    fig.subplots_adjust(left=0.07, right=0.98, top=0.82, bottom=0.25)
    fig.text(0.04, 0.94, "mAP50-95 per model (Ultralytics val, NMS IoU 0.7)", fontsize=14, weight="bold")
    fig.text(0.04, 0.905, "Averaged over IoU 0.50–0.95 and both classes. Higher is better.",
             fontsize=8.5, color=INK2)
    width = 0.38
    for offset, (colour, split) in enumerate(zip(SERIES, ("real35", "multi150"))):
        values = [report["models"][m]["splits"][split]["ultralytics"]["nms_iou0.7 (app default)"]["map50_95"]
                  for m in labels]
        xs = [i + (offset - 0.5) * (width + 0.02) for i in range(len(labels))]
        ax.bar(xs, values, width=width, color=colour, label=SPLIT_NAMES[split], edgecolor=SURFACE, lw=2)
        for x, v in zip(xs, values):
            ax.text(x, v + 0.01, f"{v:.2f}", ha="center", fontsize=7.5, color=INK2)
    ax.set_xticks(range(len(labels)), labels, rotation=25, ha="right")
    ax.set_ylim(0, 1)
    ax.set_axisbelow(True)
    ax.grid(axis="x", visible=False)
    ax.legend(frameon=False, loc="upper right")
    pdf.savefig(fig)
    plt.close(fig)


def build(report: dict, findings: list[str], output: Path, focus: list[str]) -> None:
    conf = report["operating_conf"]
    with PdfPages(output) as pdf:
        # The file's own title line is replaced by the page title.
        text_page(pdf, "Container detector: extended metrics and next steps", findings[1:])
        header = ["Model", "TP", "FP", "FN", "Wrong\nclass", "Prec", "Recall", "F1", "Mean\nIoU",
                  "Box\nDice", "Dice\nloss", "Tversky\nloss", "mAP50", "mAP\n50-95", "Exact\nimages"]
        widths = [0.2] + [0.057] * 14
        for split in ("real35", "multi150"):
            table_page(pdf, f"Overall metrics: {SPLIT_NAMES[split]}",
                       f"Counts at confidence {conf}, one predict call at {report['imgsz']} px, NMS IoU 0.7. "
                       f"A box is a TP if same class and IoU ≥ 0.5 (most confident first). 'Wrong cls' = "
                       f"missed items that were boxed with the other class. Mean IoU / Box Dice over TPs. "
                       f"Dice loss = 1 − F1. Tversky loss: α={report['alpha_fp']} on FP, "
                       f"β={report['beta_fn']} on FN. mAP from Ultralytics val.",
                       header, summary_rows(report, split), widths)
        cls_header = ["Model · class", "TP", "FP", "FN", "Prec", "Recall", "F1", "Tversky\nloss",
                      "UL\nPrec", "UL\nRecall", "UL\nF1", "AP50", "AP\n50-95"]
        for split in ("real35", "multi150"):
            table_page(pdf, f"Per-class metrics: {SPLIT_NAMES[split]}",
                       f"Left block: our counts at confidence {conf}. 'UL' block: Ultralytics val, which "
                       f"reports P/R/F1 at the confidence that maximises mean F1, not at {conf}.",
                       cls_header, per_class_rows(report, split), [0.22] + [0.065] * 12)
        for split in ("real35", "multi150"):
            rows, modes = nms_rows(report, split)
            short = [m.split(" ")[0].replace("nms_", "") for m in modes]
            table_page(pdf, f"NMS vs NMS-free: {SPLIT_NAMES[split]}",
                       "YOLO26 has two heads. 'iou0.7' and 'iou0.5' run NMS on the one-to-many head at that "
                       "IoU (iou0.7 is what the app uses); 'free' is the NMS-free one-to-one head (nms=False). "
                       f"FP and F1 at confidence {conf}.",
                       ["Model"] + [f"mAP50-95\n{m}" for m in short] + [f"FP\n{m}" for m in short]
                       + [f"F1\n{m}" for m in short], rows, [0.2] + [0.088] * 9)
        chart_page(pdf, report, focus)
        map_bars_page(pdf, report)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--metrics", type=Path, default=Path("runs/detect/detection-metrics.json"))
    parser.add_argument("--findings", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--focus", nargs=3, default=["deployed (negatives s3002)", "mix25-neg s3003",
                                                     "mix25 s3001"])
    args = parser.parse_args()
    report = json.loads(args.metrics.read_text(encoding="utf-8"))
    build(report, args.findings.read_text(encoding="utf-8").splitlines(), args.output, args.focus)
    print(f"Wrote {args.output}")


if __name__ == "__main__":
    main()
