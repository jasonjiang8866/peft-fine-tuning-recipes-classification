"""Render offline SVG figures and a self-contained row explorer from the exported files."""
import argparse
from collections import Counter
import csv
from html import escape
import json
from math import log1p
from pathlib import Path
from string import Template

from error_stability import BOOTSTRAP_SEED, DIGEST, DRAWS, SOURCE


TEAL, RUST, SLATE = "#00796e", "#bd4926", "#526985"
INK, TEXT, GRID = "#132d41", "#466074", "#dce5e9"
NAMES = {
    "fixed_200_validation": "200 步 · 验证", "fixed_200_test": "200 步 · 测试",
    "snapshot_180s_validation": "180 秒快照 · 验证",
    "separate_180s_validation": "180 秒独立训练 · 验证",
    "separate_180s_test": "180 秒独立训练 · 测试",
}


def signed(x, digits=3):
    return f"{x:+.{digits}f}".replace("-", "−")


def interval(values):
    return " ～ ".join(map(signed, values))


class Figure:
    def __init__(self, w, h, title):
        self.parts = [
            f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
            f'role="img" aria-label="{escape(title)}" font-family="Arial, Noto Sans CJK SC, sans-serif">',
            f'<title>{escape(title)}</title><rect width="100%" height="100%" fill="white"/>',
        ]
        self.text(14, 27, title, 17, INK, "start", 700)

    def text(self, x, y, t, size=13, color=TEXT, anchor="middle", weight=400):
        self.parts.append(f'<text x="{x:g}" y="{y:g}" font-size="{size}" fill="{color}" '
                          f'text-anchor="{anchor}" font-weight="{weight}">{escape(str(t))}</text>')

    def line(self, x, y, xx, yy, color=GRID, width=1):
        self.parts.append(f'<line x1="{x:g}" y1="{y:g}" x2="{xx:g}" y2="{yy:g}" '
                          f'stroke="{color}" stroke-width="{width}" stroke-linecap="round"/>')

    def rect(self, x, y, w, h, color, opacity=1, radius=2):
        self.parts.append(f'<rect x="{x:g}" y="{y:g}" width="{w:g}" height="{h:g}" rx="{radius}" '
                          f'fill="{color}" fill-opacity="{opacity:.3f}"/>')

    def dot(self, x, y, color, r=5):
        self.parts.append(f'<circle cx="{x:g}" cy="{y:g}" r="{r}" fill="{color}"/>')

    def svg(self):
        return "\n".join(self.parts + ["</svg>"])


def heatmap(rows, s, title):
    f = Figure(504, 558, title + " · 两种优化器各错几次")
    bins = Counter((r[2], r[3]) for r in rows)
    f.text(14, 53, "纵轴为 Muon 错误次数，格内为样本数", 13, TEXT, "start")
    cell = 432 / (s + 1)
    for i in range(s + 1):
        f.text(48 + (i + .5) * cell, 519, i, 12)
        f.text(35, 72 + (s - i + .5) * cell, i, 12)
    for a in range(s + 1):
        for m in range(s + 1):
            x, y = 48 + a * cell, 68 + (s - m) * cell
            n = bins[a, m]
            color = TEAL if a > m else RUST if m > a else SLATE
            if n:
                f.parts.append(f'<g data-a="{a}" data-m="{m}"><title>AdamW {a} · Muon {m} · {n} 条</title>')
                opacity = min(.98, .12 + .21 * log1p(n))
                if n >= 8:
                    opacity = max(.87, opacity)
                f.rect(x, y, cell-1, cell-1, color, opacity)
                f.text(x + cell/2 - .5, y + cell/2 + 3.7, n, 10.5 if n >= 100 else 12,
                       "#fff" if opacity >= .8 else INK, weight=700)
                f.parts.append("</g>")
            else:
                f.rect(x, y, cell-1, cell-1, "#f2f5f7")
    f.text(264, 545, "AdamW 错误次数", 13)
    return f.svg()


def frequency(z, title):
    f = Figure(504, 364, title + " · 错误频次分布")
    data = z["adamw_histogram"], z["muon_histogram"]
    n = len(data[0]) - 1
    for j, (name, color) in enumerate([("AdamW", SLATE), ("Muon", TEAL)]):
        x = 16 + 246 * j
        f.rect(x, 47, 11, 11, color)
        f.text(x + 17, 58, f"{name} 全对 {data[j][0]} 条", 13, color, "start", 700)
    ymax = ((max(max(h[1:]) for h in data) + 9) // 10) * 10
    f.text(14, 87, "样本数（零错单列）", 12, TEXT, "start")
    for k in range(5):
        y = 300 - k * 49
        f.line(37, y, 489, y)
        f.text(30, y + 4, f"{k * ymax / 4:g}", 12, TEXT, "end")
    w = 448 / n
    for i in range(n):
        x = 40 + w * (i + .5)
        f.text(x, 319, i+1, 12)
        for j, color in enumerate((SLATE, TEAL)):
            num = data[j][i+1]
            h = num / ymax * 196
            f.parts.append(f'<g><title>{("AdamW", "Muon")[j]} · 错 {i + 1} 次 · {num} 条</title>')
            f.rect(x + (j-1) * .39 * w + .8, 300-h, .39 * w - 1.6, h, color, radius=1)
            f.parts.append("</g>")
    f.text(264, 348, f"错误次数（每条样本共 {n} 次预测）", 13)
    return f.svg()


def class_events(counts, title):
    f = Figure(560, 286, title + " · 正误变化次数")
    f.text(241, 57, "退化", 14, RUST, "end", 700)
    f.text(337, 57, "修正", 14, TEAL, "start", 700)
    f.text(533, 57, "净增", 14, INK, "end", 700)
    zero = 289
    f.line(zero, 68, zero, 249, "#a4b6c0")
    vmax = max(max(v["corrected"], v["regressed"]) for k, v in counts.items() if k != "overall")
    for i, (k, v) in enumerate((k, v) for k, v in counts.items() if k != "overall"):
        y = 90 + i * 46
        f.text(14, y + 5, k, 15, INK, "start", 600)
        for direction, key, color in [(-1, "regressed", RUST), (1, "corrected", TEAL)]:
            value = v[key]
            length = value * 151 / vmax
            x = zero + (length + 2) * direction
            f.rect(min(x, zero + direction * 2), y-10, length, 20, color, .91)
            f.text(x + direction * 7, y + 5, value, 14, color, "start" if direction > 0 else "end", 600)
        f.text(533, y + 5, signed(v["net_correct"], 0), 16, INK, "end", 700)
    f.text(14, 273, "同一条样本可在不同种子下多次计入，净增为修正减退化。", 13, TEXT, "start")
    return f.svg()


def forest(lines, title, lower, upper):
    h = 106 + 35 * len(lines)
    f = Figure(640, h, title)
    f.text(14, 53, "指标", 12, TEXT, "start")
    f.text(463, 53, "差值", 12, TEXT, "end")
    f.text(624, 53, "95% 区间", 12, TEXT, "end")
    def px(v):
        return 154 + 237 * (v - lower) / (upper - lower)
    for tick in range(lower, upper+1):
        x = px(tick)
        f.line(x, 63, x, h - 36, "#93a4b1" if not tick else GRID, 1.6 if not tick else 1)
        f.text(x, h - 15, str(tick).replace("-", "−"), 12)
    for i, (name, rec, key) in enumerate(lines):
        y = 80 + 35 * i
        lo, hi = rec[key]
        mid = rec["delta_pp"]
        color = TEAL if mid >= 0 else RUST
        f.text(14, y+4.5, name, 14, INK, "start", 500)
        f.line(px(lo), y, px(hi), y, color, 2.4)
        for u in (lo, hi):
            f.line(px(u), y-4, px(u), y+4, color, 1.5)
        f.dot(px(mid), y, color)
        f.text(463, y+5, signed(mid), 14, color, "end", 700)
        f.text(624, y+5, interval((lo, hi)), 13.5, INK, "end")
    return f.svg()


def paired_seeds(records):
    f = Figure(680, 284, "各种子加权 F1 差值 · Muon 减 AdamW（百分点）")
    f.dot(21, 53, SLATE)
    f.text(32, 58, "验证集", 13, SLATE, "start")
    f.dot(110, 53, TEAL)
    f.text(121, 58, "测试集", 13, TEAL, "start")
    f.text(661, 58, "底色交替标出 5 个训练批次", 12, TEXT, "end")
    def py(value):
        return 184 - value * 36
    for start, end in ((3, 6), (9, 13)):
        f.rect(41 + start*36.5, 71, (end-start)*36.5, 175, "#f2f5f8")
    for k in range(-1, 4):
        f.line(42, py(k), 662, py(k), GRID if k else "#9caebb")
        f.text(31, py(k)+5, k, 13, anchor="end")
    for i, (seed, pair) in enumerate(sorted(records.items())):
        x = 59 + 36.5*i
        a, b = pair["validation"], pair["test"]
        f.parts.append(f'<g><title>Seed {seed} · 验证 {signed(a)} · 测试 {signed(b)}</title>')
        f.line(x, py(a), x, py(b), "#a6b6c0", 2.3)
        f.dot(x - 1.5, py(a), SLATE, 5.2)
        f.dot(x + 1.5, py(b), TEAL, 5.2)
        f.text(x, 266, seed, 13, INK)
        f.parts.append("</g>")
    return f.svg()


def read_csv(folder, key):
    with (folder / f"{key}.csv").open(encoding="utf-8", newline="") as f:
        yield from csv.DictReader(f)


def compact(folder, summary):
    """Keep just the row identity, counts, ordered predictions and exact bounds for JS."""
    data = {k: dict(name=NAMES[k], seeds=rec["seeds"], rows=[])
            for k, rec in summary["endpoints"].items()}
    for row in read_csv(folder, "samples"):
        fields = ["row_id", "label", "adamw_errors", "muon_errors", "corrected", "regressed",
                  "net_lo", "net_hi"]
        item = [int(row[k]) for k in fields]
        group = data[row["endpoint"]]
        if row["seeds"].split("|") != list(map(str, group["seeds"])):
            raise ValueError("Prediction columns do not match the endpoint seed order")
        for arm in ("adamw", "muon"):
            digits = row[arm + "_predictions"].split("|")
            if len(digits) != len(group["seeds"]) or not set(digits) <= {"0", "1", "2", "3"}:
                raise ValueError("Invalid per-seed predictions")
            item.append("".join(digits))
        group["rows"].append(item)
    for k, value in data.items():
        if len(value["rows"]) != summary["endpoints"][k]["counts"]["overall"]["support"]:
            raise ValueError("Sample export incomplete")
    return data


def table(headers, rows):
    head = "".join(f'<th scope="col">{escape(v)}</th>' for v in headers)
    body = ""
    for row in rows:
        body += "<tr>" + "".join(f"<td>{escape(str(v))}</td>" for v in row) + "</tr>"
    return f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'


def class_table(ep, names):
    records = []
    for c in names:
        t, m = ep["counts"][c], ep["metrics"][c]
        records.append([c, t["support"], t["corrected"], t["regressed"], signed(t["net_correct"], 0),
                        t["rows_either"], t["rows_both_directions"], t["all_wrong"],
                        *(signed(m[k]["delta_pp"]) for k in ("recall", "precision", "f1"))])
    return table(["真实类别", "样本", "修正", "退化", "净增", "有变化", "双向", "全错",
                  "Δ 召回率", "Δ 精确率", "Δ F1"], records)


def figures(summary, data, folder):
    records = {}
    for row in read_csv(folder, "by_seed"):
        if row["endpoint"].startswith("fixed_200_") and row["group"] == "overall":
            split = row["endpoint"].split("_")[-1]
            records.setdefault(int(row["seed"]), {})[split] = float(row["delta_weighted_f1_pp"])
    charts = {"paired_seeds": paired_seeds(records)}
    for split, title in [("test", "测试集"), ("validation", "验证集")]:
        key = "fixed_200_" + split
        ep = summary["endpoints"][key]
        m, z = ep["metrics"], ep["counts"]
        charts[split + "_heatmap"] = heatmap(data[key]["rows"], len(ep["seeds"]), title)
        charts[split + "_frequency"] = frequency(z["overall"], title)
        charts[split + "_events"] = class_events(z, title)
        lines = [(name + "  " + label, m[name][metric], "paired_95_pp")
                 for name in summary["classes"] for metric, label in (("recall", "召回率"), ("f1", "F1"))]
        charts[split + "_classes"] = forest(lines, title + " · 分类别配对差值（百分点）", -3, 4)
        lines = [(metric, m["overall"][name], "paired_95_pp") for name, metric in (
            ("accuracy", "Accuracy"), ("weighted_f1", "加权 F1"), ("macro_f1", "宏 F1"))]
        charts[split + "_overall"] = forest(lines, title + " · 联合重采样（百分点）", -1, 2)
    return charts


def render(folder):
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    # This annotated narrative describes one frozen replay. Smoke draws can
    # produce different interval signs and must not be paired with that text.
    if (summary["source_commit"], summary["sha256"], summary["draws"], summary["bootstrap_seed"]) != (
        SOURCE, DIGEST, DRAWS, BOOTSTRAP_SEED
    ):
        raise ValueError("Regenerate the pinned PR #31 analysis with its default draw count and seed")
    endpoints = summary["endpoints"]
    test = endpoints["fixed_200_test"]
    val = endpoints["fixed_200_validation"]
    data = compact(folder, summary)
    charts = figures(summary, data, folder)
    out = folder / "figures"
    out.mkdir(exist_ok=True)
    for key, svg in charts.items():
        (out / (key + ".svg")).write_text(svg, encoding="utf-8")
    overall = test["metrics"]["overall"]
    scoring = table(["指标", "AdamW", "Muon", "差值（百分点）", "胜 / 平 / 负"], [
        [label, f'{m["adamw"]:.3%}', f'{m["muon"]:.3%}', signed(m["delta_pp"]),
         f'{m["wins"]} / {m["ties"]} / {m["losses"]}']
        for key, label in (("accuracy", "Accuracy"), ("weighted_f1", "加权 F1"), ("macro_f1", "宏 F1"))
        for m in [overall[key]]])
    sensitivity = table(["测试集差值范围（百分点）", "Accuracy", "加权 F1"], [
        [label, *(interval(overall[m][k]) for m in ("accuracy", "weighted_f1"))] for k, label in (
            ("paired_95_pp", "样本与种子联合重抽 · 95%"),
            ("rows_only_95_pp", "仅重抽样本 · 95%"),
            ("seeds_only_95_pp", "仅重抽种子对 · 95%"),
            ("leave_seed_out_pp", "逐个去掉种子对 · 范围"),
            ("leave_run_out_pp", "逐个去掉训练批次 · 范围"),
        )])
    protocols = table(["训练条件与数据集", "种子", "预测数", "全错", "Δ Accuracy", "Δ 加权 F1", "加权 F1 的 95% 区间"], [
        [NAMES[key], f'{ep["seeds"][0]}–{ep["seeds"][-1]}', f'{ep["predictions"]:,}',
         ep["counts"]["overall"]["all_wrong"], signed(ep["metrics"]["overall"]["accuracy"]["delta_pp"]),
         signed(ep["metrics"]["overall"]["weighted_f1"]["delta_pp"]),
         interval(ep["metrics"]["overall"]["weighted_f1"]["paired_95_pp"])]
        for key, ep in endpoints.items()])
    st = table(["测试集", "全对", "有对有错", "全错", "换种子后正误变化率"], [
        [label, z[0], sum(z[1:-1]), z[-1], f'{overall["change_probability"][k]:.3%}']
        for k, label in (("adamw", "AdamW"), ("muon", "Muon"))
        for z in [test["counts"]["overall"][k + "_histogram"]]])
    groups = {"all": "全部组合", "within": "同批次", "across": "不同批次"}
    first = 0
    for run in test["allocations"]:
        last = first + run["pairs"] - 1
        groups[str(run["run_id"])] = f'种子 {test["seeds"][first]}–{test["seeds"][last]}'
        first = last + 1
    batches = table(["种子组合", "组合数", "AdamW", "Muon", "变化率差值", "固定种子的 95% 区间"], [
        [groups[r["scope"]], r["seed_combinations"], f'{float(r["adamw"]):.3%}',
         f'{float(r["muon"]):.3%}', signed(float(r["delta_pp"])),
         interval([float(r["rows_only_lo_pp"]), float(r["rows_only_hi_pp"])])]
        for r in read_csv(folder, "seed_stability")
        if r["endpoint"] == "fixed_200_test" and r["group"] == "overall"])
    source = Path(__file__).with_name("history") / "stability.html.in"
    page = Template(source.read_text(encoding="utf-8")).substitute(
        **charts, batches=batches, scoring=scoring, sensitivity=sensitivity, protocols=protocols, stability=st,
        test_table=class_table(test, summary["classes"]), validation_table=class_table(val, summary["classes"]),
        source=summary["source_commit"], sha=summary["sha256"], draws=f'{summary["draws"]:,}',
        change_interval=interval(overall["change_probability"]["rows_only_95_pp"]),
        seed=summary["bootstrap_seed"], row_data=json.dumps(data, ensure_ascii=False, separators=(",", ":")).replace("<", r"\u003c"),
        script=source.with_name("stability.js").read_text(encoding="utf-8"))
    (folder / "Qwen-Error-Stability.html").write_text(page, encoding="utf-8")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=Path("results"))
    render(cli.parse_args().out)
