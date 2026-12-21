"""Assemble the comparison page: template + example sections + inline SVGs + diagnostics tables."""

from __future__ import annotations

import json
import pathlib
import re

HERE = pathlib.Path(__file__).parent
text = json.loads((HERE / "texts.json").read_text())  # captions and paragraphs written from results


def tbl(head, rows):
    th = "".join(f"<th>{h}</th>" for h in head)
    body = "".join(
        "<tr>" + "".join(f'<td class="{c}">{v}</td>' for v, c in row) + "</tr>" for row in rows
    )
    return f'<div class="tablewrap"><table><thead><tr>{th}</tr></thead><tbody>{body}</tbody></table></div>'


def num(v, fmt="{:.0f}"):
    return (fmt.format(v), "num")


def worst(summary, sites, key, fn):
    vals = []
    for s in sites:
        if s in summary:
            v = summary[s][key]
            vals.extend(v if isinstance(v, list) else [v])
    return fn(vals)


A = json.loads((HERE / "examples_A.json").read_text())["A"]
rows = []
for kind, r in A.items():
    s = r["summary"]
    st = s["win_start"]
    rows.append(
        [
            (kind, ""),
            num(r["divergences"]),
            num(r["leapfrog_per_draw"], "{:.1f}"),
            num(st["mean"], "{:.2f}"),
            num(st["n_eff"]),
            num(st["r_hat"], "{:.2f}"),
            num(worst(s, ["beta0", "effect", "win_start", "win_duration"], "r_hat", max), "{:.2f}"),
        ]
    )
a_table = tbl(
    ["Window", "Divergences", "Leapfrog / draw", "Start, mean", "Start, ESS", "Start, R-hat", "Worst R-hat"],
    rows,
)

B = json.loads((HERE / "examples_B.json").read_text())["B"]
rows = []
for kind, r in B.items():
    s = r["summary"]
    rows.append(
        [
            (kind, ""),
            num(r["divergences"]),
            num(r["leapfrog_per_draw"], "{:.1f}"),
            num(worst(s, ["log_rt_z", "log_rt_loc", "log_rt_scale"], "n_eff", min)),
            num(worst(s, ["log_rt_z", "log_rt_loc", "log_rt_scale"], "r_hat", max), "{:.2f}"),
            num(r["solver_steps"]),
            num(r["solver_rejected"]),
        ]
    )
b_table = tbl(
    ["Interpolant", "Divergences", "Leapfrog / draw", "Min ESS", "Max R-hat", "Solver steps", "Rejected"],
    rows,
)

Cj = json.loads((HERE / "examples_C.json").read_text())["C"]
rows = [
    [
        (kind, ""),
        num(r["solver_steps"]),
        num(r["solver_rejected"]),
        num(r["min"], "{:.3f}"),
        num(r["max"], "{:.3f}"),
    ]
    for kind, r in Cj.items()
]
c_table = tbl(["Interpolant", "Solver steps", "Rejected", "Min p(t)", "Max p(t)"], rows)

page = (HERE / "template.html").read_text()
sections = (HERE / "sections_examples.html").read_text()
page = page.replace("<hr>\n<footer>", "</div>\n" + sections + "\n<div class=\"prose\">\n<hr>\n<footer>", 1) + "\n</div>\n"
fills = {"A_TABLE": a_table, "B_TABLE": b_table, "C_TABLE": c_table, **text}
for k, v in fills.items():
    page = page.replace("{{%s}}" % k, v)
for m in set(re.findall(r"\{\{(\w+)\}\}", page)):
    page = page.replace("{{%s}}" % m, (HERE / "out" / f"{m}.svg").read_text())
left = re.findall(r"\{\{\w+\}\}", page)
assert not left, left
(HERE / "smooth-interpolators.html").write_text(page)
print(len(page) // 1024, "KB")
