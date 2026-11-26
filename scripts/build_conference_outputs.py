"""Create the conference-style paper and executive portfolio case study."""

from __future__ import annotations

import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from reportlab.graphics.charts.barcharts import VerticalBarChart
from reportlab.graphics.charts.linecharts import HorizontalLineChart
from reportlab.graphics.shapes import Circle, Drawing, Line, Polygon, Rect, String
from reportlab.lib import colors
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import mm
from reportlab.platypus import PageBreak, Paragraph, Spacer, Table, TableStyle

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from scripts.build_report import (
    BLUE, GOLD, INK, LIGHT, MUTED, NAVY, PALE, RED, TEAL, WHITE,
    ReportDocTemplate, fmt, make_styles, pct, styled_table,
)

RESULTS = ROOT / "output" / "conference" / "results"
PDF_DIR = ROOT / "output" / "pdf"
PAPER = PDF_DIR / "conference_paper_strong_baselines.pdf"
PORTFOLIO = PDF_DIR / "portfolio_case_study_rl_hedging.pdf"


def P(text, style):
    return Paragraph(text, style)


def load_evidence():
    return {
        "summary": pd.read_csv(RESULTS / "summary_metrics.csv"),
        "inference": pd.read_csv(RESULTS / "paired_bootstrap.csv"),
        "stability": pd.read_csv(RESULTS / "seed_stability.csv"),
        "validation": pd.read_csv(RESULTS / "band_validation.csv"),
        "history": pd.read_csv(RESULTS / "training_histories.csv"),
        "metadata": json.loads((RESULTS / "metadata.json").read_text(encoding="utf-8")),
    }


def three_policy_chart(summary: pd.DataFrame, band_name: str) -> Drawing:
    scenarios = ["GBM low 10%", "GBM base 20%", "GBM high 35%", "OOD volatility switch", "OOD Merton jumps"]
    policies = ["DQN median ensemble", "Exact delta", band_name]
    d = Drawing(480, 210)
    chart = VerticalBarChart()
    chart.x, chart.y, chart.width, chart.height = 44, 42, 410, 130
    chart.data = [
        [float(summary[(summary.scenario == s) & (summary.policy == p)].rmse.iloc[0]) for s in scenarios]
        for p in policies
    ]
    chart.categoryAxis.categoryNames = ["Low", "Base", "High", "Vol switch", "Jumps"]
    chart.categoryAxis.labels.fontSize = 6.5
    chart.valueAxis.valueMin = 0
    chart.valueAxis.valueMax = 3.25
    chart.valueAxis.valueStep = 0.5
    chart.valueAxis.labelTextFormat = "%.1f"
    chart.valueAxis.labels.fontSize = 6
    chart.bars[0].fillColor = TEAL
    chart.bars[1].fillColor = BLUE
    chart.bars[2].fillColor = GOLD
    chart.bars.strokeColor = None
    chart.groupSpacing = 7
    d.add(chart)
    d.add(String(5, 194, "Terminal P&L RMSE across in-distribution and stress scenarios", fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
    legend = [(TEAL, "DQN ensemble"), (BLUE, "Exact delta"), (GOLD, "Tuned delta band")]
    for i, (c, label) in enumerate(legend):
        x = 120 + i * 105
        d.add(Rect(x, 12, 7, 7, fillColor=c, strokeColor=c))
        d.add(String(x + 12, 12, label, fontName="Helvetica", fontSize=6.5, fillColor=INK))
    return d


def validation_chart(validation: pd.DataFrame) -> Drawing:
    d = Drawing(480, 190)
    chart = HorizontalLineChart()
    chart.x, chart.y, chart.width, chart.height = 48, 35, 405, 120
    chart.data = [validation.mean_reward.tolist()]
    chart.categoryAxis.categoryNames = [f"{x:.3f}" for x in validation.band]
    chart.categoryAxis.labels.fontSize = 6
    chart.valueAxis.labels.fontSize = 6
    chart.lines[0].strokeColor = GOLD
    chart.lines[0].strokeWidth = 2
    d.add(chart)
    best = validation.loc[validation.mean_reward.idxmax()]
    idx = int(validation.mean_reward.idxmax())
    x = 48 + idx * (405 / max(1, len(validation) - 1))
    d.add(Circle(x, 35 + (best.mean_reward - validation.mean_reward.min()) / (validation.mean_reward.max() - validation.mean_reward.min()) * 120, 4, fillColor=RED, strokeColor=RED))
    d.add(String(5, 174, "Validation-only selection of the classical no-trade band", fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
    d.add(String(250, 12, "Band half-width", textAnchor="middle", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    return d


def frontier_chart(summary: pd.DataFrame, band_name: str, scenario: str) -> Drawing:
    policies = ["DQN median ensemble", "Exact delta", band_name, "No hedge"]
    colors_ = [TEAL, BLUE, GOLD, MUTED]
    labels = ["DQN", "Delta", "Band", "None"]
    f = summary[(summary.scenario == scenario) & summary.policy.isin(policies)].set_index("policy")
    xmax = max(f.mean_cost.max() * 1.25, 0.1)
    ymax = f.rmse.max() * 1.15
    d = Drawing(480, 200)
    x0, y0, w, h = 58, 38, 380, 125
    d.add(Line(x0, y0, x0 + w, y0, strokeColor=INK))
    d.add(Line(x0, y0, x0, y0 + h, strokeColor=INK))
    for i in range(5):
        xv = xmax * i / 4
        x = x0 + w * i / 4
        d.add(Line(x, y0, x, y0 - 4, strokeColor=INK))
        d.add(String(x, y0 - 14, f"{xv:.2f}", textAnchor="middle", fontName="Helvetica", fontSize=6, fillColor=MUTED))
        yv = ymax * i / 4
        y = y0 + h * i / 4
        d.add(Line(x0 - 4, y, x0, y, strokeColor=INK))
        d.add(String(x0 - 7, y - 2, f"{yv:.2f}", textAnchor="end", fontName="Helvetica", fontSize=6, fillColor=MUTED))
    for p, c, label in zip(policies, colors_, labels):
        r = f.loc[p]
        x = x0 + w * r.mean_cost / xmax
        y = y0 + h * r.rmse / ymax
        d.add(Circle(x, y, 5, fillColor=c, strokeColor=WHITE, strokeWidth=1))
        d.add(String(x + 7, y + 2, label, fontName="Helvetica-Bold", fontSize=7, fillColor=c))
    d.add(String(5, 184, f"Risk-cost frontier: {scenario}", fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
    d.add(String(250, 9, "Mean transaction cost ($)", textAnchor="middle", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    d.add(String(5, 102, "RMSE", fontName="Helvetica", fontSize=7, fillColor=MUTED))
    return d


def seed_chart(stability: pd.DataFrame) -> Drawing:
    order = ["GBM low 10%", "GBM base 20%", "GBM high 35%", "OOD volatility switch", "OOD Merton jumps"]
    labels = ["Low", "Base", "High", "Vol switch", "Jumps"]
    f = stability.set_index("scenario").loc[order]
    d = Drawing(480, 200)
    x0, y0, w, h = 55, 42, 390, 125
    ymax = max(f.rmse_max) * 1.15
    d.add(Line(x0, y0, x0, y0 + h, strokeColor=INK))
    d.add(Line(x0, y0, x0 + w, y0, strokeColor=INK))
    for i, (scenario, label) in enumerate(zip(order, labels)):
        x = x0 + (i + 0.5) * w / len(order)
        row = f.loc[scenario]
        low = y0 + h * row.rmse_min / ymax
        high = y0 + h * row.rmse_max / ymax
        mean = y0 + h * row.rmse_mean / ymax
        d.add(Line(x, low, x, high, strokeColor=TEAL, strokeWidth=2))
        d.add(Line(x - 5, low, x + 5, low, strokeColor=TEAL))
        d.add(Line(x - 5, high, x + 5, high, strokeColor=TEAL))
        d.add(Circle(x, mean, 4, fillColor=NAVY, strokeColor=WHITE))
        d.add(String(x, y0 - 14, label, textAnchor="middle", fontName="Helvetica", fontSize=6.5, fillColor=MUTED))
    for i in range(5):
        value = ymax * i / 4
        y = y0 + h * i / 4
        d.add(Line(x0 - 4, y, x0, y, strokeColor=INK))
        d.add(String(x0 - 7, y - 2, f"{value:.1f}", textAnchor="end", fontName="Helvetica", fontSize=6, fillColor=MUTED))
    d.add(String(5, 184, "Optimization uncertainty: mean and min-max RMSE across five seeds", fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
    return d


def evidence_chain() -> Drawing:
    d = Drawing(480, 145)
    boxes = [
        (8, "TRAIN", "5 seeds\n9,000 episodes"),
        (126, "VALIDATE", "Band only\n9,000 paths"),
        (244, "FREEZE", "Median ensemble\nNo best-seed pick"),
        (362, "TEST", "25,000 paths\n2 OOD stresses"),
    ]
    for i, (x, title, body) in enumerate(boxes):
        d.add(Rect(x, 48, 105, 62, 5, 5, fillColor=[PALE, HexColor("#FFF3DF"), HexColor("#E7F6F6"), HexColor("#E9F0FA")][i], strokeColor=BLUE))
        d.add(String(x + 52.5, 92, title, textAnchor="middle", fontName="Helvetica-Bold", fontSize=8, fillColor=NAVY))
        for j, line in enumerate(body.split("\n")):
            d.add(String(x + 52.5, 74 - j * 11, line, textAnchor="middle", fontName="Helvetica", fontSize=7, fillColor=INK))
        if i < 3:
            d.add(Line(x + 105, 78, x + 118, 78, strokeColor=TEAL, strokeWidth=2))
            d.add(Polygon([x + 118, 78, x + 112, 82, x + 112, 74], fillColor=TEAL, strokeColor=TEAL))
    d.add(String(8, 127, "Leakage-resistant experimental pipeline", fontName="Helvetica-Bold", fontSize=10, fillColor=NAVY))
    d.add(String(8, 20, "Paired paths  |  pathwise ledger  |  bootstrap CIs  |  retained checkpoints and hashes", fontName="Courier", fontSize=7, fillColor=MUTED))
    return d


def paper_cover(styles, metadata):
    return [
        Spacer(1, 25 * mm),
        P("WHEN DEEP HEDGING MEETS<br/>A STRONG CLASSICAL BASELINE", styles["title"]),
        P("A multi-seed stress test of Double DQN for transaction-cost-aware option hedging", styles["subtitle"]),
        Spacer(1, 12 * mm),
        Table([
            [P("EMPIRICAL STUDY", styles["table_head"]), P("REPRODUCIBLE BENCHMARK", styles["table_head"])],
            [P("Five training seeds<br/>Five locked test scenarios<br/>Paired bootstrap inference", styles["cover_body"]),
             P("Exact delta<br/>Validation-tuned no-trade band<br/>Frozen median ensemble", styles["cover_body"])],
        ], colWidths=[78 * mm, 78 * mm], style=TableStyle([
            ("BACKGROUND", (0,0), (-1,0), BLUE), ("BACKGROUND", (0,1), (-1,-1), HexColor("#132D4F")),
            ("BOX", (0,0), (-1,-1), 0.7, HexColor("#7C9DBD")), ("INNERGRID", (0,0), (-1,-1), 0.4, HexColor("#7C9DBD")),
            ("VALIGN", (0,0), (-1,-1), "MIDDLE"), ("LEFTPADDING", (0,0), (-1,-1), 8),
            ("RIGHTPADDING", (0,0), (-1,-1), 8), ("TOPPADDING", (0,0), (-1,-1), 8), ("BOTTOMPADDING", (0,0), (-1,-1), 8),
        ])),
        Spacer(1, 18 * mm),
        P("Conference-style preprint | Anonymous author version | 4 September 2026", styles["subtitle"]),
        Spacer(1, 28 * mm),
        P("Central result", styles["subtitle"]),
        P("RL beats frictionless delta on both risk and cost in two distribution shifts, but a tuned friction-aware classical hedge remains stronger overall.", styles["title"]),
        PageBreak(),
    ]


def build_paper(e):
    styles = make_styles()
    summary, inference, stability, validation, history, metadata = [e[k] for k in ("summary", "inference", "stability", "validation", "history", "metadata")]
    band = metadata["selected_delta_band"]
    band_name = f"Delta band {band:.3f}"
    focus = summary[summary.policy.isin(["DQN median ensemble", "Exact delta", band_name])]
    PDF_DIR.mkdir(parents=True, exist_ok=True)
    doc = ReportDocTemplate(str(PAPER), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=17*mm, bottomMargin=17*mm,
                            title="When Deep Hedging Meets a Strong Classical Baseline", author="Anonymous")
    s = paper_cover(styles, metadata)

    s += [P("Abstract", styles["h1"])]
    s += [P(
        "Deep reinforcement learning is often evaluated against frictionless delta hedging, even when its stated advantage is adaptation to market "
        "frictions. We construct a controlled short-call benchmark comparing a five-seed Double DQN ensemble with exact Black-Scholes delta and a "
        "validation-tuned delta no-trade band. The policy is trained under proportional costs on balanced 10%, 20%, and 35% GBM regimes and tested on "
        "25,000 locked paths spanning three in-distribution regimes, an abrupt volatility switch, and Merton jumps. Paired bootstrap inference shows "
        "that the DQN significantly reduces both squared terminal P&amp;L and transaction cost relative to exact delta under both distribution shifts. "
        "However, it does not dominate the tuned no-trade band. The result establishes a narrower and more defensible conclusion: RL provides robustness "
        "relative to a misspecified frictionless hedge, while strong friction-aware classical controls remain essential benchmarks.", styles["body"])]
    s += [evidence_chain(), P("Figure 1. Data separation and evidence pipeline. Validation is used only for the classical band; all headline claims use locked test paths.", styles["caption"])]
    s += [P("Contributions", styles["h2"])]
    s += [styled_table([
        ["Contribution", "Evidence"],
        ["Benchmark correction", "Exact delta plus a separately validated no-trade-band control."],
        ["Optimization uncertainty", "Five independent networks and a pre-specified median-action ensemble."],
        ["Robustness", "Volatility-switch and jump-diffusion stresses outside the training family."],
        ["Inference", "Paired pathwise bootstrap for squared P&amp;L and implementation cost."],
        ["Open artifact", "Checkpoints, raw outcomes, seed histories, metadata, tests, and build scripts."],
    ], [47*mm, 113*mm], styles)]
    s += [PageBreak()]

    s += [P("1. Introduction", styles["h1"])]
    s += [P(
        "Option hedging with transaction costs is a sequential control problem: rebalancing reduces exposure but consumes wealth. Buehler et al. [1] "
        "show that neural strategies can optimize convex risk criteria under general frictions, while Kolm and Ritter [2] formulate dynamic hedging as "
        "reinforcement learning in a simulator. Yet an empirical comparison against frictionless delta alone confounds two effects: adaptation to costs "
        "and the flexibility of the learning algorithm. A simple no-trade band already adapts delta to proportional costs.", styles["body"])]
    s += [P(
        "We therefore ask three falsifiable questions. <b>RQ1:</b> Does DQN improve the risk-cost frontier relative to exact delta in the model on which "
        "delta is correct? <b>RQ2:</b> Does any advantage survive comparison with a tuned classical band? <b>RQ3:</b> Does the ranking change under distribution "
        "shift? The answers are: no on in-distribution risk, no against the band overall, and yes relative to exact delta under both tested stresses.", styles["body"])]
    s += [P("Why the negative result matters", styles["h2"])]
    s += [P(
        "The contribution is not a new universal optimizer. It is an evaluation result: baseline choice materially changes the scientific conclusion. "
        "Against exact delta, the DQN appears robust under misspecification; against the tuned band, its advantage disappears. This is actionable for "
        "future deep-hedging studies and avoids a common benchmark design failure.", styles["body"])]
    s += [P("2. Related work", styles["h1"])]
    s += [P(
        "Deep Hedging [1] optimizes adapted neural trading strategies under convex risk measures, proportional and fixed costs, liquidity restrictions, "
        "and multi-instrument settings. Kolm and Ritter [2] emphasize the practical mean-variance/cost formulation and the simulator as the principal "
        "modeling object. DQN [3] and Double Q-learning [4] provide the value-learning machinery used here. Classical small-cost theory motivates inaction "
        "regions rather than continuous rebalancing [5]. Our study connects these literatures through controlled, paired benchmarking.", styles["body"])]
    s += [PageBreak()]

    s += [P("3. Problem formulation", styles["h1"])]
    s += [P(
        "The dealer is short one at-the-money European call with S0 = K = 100 and 30 daily hedge decisions. Selling the call credits its model premium. "
        "At time t, changing stock holdings from h(t-1) to h(t) costs c S(t)|h(t)-h(t-1)| with c = 20 bp. Terminal P&amp;L is cash plus the marked stock "
        "holding minus the call payoff. All methods use the identical self-financing ledger.", styles["body"])]
    s += [P("r(t) = -1000 [ (h(t)-Delta(t))^2 sigma(t)^2 S(t)^2 dt / S0^2 + 0.02 c S(t)|h(t)-h(t-1)| / S0 ]", styles["mono"])]
    s += [P(
        "The dense reward combines a delta-method estimate of conditional local P&amp;L variance with explicit cost. It is used for learning and validation; "
        "evaluation uses realized terminal wealth, RMSE, 95% loss CVaR, cost, and turnover. This distinction prevents the reward proxy from becoming the result.", styles["body"])]
    s += [P("3.1 State, actions, and algorithm", styles["h2"])]
    s += [styled_table([
        ["Component", "Specification"],
        ["State", "log-moneyness, remaining time, prior hedge, analytic delta, observed volatility"],
        ["Actions", "21 target stock holdings on [0,1]"],
        ["Network", "Two 48-unit ReLU layers; Double DQN targets"],
        ["Stabilization", "100k replay, batch 64, Huber loss, Adam, clipping, lagged target net"],
        ["Exploration", "Epsilon 1.00 to 0.03; 1,800 episodes per seed"],
        ["Ensemble", "Median target action across five frozen seeds"],
    ], [42*mm, 118*mm], styles)]
    s += [P("3.2 Baselines", styles["h2"])]
    s += [P(
        "Exact delta rebalances continuously on the available daily grid. The band policy retains its previous holding while it lies within "
        "[Delta-b, Delta+b], otherwise trading only to the nearest boundary. The half-width b is selected before test evaluation by maximizing the same "
        "mean validation reward over b in {0, 0.025, ..., 0.25}. A no-hedge policy provides a scale check.", styles["body"])]
    s += [PageBreak()]

    s += [P("4. Experimental protocol", styles["h1"])]
    s += [styled_table([
        ["Partition", "Size", "Purpose"],
        ["Training", "5 x 1,800 episodes", "Independent replay/exploration across balanced GBM regimes"],
        ["Validation", "3 x 3,000 paths", "Select only the delta-band half-width"],
        ["Locked test", "5 x 5,000 paths", "Three GBM regimes plus two OOD stresses"],
        ["Inference", "1,000 paired resamples", "Percentile CIs on shared path differences"],
    ], [38*mm, 38*mm, 84*mm], styles)]
    s += [P("4.1 Stress scenarios", styles["h2"])]
    s += [P(
        "The volatility-switch stress changes annualized volatility from 10% to 35% halfway through the hedge horizon and reveals the new volatility "
        "state to all policies. The Merton stress adds Poisson jumps with annual intensity 2, mean log jump -5%, and jump volatility 10%, while policies "
        "continue to use a 20% diffusion state. These are structured misspecification tests, not historical claims.", styles["body"])]
    s += [validation_chart(validation), P(
        f"Figure 2. Validation selects b = {band:.3f}. The red point is fixed before test evaluation; test outcomes do not influence baseline tuning.", styles["caption"])]
    s += [P("4.2 Statistical decision rule", styles["h2"])]
    s += [P(
        "A focal policy improves a metric only when the paired 95% bootstrap interval for focal minus baseline lies below zero. Dominance requires both "
        "squared terminal P&amp;L and transaction cost to improve. Optimization-seed uncertainty is reported separately as the across-seed distribution of "
        "path-level summary metrics.", styles["body"])]
    s += [PageBreak()]

    s += [P("5. Main results", styles["h1"]), three_policy_chart(summary, band_name)]
    s += [P(
        "Figure 3. Exact delta has the lowest in-distribution RMSE; the tuned band produces the strongest risk-cost compromise. Under both OOD stresses, "
        "the DQN ensemble lowers RMSE relative to exact delta but remains behind the tuned band.", styles["caption"])]
    main_rows = [["Scenario", "Policy", "RMSE", "CVaR95", "Cost", "Turnover"]]
    for scenario in ["GBM low 10%", "GBM base 20%", "GBM high 35%", "OOD volatility switch", "OOD Merton jumps"]:
        for policy in ["DQN median ensemble", "Exact delta", band_name]:
            r = focus[(focus.scenario == scenario) & (focus.policy == policy)].iloc[0]
            main_rows.append([scenario.replace("OOD ", ""), policy.replace("DQN median ensemble", "DQN ensemble").replace(band_name, "Delta band"), fmt(r.rmse), fmt(r.loss_cvar_95), fmt(r.mean_cost), fmt(r.mean_turnover)])
    s += [styled_table(main_rows, [37*mm, 34*mm, 20*mm, 22*mm, 21*mm, 25*mm], styles)]
    s += [P("Table 1. Locked-test outcomes. Lower is preferred for every reported metric.", styles["caption"])]
    s += [PageBreak()]

    s += [P("6. Paired inference", styles["h1"])]
    inf_rows = [["Scenario", "Baseline", "Metric", "Difference", "95% CI", "Conclusion"]]
    for _, r in inference.iterrows():
        conclusion = "Improve" if r.ci_high < 0 else ("Worse" if r.ci_low > 0 else "Inconclusive")
        inf_rows.append([
            r.scenario.replace("OOD ", ""), r.baseline.replace(band_name, "Delta band"),
            "Squared P&amp;L" if r.metric == "squared_pnl" else "Cost", fmt(r.estimate,4),
            f"[{fmt(r.ci_low,4)}, {fmt(r.ci_high,4)}]", conclusion,
        ])
    s += [styled_table(inf_rows, [34*mm, 25*mm, 27*mm, 22*mm, 35*mm, 18*mm], styles)]
    s += [P(
        "Table 2. DQN ensemble minus baseline. The paired design sharply separates stable effects from path noise. The ensemble improves both metrics "
        "against exact delta in the two OOD scenarios, but is more costly than the tuned band in every scenario and never establishes joint dominance over it.", styles["caption"])]
    s += [P("Result by research question", styles["h2"])]
    s += [styled_table([
        ["Question", "Finding"],
        ["RQ1: In-distribution vs exact delta", "Lower cost, higher squared P&amp;L; a frontier shift, not dominance."],
        ["RQ2: Versus tuned delta band", "No joint dominance; the classical baseline is stronger overall."],
        ["RQ3: Under distribution shift", "Joint improvement over exact delta in both volatility-switch and jump tests."],
    ], [55*mm, 105*mm], styles)]
    s += [PageBreak()]

    s += [P("7. Robustness and optimization uncertainty", styles["h1"]), seed_chart(stability)]
    s += [P(
        "Figure 4. Seed dispersion is largest in the low-volatility regime, where the variance signal is weakest relative to trading cost. The median "
        "ensemble is not the retrospectively best seed; it is a fixed aggregation rule chosen to reduce policy instability.", styles["caption"])]
    seed_rows = [["Scenario", "Mean RMSE", "Seed SD", "Min-max", "Mean cost", "Cost seed SD"]]
    for _, r in stability.iterrows():
        seed_rows.append([r.scenario.replace("OOD ", ""), fmt(r.rmse_mean), fmt(r.rmse_seed_std), f"{fmt(r.rmse_min)}-{fmt(r.rmse_max)}", fmt(r.cost_mean), fmt(r.cost_seed_std)])
    s += [styled_table(seed_rows, [42*mm, 24*mm, 22*mm, 28*mm, 24*mm, 25*mm], styles)]
    s += [P("Table 3. Between-seed variability on the same locked paths; n = 5 training seeds.", styles["caption"])]
    s += [frontier_chart(summary, band_name, "OOD Merton jumps"), P(
        "Figure 5. In the jump stress, DQN improves on exact delta but remains north-east of the tuned band. The stronger baseline reverses the apparent RL conclusion.", styles["caption"])]
    s += [PageBreak()]

    s += [P("8. Discussion", styles["h1"])]
    s += [P(
        "Why does DQN improve relative to exact delta under stress? Exact daily rebalancing reacts strongly to a model-implied Greek and pays for every "
        "adjustment. The learned policy partially regularizes those reactions through its prior-holding state and cost-aware reward. When the model is "
        "misspecified, this inertia can reduce both overtrading and squared terminal loss. The effect is not uniquely neural: the tuned band encodes the "
        "same economic principle more efficiently in this one-dimensional problem.", styles["body"])]
    s += [P("8.1 Claim-evidence-limit map", styles["h2"])]
    s += [styled_table([
        ["Claim", "Evidence", "Limit"],
        ["DQN is cheaper than exact delta", "All five paired cost CIs below zero", "Synthetic proportional cost only"],
        ["DQN is more robust than exact delta", "Both OOD squared-P&amp;L CIs below zero", "Two designed shifts, not all misspecification"],
        ["Strong baselines change conclusions", "Band beats DQN overall", "Band tuned for one cost/reward calibration"],
        ["Training is reasonably stable", "Five-seed ranges disclosed", "Five seeds remain modest for final archival evidence"],
    ], [48*mm, 59*mm, 53*mm], styles)]
    s += [P("8.2 Threats to validity", styles["h2"])]
    s += [P(
        "The simulator is synthetic; volatility is observed; the call is European; costs are proportional; the action grid is discrete; and the local "
        "variance reward is not a direct terminal CVaR objective. The volatility-switch experiment reprices the option with current Black-Scholes volatility, "
        "which creates a controlled mark change but is not a full stochastic-volatility pricing model. Five seeds quantify, but do not eliminate, optimization "
        "uncertainty. These boundaries make the work a conference-level benchmark study rather than evidence of deployable trading performance.", styles["body"])]
    s += [PageBreak()]

    s += [P("9. Reproducibility and artifact standard", styles["h1"])]
    s += [P(
        "The full benchmark is generated by one command and produces per-seed checkpoints, learning histories, pathwise outcomes, validation traces, "
        "summary tables, bootstrap intervals, and machine-readable metadata. CI configuration, tests, an MIT license, citation metadata, and a research "
        "card are included. The report is generated from CSV evidence rather than transcribed values.", styles["body"])]
    s += [P("make test<br/>make benchmark<br/>make reports", styles["mono"])]
    s += [styled_table([
        ["Artifact", "Purpose"],
        ["output/conference/checkpoints/", "Five frozen Double DQN parameter sets"],
        ["output/conference/results/pathwise_results.csv", "225,000 policy-path outcomes"],
        ["output/conference/results/paired_bootstrap.csv", "Locked paired inference"],
        ["output/conference/results/band_validation.csv", "Baseline model-selection audit trail"],
        ["docs/research_card.md", "Claim boundary and intended-use disclosure"],
        [".github/workflows/ci.yml", "Automated tests and compilation"],
    ], [88*mm, 72*mm], styles)]
    s += [P("9.1 Required next steps for archival publication", styles["h2"])]
    s += [P(
        "A final archival submission should add at least ten seeds, continuous-control PPO/SAC, Heston-consistent option marks, nonlinear impact, multiple "
        "hedging instruments, and a historical walk-forward experiment. These are scoped extensions, not omitted evidence for the present synthetic claim.", styles["body"])]
    s += [PageBreak()]

    s += [P("10. Conclusion", styles["h1"])]
    s += [P(
        "A five-seed Double DQN ensemble learns a lower-turnover hedge and significantly improves both squared terminal P&amp;L and transaction cost relative "
        "to exact delta under volatility-switch and jump-diffusion distribution shifts. It does not dominate a validation-tuned delta no-trade band. The "
        "principal empirical lesson is therefore methodological: deep-hedging claims are only as credible as their friction-aware classical baselines. "
        "The released benchmark makes that comparison reproducible and exposes both optimization and path uncertainty.", styles["body"])]
    s += [P("References", styles["h1"])]
    refs = [
        "[1] Buehler, H., Gonon, L., Teichmann, J., and Wood, B. (2019). Deep Hedging. Quantitative Finance 19(8), 1271-1291. doi:10.1080/14697688.2019.1571683.",
        "[2] Kolm, P. N., and Ritter, G. (2019). Dynamic Replication and Hedging: A Reinforcement Learning Approach. Journal of Financial Data Science 1(1), 159-171.",
        "[3] Mnih, V. et al. (2015). Human-level control through deep reinforcement learning. Nature 518, 529-533.",
        "[4] van Hasselt, H., Guez, A., and Silver, D. (2016). Deep Reinforcement Learning with Double Q-learning. AAAI 30(1).",
        "[5] Whalley, A. E., and Wilmott, P. (1997). An asymptotic analysis of an optimal hedging model for option pricing with transaction costs. Mathematical Finance 7(3), 307-324.",
        "[6] Buehler, H. Deep Hedging reference implementation. https://github.com/hansbuehler/deephedging.",
        "[7] AI4Finance Foundation. FinRL. https://github.com/AI4Finance-Foundation/FinRL.",
    ]
    s += [P(r, styles["ref"]) for r in refs]
    s += [Spacer(1, 4*mm), P("Synthetic research only; not investment advice or evidence of live performance.", styles["small"])]
    doc.build(s)


def build_portfolio(e):
    styles = make_styles()
    summary, metadata = e["summary"], e["metadata"]
    band = metadata["selected_delta_band"]
    band_name = f"Delta band {band:.3f}"
    doc = ReportDocTemplate(str(PORTFOLIO), pagesize=A4, rightMargin=18*mm, leftMargin=18*mm, topMargin=17*mm, bottomMargin=17*mm,
                            title="Portfolio Case Study - RL Derivative Hedging", author="Quantitative Research Portfolio")
    s = [Spacer(1, 30*mm), P("QUANTITATIVE RESEARCH<br/>PORTFOLIO CASE STUDY", styles["title"]),
         P("Reinforcement learning for derivative hedging - from simulator to defensible evidence", styles["subtitle"]), Spacer(1, 16*mm)]
    s += [Table([
        [P("RESEARCH", styles["table_head"]), P("ENGINEERING", styles["table_head"]), P("JUDGMENT", styles["table_head"])],
        [P("Five seeds<br/>25k test paths<br/>Paired CIs", styles["cover_body"]), P("NumPy DQN<br/>Vector ledger<br/>CI + reproducibility", styles["cover_body"]), P("Strong baseline<br/>Negative results<br/>Claim boundaries", styles["cover_body"])],
    ], colWidths=[52*mm]*3, style=TableStyle([
        ("BACKGROUND",(0,0),(-1,0),BLUE),("BACKGROUND",(0,1),(-1,-1),HexColor("#132D4F")),
        ("BOX",(0,0),(-1,-1),0.7,HexColor("#7C9DBD")),("INNERGRID",(0,0),(-1,-1),0.4,HexColor("#7C9DBD")),
        ("VALIGN",(0,0),(-1,-1),"MIDDLE"),("LEFTPADDING",(0,0),(-1,-1),7),("RIGHTPADDING",(0,0),(-1,-1),7),
        ("TOPPADDING",(0,0),(-1,-1),7),("BOTTOMPADDING",(0,0),(-1,-1),7),
    ]))]
    s += [Spacer(1, 20*mm), P("The outcome", styles["subtitle"]),
          P("Built a reproducible benchmark that finds where RL helps, where it fails, and why the baseline determines the conclusion.", styles["title"]),
          Spacer(1, 12*mm), P("Portfolio edition | 4 September 2026", styles["subtitle"]), PageBreak()]

    s += [P("1. The challenge", styles["h1"])]
    s += [P(
        "A short-option desk must trade off hedge error against transaction costs. The assignment was not simply to train an RL agent; it was to create "
        "a result a professor or research interviewer could interrogate. I therefore treated accounting, data separation, baselines, and uncertainty as "
        "first-class engineering requirements.", styles["body"])]
    s += [evidence_chain()]
    s += [P("What I built", styles["h2"])]
    s += [styled_table([
        ["Layer", "Implementation", "Evidence"],
        ["Market", "GBM, regime switch, Merton jumps", "Deterministic path generators"],
        ["Control", "Double DQN, 21 hedge targets", "Five checkpoints and histories"],
        ["Finance", "Self-financing short-call ledger", "Scalar/vector equivalence test"],
        ["Baselines", "Exact delta and tuned no-trade band", "Validation audit trail"],
        ["Statistics", "Paired bootstrap and seed dispersion", "Pathwise CSVs and CIs"],
        ["Communication", "Conference paper and research card", "Rendered, source-driven PDFs"],
    ], [29*mm, 64*mm, 67*mm], styles)]
    s += [P("Key professional signal", styles["h2"])]
    s += [P(
        "The first DQN did not beat delta on risk. Instead of hiding that outcome, I corrected reward scaling, strengthened the baseline, separated validation "
        "from test, added multiple seeds, and reframed the contribution around a falsifiable benchmark result. That iteration demonstrates research judgment, "
        "not merely model training.", styles["body"])]
    s += [PageBreak()]

    s += [P("2. Results and capability", styles["h1"]), three_policy_chart(summary, band_name)]
    s += [P("Figure 1. The DQN gains robustness relative to exact delta under stress, but the tuned classical band is stronger overall.", styles["caption"])]
    exact = summary[summary.policy == "Exact delta"].set_index("scenario")
    dqn = summary[summary.policy == "DQN median ensemble"].set_index("scenario")
    rows = [["Scenario", "DQN RMSE", "Delta RMSE", "DQN cost", "Delta cost", "Interpretation"]]
    for scenario in ["GBM base 20%", "OOD volatility switch", "OOD Merton jumps"]:
        rows.append([
            scenario.replace("OOD ", ""), fmt(dqn.loc[scenario,"rmse"]), fmt(exact.loc[scenario,"rmse"]),
            fmt(dqn.loc[scenario,"mean_cost"]), fmt(exact.loc[scenario,"mean_cost"]),
            "Frontier shift" if scenario.startswith("GBM") else "DQN joint improvement",
        ])
    s += [styled_table(rows, [36*mm, 23*mm, 24*mm, 22*mm, 23*mm, 32*mm], styles)]
    s += [P("Capabilities demonstrated", styles["h2"])]
    s += [styled_table([
        ["Domain", "Demonstrated capability"],
        ["Quant finance", "Option pricing, Greeks, self-financing replication, tail-risk metrics"],
        ["Reinforcement learning", "Double DQN, replay, target networks, exploration, ensembling"],
        ["Experimental science", "Locked tests, validation-only tuning, OOD design, paired inference"],
        ["Software engineering", "Modular package, tests, CI, metadata, checkpoints, deterministic runs"],
        ["Research communication", "Claim-evidence-limit framing and publication-style reporting"],
    ], [45*mm, 115*mm], styles)]
    s += [P("How to review the work", styles["h2"])]
    s += [P(
        "Start with README.md and the conference paper. Then inspect docs/research_card.md for claim boundaries, "
        "output/conference/results/paired_bootstrap.csv for inference, and rlhedge/environment.py for the financial ledger.", styles["mono"])]
    s += [P("Next research step", styles["h2"])]
    s += [P(
        "Extend the benchmark to Heston-consistent option prices, nonlinear impact, PPO/SAC, and multi-option books. The current project is a defensible "
        "conference/workshop benchmark and a strong portfolio artifact; it is not presented as live-trading validation.", styles["body"])]
    doc.build(s)


def main():
    evidence = load_evidence()
    build_paper(evidence)
    build_portfolio(evidence)
    print(PAPER)
    print(PORTFOLIO)


if __name__ == "__main__":
    main()

