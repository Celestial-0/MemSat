"""Replay the published analyses and regenerate six publication-sized PNG figures."""

import json
import os
import shutil
import signal
import subprocess
import sys
from io import BytesIO
from pathlib import Path
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import statsmodels.api as sm
from PIL import Image, ImageChops, PngImagePlugin
from plotly.colors import sample_colorscale
from plotly.subplots import make_subplots


HERE = Path(__file__).resolve().parent
FIGURES = HERE.parent / "src" / "figures"
FIGURE_ARCHIVE = HERE.parent / "figures"
OVERLEAF_FIGURES = HERE.parent / "overleaf" / "fig"
DPI = 600
LAYOUT_DPI = 100
COLUMN_WIDTH = 3.5
PAGE_WIDTH = 7.16
INK = "#263442"
BLUE = "#236493"
TEAL = "#238579"
MUTED = "#8096a8"
ABILITY_COLORS = [BLUE, "#c47a18", "#666666", "#a34f79", TEAL, "#7565a0"]
ABILITY_MARKERS = ["circle", "triangle-down", "square", "diamond", "cross", "x"]
ABILITY_LINES = ["solid", "dash", "dot", "dashdot", "dash", "dot"]
DEPTHS = [1, 2, 4, 8, 16, 32]
BUDGETS = [128, 256, 512]
ABILITY_NAMES = {
    "single-session-assistant": "Assistant",
    "single-session-user": "User",
    "single-session-preference": "Preference",
    "multi-session": "Multi-session",
    "knowledge-update": "Knowledge update",
    "temporal-reasoning": "Temporal",
}
STAMP = "EXPLORATORY / SINGLE READER / NO-GO"
EXPORT_TIMEOUT_SECONDS = 45
PNG_EXPORT_WORKER = """
import sys
import plotly.io as pio

fig = pio.read_json(sys.argv[1])
sys.stdout.buffer.write(pio.to_image(fig, format="png", scale=float(sys.argv[2])))
"""


def render_png(fig, timeout=EXPORT_TIMEOUT_SECONDS):
    """Bound the entire Kaleido/Chrome lifecycle, including startup and shutdown."""
    with TemporaryDirectory(prefix="memsat-plotly-") as directory:
        source = Path(directory) / "figure.json"
        fig.write_json(source)
        with subprocess.Popen(
            [sys.executable, "-c", PNG_EXPORT_WORKER, str(source), str(DPI / LAYOUT_DPI)],
            stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
            start_new_session=os.name != "nt",
        ) as worker:
            try:
                png, errors = worker.communicate(timeout=timeout)
            except subprocess.TimeoutExpired as exc:
                if os.name == "nt":
                    subprocess.run(
                        ["taskkill", "/PID", str(worker.pid), "/T", "/F"],
                        capture_output=True, timeout=5, check=False,
                    )
                else:
                    os.killpg(worker.pid, signal.SIGKILL)
                worker.kill()
                worker.communicate(timeout=5)
                raise TimeoutError(
                    f"Plotly/Kaleido PNG export stalled for {timeout:g} seconds; "
                    "the export worker was stopped."
                ) from exc
            if worker.returncode:
                detail = errors.decode("utf-8", errors="replace")
                raise RuntimeError(f"Plotly/Kaleido PNG export failed: {detail}")
    return png


def fit(observations):
    x = pd.DataFrame(index=observations.index)
    x["intercept"] = 1.0
    x["depth"] = np.log2(observations["depth"]) - 2.5
    x["budget"] = np.log2(observations["budget"]) - 8
    x["interaction"] = x["depth"] * x["budget"]
    x["corpus_fraction"] = observations["corpus_fraction"]
    abilities = pd.get_dummies(observations["ability"], dtype=float)
    x = x.join(abilities.drop(columns="knowledge-update"))
    model = sm.GEE(
        observations["em"], x, observations["question"],
        family=sm.families.Binomial(), cov_struct=sm.cov_struct.Independence(),
    )
    return model.fit(ctol=1e-9)


def fit_summary(fit_result):
    ci = fit_result.conf_int()
    model_se = pd.Series(np.sqrt(fit_result.cov_naive.diagonal()), index=ci.index)
    return {
        term: {
            "estimate": float(fit_result.params[term]),
            "robust_se": float(fit_result.bse[term]),
            "model_se": float(model_se[term]),
            "ci95": ci.loc[term].tolist(),
            "p": float(fit_result.pvalues[term]),
        }
        for term in ("depth", "budget", "interaction")
    }


def figure(width, height, *, left=56, right=12, top=12, bottom=70):
    """Set a shared print layout in logical pixels, scaled to 600 dpi on export."""
    fig = go.Figure()
    fig.update_layout(
        template="none", width=round(width * LAYOUT_DPI), height=round(height * LAYOUT_DPI),
        margin=dict(l=left, r=right, t=top, b=bottom, pad=0, autoexpand=False),
        font=dict(family="Arial, Helvetica, sans-serif", size=10.4, color=INK),
        paper_bgcolor="white", plot_bgcolor="white", showlegend=False,
        hovermode=False,
    )
    return fig


def style_axes(fig):
    fig.update_xaxes(
        showline=True, linecolor="#9ba8b0", linewidth=0.7, zeroline=False,
        ticks="outside", ticklen=3, tickwidth=0.7, tickcolor="#9ba8b0",
        tickfont=dict(size=9.5), title_font=dict(size=10.5), title_standoff=5,
        showgrid=False, automargin=False,
    )
    fig.update_yaxes(
        showline=True, linecolor="#9ba8b0", linewidth=0.7, zeroline=False,
        ticks="outside", ticklen=3, tickwidth=0.7, tickcolor="#9ba8b0",
        tickfont=dict(size=9.5), title_font=dict(size=10.5), title_standoff=6,
        showgrid=True, gridcolor="#e2e7eb", gridwidth=0.6, automargin=False,
    )


def depth_axis(fig, axis="xaxis"):
    fig.update_layout(**{axis: dict(
        type="log", tickmode="array", tickvals=DEPTHS, ticktext=list(map(str, DEPTHS)),
        range=np.log10([0.9, 36]).tolist(), title_text="Retrieval depth, <i>K</i>",
    )})


def print_legend(fig, entries, *, columns=2, top=47, row_spacing=16, font_size=9.2):
    """Place a fixed legend in the print margin without Plotly's automatic wrapping."""
    width, height = fig.layout.width, fig.layout.height
    margin = fig.layout.margin
    plot_width = width - margin.l - margin.r
    plot_height = height - margin.t - margin.b
    cell_width = (width - 32) / columns
    symbols = {"circle": "●", "square": "■", "triangle-down": "▼",
               "diamond": "◆", "cross": "✚", "x": "×"}
    for index, (label, color, dash, marker) in enumerate(entries):
        row, column = divmod(index, columns)
        left = 16 + column * cell_width
        y = (top - row * row_spacing - margin.b) / plot_height
        fig.add_shape(
            type="line", xref="paper", yref="paper", y0=y, y1=y,
            x0=(left - margin.l) / plot_width, x1=(left + 24 - margin.l) / plot_width,
            line=dict(color=color, width=1.7, dash=dash),
        )
        if marker:
            fig.add_annotation(
                x=(left + 12 - margin.l) / plot_width, xref="paper", y=y, yref="paper",
                text=symbols[marker], showarrow=False, xanchor="center", yanchor="middle",
                font=dict(size=font_size + 1, color=color), borderpad=0,
            )
        fig.add_annotation(
            x=(left + 30 - margin.l) / plot_width, xref="paper", y=y, yref="paper",
            text=label, showarrow=False, xanchor="left", yanchor="middle",
            font=dict(size=font_size), borderpad=0,
        )


def save(fig, filename):
    """Render with Plotly/Kaleido and synchronize opaque, print-resolution PNGs."""
    if Path(filename).suffix != ".png":
        raise ValueError(f"Paper figures must use PNG: {filename}")
    started = perf_counter()
    print(f"Exporting {filename} (timeout: {EXPORT_TIMEOUT_SECONDS}s)...", file=sys.stderr, flush=True)
    fig.add_annotation(
        x=(fig.layout.width / 2 - fig.layout.margin.l)
          / (fig.layout.width - fig.layout.margin.l - fig.layout.margin.r),
        xref="paper", y=0, yref="paper", xanchor="center", yanchor="bottom",
        yshift=8 - fig.layout.margin.b, text=f"<b>{STAMP}</b>", showarrow=False,
        font=dict(size=8.9, color="#8b3545"),
    )
    image = Image.open(BytesIO(render_png(fig)))
    image = image.convert("RGB")
    bounds = ImageChops.difference(image, Image.new("RGB", image.size, "white")).getbbox()
    if bounds is None or min(bounds[:2]) == 0 or bounds[2] == image.width or bounds[3] == image.height:
        raise ValueError(f"Figure content extends beyond the PNG canvas: {filename}")
    metadata = PngImagePlugin.PngInfo()
    metadata.add_text("Title", Path(filename).stem)
    metadata.add_text("Description", STAMP)
    metadata.add_text("Software", "Plotly + Kaleido")
    target = FIGURES / filename
    target.parent.mkdir(parents=True, exist_ok=True)
    image.save(target, format="PNG", dpi=(DPI, DPI), pnginfo=metadata)
    destinations = [FIGURE_ARCHIVE]
    if OVERLEAF_FIGURES.parent.is_dir():
        destinations.append(OVERLEAF_FIGURES)
    for folder in destinations:
        folder.mkdir(parents=True, exist_ok=True)
        if target.resolve() != (folder / filename).resolve():
            shutil.copy2(target, folder / filename)
    print(f"Saved {filename} in {perf_counter() - started:.1f}s", file=sys.stderr, flush=True)


def plot_recall(questions, crossed):
    depths = np.arange(1, 33)
    counts = questions["gold_sessions"].to_numpy()
    gold = crossed[crossed["answerable"]].join(
        questions.set_index("question")["gold_sessions"], on="question"
    )
    matched = gold["retrieved_gold_sessions"]
    counts_for_trial = gold["gold_sessions"]
    observed = gold.assign(
        complete=matched.eq(counts_for_trial), partial=matched / counts_for_trial
    ).groupby("depth")[["complete", "partial"]].mean()
    fig = figure(COLUMN_WIDTH, 2.8, bottom=88)
    fig.add_trace(go.Scatter(
        x=depths, y=(counts[:, None] <= depths).mean(axis=0), mode="lines",
        line=dict(color=INK, width=1.6, dash="dash", shape="hv"), name="Oracle complete",
    ))
    fig.add_trace(go.Scatter(
        x=depths, y=np.minimum(1, depths / counts[:, None]).mean(axis=0), mode="lines",
        line=dict(color=INK, width=1.6, dash="dot"), name="Oracle partial",
    ))
    for term, label, color, marker in (
        ("complete", "Observed complete", BLUE, "circle"),
        ("partial", "Observed partial", TEAL, "square"),
    ):
        fig.add_trace(go.Scatter(
            x=observed.index, y=observed[term], mode="lines+markers", name=label,
            line=dict(color=color, width=1.6), marker=dict(size=5, symbol=marker),
        ))
    saturation = int(depths[(counts[:, None] <= depths).mean(axis=0) >= 0.995][0])
    fig.add_vline(x=saturation, line=dict(color="#9ba8b0", width=1, dash="dot"), layer="below")
    fig.add_annotation(
        x=np.log10(saturation), y=0.08, text=f"<i>K</i>* = {saturation}", showarrow=False,
        xanchor="right", xshift=-5, font=dict(size=9.5),
    )
    depth_axis(fig)
    fig.update_yaxes(title_text="Gold-session recall", range=[0, 1.05], dtick=0.25, tickformat=".0%")
    fig.update_layout(
        xaxis2=dict(domain=[0.57, 0.98], anchor="y2", type="log", range=np.log10([0.8, 40]).tolist(),
                    tickmode="array", tickvals=[1, 4, 32], ticktext=["1", "4", "32"]),
        yaxis2=dict(domain=[0.15, 0.56], anchor="x2", range=[0.25, 1.08],
                    tickmode="array", tickvals=[0.5, 1], tickformat=".0%"),
    )
    fig.add_shape(
        type="rect", xref="paper", yref="paper", x0=0.49, x1=1, y0=0.03, y1=0.65,
        line_width=0, fillcolor="white", layer="between",
    )
    recall_by_type = gold.assign(partial=matched / counts_for_trial).groupby(
        ["ability", "depth"]
    )["partial"].mean()
    for ability, label, color, marker, label_y in (
        ("single-session-assistant", "Assistant", BLUE, "circle", 0.21),
        ("multi-session", "Multi-session", ABILITY_COLORS[3], "diamond", 0.05),
    ):
        group = recall_by_type.loc[ability]
        fig.add_trace(go.Scatter(
            x=group.index, y=group, xaxis="x2", yaxis="y2", mode="lines+markers",
            line=dict(color=color, width=1.1), marker=dict(size=3.2, symbol=marker),
            name=label, showlegend=False,
        ))
        fig.add_annotation(
            x=0.99, xref="x2 domain", y=label_y, yref="y2 domain", text=label,
            xanchor="right", showarrow=False, bgcolor="white", borderpad=0,
            font=dict(size=7.8, color=color),
        )
    fig.add_annotation(
        x=0.57, xref="paper", y=0.60, yref="paper", text="Partial recall by type",
        xanchor="left", showarrow=False, font=dict(size=8.7),
    )
    style_axes(fig)
    fig.update_layout(
        xaxis2=dict(tickfont=dict(size=7.8), ticklen=2),
        yaxis2=dict(tickfont=dict(size=7.8), ticklen=2),
    )
    print_legend(fig, [
        ("Oracle complete", INK, "dash", None),
        ("Oracle partial", INK, "dot", None),
        ("Observed complete", BLUE, "solid", "circle"),
        ("Observed partial", TEAL, "solid", "square"),
    ])
    save(fig, "fig1_recall_ceiling_vs_observed.png")
    return observed


def plot_budget(cells, modeled):
    fig = figure(COLUMN_WIDTH, 2.35, left=58, bottom=68)
    for index, (_, group) in enumerate(cells.groupby("depth")):
        fig.add_trace(go.Scatter(
            x=group["budget"], y=group["rate"], mode="lines+markers", opacity=0.7,
            line=dict(color=MUTED, width=1.1, dash="dash"), marker=dict(size=3.6),
            name="Individual <i>K</i>", legendrank=2, showlegend=index == 0,
        ))
    pooled = modeled.groupby("budget")["em"].mean()
    fig.add_trace(go.Scatter(
        x=pooled.index, y=pooled, mode="lines+markers", name="Pooled across <i>K</i>",
        line=dict(color=BLUE, width=2.4), marker=dict(size=5.7), legendrank=1,
    ))
    for budget, value in pooled.items():
        fig.add_annotation(
            x=np.log10(budget), y=value, text=f"<b>{value:.2%}</b>", showarrow=False,
            yshift=13, font=dict(size=10.7, color=BLUE), bgcolor="white", borderpad=1,
        )
    fig.update_xaxes(
        type="log", tickmode="array", tickvals=BUDGETS, ticktext=list(map(str, BUDGETS)),
        range=np.log10([104, 630]).tolist(),
        title_text="Per-session budget, <i>B</i> (nominal tokens)",
    )
    fig.update_yaxes(title_text="Exact match", range=[0, 0.12], dtick=0.03, tickformat=".0%")
    style_axes(fig)
    print_legend(fig, [
        ("Pooled across <i>K</i>", BLUE, "solid", "circle"),
        ("Individual <i>K</i>", MUTED, "dash", "circle"),
    ], top=31)
    save(fig, "fig2_em_by_budget_b.png")


def plot_grid(cells):
    rates = cells["rate"].unstack().loc[DEPTHS, BUDGETS]
    counts = cells["n"].unstack().loc[DEPTHS, BUDGETS]
    fig = figure(COLUMN_WIDTH, 3.05, left=55, right=73, bottom=58, top=25)
    fig.add_trace(go.Heatmap(
        x=list(range(len(BUDGETS))), y=list(range(len(DEPTHS))), z=rates.to_numpy(),
        colorscale="Blues", zmin=0, zmax=0.12, xgap=2, ygap=2,
        colorbar=dict(
            title=dict(text="Exact<br>match", side="top", font=dict(size=9.5)),
            x=1.06, xpad=0, y=0.5, len=1, thickness=9, outlinewidth=0,
            tickvals=[0, 0.04, 0.08, 0.12], tickformat=".0%", tickfont=dict(size=9),
        ),
    ))
    for y, depth in enumerate(DEPTHS):
        for x, budget in enumerate(BUDGETS):
            rate = rates.loc[depth, budget]
            rgb = np.array(sample_colorscale("Blues", [rate / 0.12], colortype="tuple")[0])
            linear = np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)
            luminance = linear @ [0.2126, 0.7152, 0.0722]
            color = "white" if luminance < 0.179 else "#142638"
            fig.add_annotation(
                x=x, y=y, text=f"<b>{rate:.2%}</b><br><span style='font-size:8.5px'>"
                              f"<i>n</i> = {int(counts.loc[depth, budget])}</span>",
                showarrow=False, font=dict(size=11.2, color=color),
            )
    fig.update_xaxes(
        tickmode="array", tickvals=list(range(len(BUDGETS))), ticktext=list(map(str, BUDGETS)),
        range=[-0.5, 2.5], title_text="Budget, <i>B</i> (nominal tokens)",
    )
    fig.update_yaxes(
        tickmode="array", tickvals=list(range(len(DEPTHS))), ticktext=list(map(str, DEPTHS)),
        range=[5.5, -0.5], title_text="Retrieval depth, <i>K</i>",
    )
    style_axes(fig)
    fig.update_xaxes(showline=False, ticks="", title_font=dict(size=10))
    fig.update_yaxes(showline=False, ticks="", showgrid=False)
    save(fig, "fig3_kb_em_heatmap.png")


def plot_estimates(terms, mde):
    fig = make_subplots(rows=2, cols=1, row_heights=[1.5, 1], vertical_spacing=0.36)
    fig.update_layout(figure(COLUMN_WIDTH, 2.9, left=65, top=30, bottom=54).layout)
    for row in (1, 2):
        fig.add_vline(x=0, line=dict(color="#7e8b95", width=1), row=row, col=1,
                      exclude_empty_subplots=False)
    fig.update_xaxes(range=[-0.19, 0.55], tickvals=[0, 0.2, 0.4], row=1, col=1)
    fig.update_yaxes(range=[-0.45, 1.65], tickvals=[1, 0], ticktext=["Depth", "Budget"], row=1, col=1)
    fig.update_xaxes(
        range=[-0.055, 0.065], tickvals=[-0.04, 0, 0.04], tickformat=".2f",
        title_text="Coefficient (log-odds)", row=2, col=1,
    )
    fig.update_yaxes(range=[-0.65, 0.9], tickvals=[], row=2, col=1)
    for y, title in ((1.1, "(a) Depth and budget"), (0.4, "(b) Interaction and planned MDE")):
        fig.add_annotation(
            x=0, xref="paper", y=y, yref="paper", text=f"<b>{title}</b>",
            xanchor="left", showarrow=False, font=dict(size=10.5),
        )
    fig.add_vrect(x0=-mde, x1=mde, fillcolor="#e4eee9", line_width=0,
                  layer="below", row=2, col=1, exclude_empty_subplots=False)
    for bound in (-mde, mde):
        fig.add_vline(x=bound, line=dict(color="#92afa1", width=0.9, dash="dash"), row=2, col=1,
                      exclude_empty_subplots=False)
    fig.add_annotation(
        x=0, y=-0.53, text=f"Planned MDE: ±{mde:.4f}", showarrow=False,
        font=dict(size=8.8, color="#4d6e5f"), row=2, col=1,
    )
    for row, y, term in ((1, 1, "depth"), (1, 0, "budget"), (2, 0, "interaction")):
        point = terms[term]["estimate"]
        lo, hi = terms[term]["ci95"]
        color = TEAL if term == "interaction" else BLUE
        fig.add_trace(go.Scatter(
            x=[point], y=[y], mode="markers", marker=dict(size=6, color=color),
            error_x=dict(type="data", symmetric=False, array=[hi - point],
                         arrayminus=[point - lo], color=color, thickness=1.6, width=4),
            showlegend=False,
        ), row=row, col=1)
        fig.add_annotation(
            x=point, y=y, yshift=14, text=f"{point:+.4f} [{lo:+.4f}, {hi:+.4f}]",
            showarrow=False, font=dict(size=8.8, color=color), row=row, col=1,
        )
    style_axes(fig)
    fig.update_xaxes(showgrid=True, gridcolor="#e2e7eb", gridwidth=0.6)
    fig.update_yaxes(showgrid=False, showline=False, ticks="")
    save(fig, "fig4_interaction_estimate_mde.png")


def plot_abilities(questions, modeled):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.17)
    fig.update_layout(figure(PAGE_WIDTH, 2.85, left=55, top=30, bottom=92).layout)
    depths = np.arange(1, 33)
    accuracy = modeled.groupby(["ability", "depth"])["em"].mean()
    for (ability, label), color, marker, style in zip(
        ABILITY_NAMES.items(), ABILITY_COLORS, ABILITY_MARKERS, ABILITY_LINES
    ):
        observed = accuracy.loc[ability]
        gold = questions.loc[questions["ability"].eq(ability), "gold_sessions"].to_numpy()
        fig.add_trace(go.Scatter(
            x=observed.index, y=observed, mode="lines+markers", name=label,
            line=dict(color=color, dash=style, width=1.6), marker=dict(symbol=marker, size=5),
            legendgroup=ability,
        ), row=1, col=1)
        ceiling = (gold[:, None] <= depths).mean(axis=0)
        fig.add_trace(go.Scatter(
            x=depths, y=ceiling, mode="lines", showlegend=False, legendgroup=ability,
            line=dict(color=color, dash=style, width=1.6, shape="hv"),
        ), row=1, col=2)
        fig.add_trace(go.Scatter(
            x=DEPTHS, y=ceiling[np.array(DEPTHS) - 1], mode="markers", showlegend=False,
            marker=dict(color=color, symbol=marker, size=5), legendgroup=ability,
        ), row=1, col=2)
    depth_axis(fig)
    depth_axis(fig, "xaxis2")
    fig.update_yaxes(title_text="Exact match", range=[-0.008, 0.26], dtick=0.05, row=1, col=1)
    fig.update_yaxes(title_text="Oracle complete recall", range=[-0.035, 1.08], dtick=0.25, row=1, col=2)
    fig.update_yaxes(tickformat=".0%")
    for x, title in ((0, "(a) Observed exact match"), (0.585, "(b) Analytic session-recall ceiling")):
        fig.add_annotation(
            x=x, xref="paper", y=1.08, yref="paper", text=f"<b>{title}</b>",
            xanchor="left", showarrow=False, font=dict(size=10.5),
        )
    style_axes(fig)
    print_legend(fig, list(zip(ABILITY_NAMES.values(), ABILITY_COLORS, ABILITY_LINES, ABILITY_MARKERS)),
                  columns=3, font_size=9.8)
    save(fig, "fig5_em_by_k_ability.png")


def plot_latency(observations, crossed):
    fig = make_subplots(rows=1, cols=2, horizontal_spacing=0.18)
    fig.update_layout(figure(PAGE_WIDTH, 2.85, left=55, top=30, bottom=70).layout)
    latency = observations["latency_ms"].sort_values().reset_index(drop=True) / 1_000
    values, counts = np.unique(latency, return_counts=True)
    shares = counts.cumsum() / len(latency)
    fig.add_trace(go.Scatter(
        x=np.r_[values[0], values], y=np.r_[0, shares], mode="lines",
        line=dict(color=BLUE, width=2.1, shape="hv"),
    ), row=1, col=1)
    for fraction in (0.5, 0.95):
        value = latency.quantile(fraction)
        fig.add_shape(
            type="line", x0=value, x1=value, y0=0, y1=fraction,
            line=dict(color="#9ba8b0", width=1.1, dash="dot"), row=1, col=1,
        )
        fig.add_trace(go.Scatter(
            x=[value], y=[fraction], mode="markers", marker=dict(size=6, color=TEAL),
        ), row=1, col=1)
        fig.add_annotation(
            x=np.log10(value), y=fraction, xshift=9, yshift=-20, xanchor="left",
            text=f"p{int(fraction * 100)} = {value:.2f} s", showarrow=False,
            font=dict(size=9.6), row=1, col=1,
        )
    fig.update_xaxes(
        type="log", tickvals=[3, 6, 10, 30, 70], ticktext=["3", "6", "10", "30", "70"],
        range=np.log10([2.5, 80]).tolist(), title_text="Generation time (s)", row=1, col=1,
    )
    fig.update_yaxes(
        title_text="Cumulative share", range=[0, 1.05], dtick=0.25, tickformat=".0%", row=1, col=1,
    )
    by_budget = [
        crossed.loc[crossed["budget"].eq(b), "latency_ms"] / 1_000
        for b in BUDGETS
    ]
    for position, samples, color in zip((1, 2, 3), by_budget, ["#edf3f7", "#d7e5ef", "#b5d1e3"]):
        p5, q1, median, q3, p95 = samples.quantile([0.05, 0.25, 0.5, 0.75, 0.95])
        fig.add_trace(go.Box(
            x=[position], q1=[q1], median=[median], q3=[q3], lowerfence=[p5], upperfence=[p95],
            boxpoints=False, width=0.43, fillcolor=color, line=dict(color=BLUE, width=1.3),
        ), row=1, col=2)
        fig.add_annotation(
            x=position + 0.27, y=median, text=f"{median:.2f}", showarrow=False,
            xanchor="left", font=dict(size=9.6, color=BLUE), row=1, col=2,
        )
        fig.add_annotation(
            x=position, y=p95, yshift=11, text=f"{p95:.2f}", showarrow=False,
            font=dict(size=9.5), row=1, col=2,
        )
    fig.update_xaxes(
        title_text="Per-session budget, <i>B</i> (nominal tokens)",
        range=[0.5, 3.7], tickvals=[1, 2, 3], ticktext=list(map(str, BUDGETS)), row=1, col=2,
    )
    fig.update_yaxes(title_text="Generation time (s)", range=[0, 27], dtick=5, row=1, col=2)
    for x, title in ((0, f"(a) All records (<i>n</i> = {len(observations):,})"),
                     (0.59, f"(b) Crossed trials (<i>n</i> = {len(crossed):,})")):
        fig.add_annotation(
            x=x, xref="paper", y=1.08, yref="paper", text=f"<b>{title}</b>",
            xanchor="left", showarrow=False, font=dict(size=10.5),
        )
    fig.add_annotation(
        x=0.795, xref="paper", y=0, yref="paper", yshift=-44,
        text="Boxes: IQR; whiskers: p5–p95; labels: median and p95", showarrow=False,
        xanchor="center", yanchor="middle", font=dict(size=8.8),
    )
    style_axes(fig)
    save(fig, "fig6_latency_distribution.png")


def main():
    print("Replaying stored analyses...", file=sys.stderr, flush=True)
    FIGURES.mkdir(parents=True, exist_ok=True)
    questions = pd.read_csv(HERE / "questions.csv")
    observations = pd.read_csv(HERE / "pilot.csv")
    power = json.loads((HERE / "power.json").read_text(encoding="utf-8"))
    gate = json.loads((HERE / "go_no_go.json").read_text(encoding="utf-8"))
    depths = np.arange(1, questions["gold_sessions"].max() + 1)
    coverage = (questions["gold_sessions"].to_numpy()[:, None] <= depths).mean(axis=0)
    saturation_depth = int(depths[coverage >= 0.995][0])
    type_coverage = questions.assign(covered_at_1=questions["gold_sessions"].eq(1))
    type_coverage = type_coverage.groupby("ability")["covered_at_1"].agg(["size", "mean"])
    crossed = observations[observations["arm"].eq("A+G")]
    answerable = crossed[crossed["answerable"]]
    modeled = answerable[~answerable["refused"]]
    assert modeled["em"].isin([0, 1]).all()
    fit_result = fit(modeled)
    assert fit_result.converged
    terms = fit_summary(fit_result)
    no_preference = fit(modeled[modeled["ability"].ne("single-session-preference")])
    assert no_preference.converged
    np.testing.assert_allclose(
        fit_result.params[list(terms)], no_preference.params[list(terms)], atol=1e-8
    )
    np.testing.assert_allclose(
        fit_result.bse[list(terms)], no_preference.bse[list(terms)], atol=1e-8
    )
    sensitivity = {}
    for assumed in (0, 1):
        filled = answerable.assign(em=answerable["em"].mask(answerable["refused"], assumed))
        imputed_fit = fit(filled)
        assert imputed_fit.converged
        sensitivity[assumed] = {
            "em": float(filled["em"].mean()),
            "budget": float(imputed_fit.params["budget"]),
        }
    mde = power["interaction"]["mde_log_odds"]
    cell_em = modeled.groupby(["depth", "budget"])["em"].agg(rate="mean", n="size")
    print("Analysis complete; exporting six Plotly PNGs.", file=sys.stderr, flush=True)
    observed_recall = plot_recall(questions, crossed)
    plot_budget(cell_em.reset_index(), modeled)
    plot_grid(cell_em)
    plot_estimates(terms, mde)
    plot_abilities(questions, modeled)
    plot_latency(observations, crossed)
    print(json.dumps({
        "trials": len(observations),
        "crossed": len(crossed),
        "refusals": int(crossed["refused"].sum()),
        "unanswerable_trials": int((~crossed["answerable"]).sum()),
        "modeled": len(modeled),
        "questions": int(modeled["question"].nunique()),
        "ceiling": dict(zip(map(int, depths), coverage)),
        "ceiling_by_ability_at_1": type_coverage.to_dict("index"),
        "saturation_depth": saturation_depth,
        "median_history_sessions": {
            scale: float(questions[f"sessions_{scale}"].median()) for scale in ("s", "m")
        },
        "full_history_at_64": {
            scale: float(questions[f"sessions_{scale}"].le(64).mean())
            for scale in ("s", "m")
        },
        "em": float(modeled["em"].mean()),
        "em_by_budget": modeled.groupby("budget")["em"].agg(["size", "sum", "mean"]).to_dict("index"),
        "em_by_ability_depth": (
            modeled.groupby(["ability", "depth"])["em"].agg(["size", "sum", "mean"])
            .reset_index().to_dict("records")
        ),
        "missing_first_gold_rank": int(modeled["gold_rank"].isna().sum()),
        "terms": terms,
        "sensitivity": sensitivity,
        "gate": {key: gate[key] for key in ("outcome", "proceed")},
        "planned_design_mde": mde,
        "relative_to_planned_mde": abs(terms["interaction"]["estimate"]) / mde,
        "latency_s": latency_summary(observations["latency_ms"]),
        "latency_s_by_budget": {
            int(b): latency_summary(group["latency_ms"])
            for b, group in crossed.groupby("budget")
        },
        "prefill_512_records": int(observations["prefill_chunk_size"].eq(512).sum()),
        "prefill_unrecorded": int(observations["prefill_chunk_size"].isna().sum()),
        "p95_s_deep_b512": float(
            crossed.query("depth >= 4 and budget == 512")["latency_ms"].quantile(0.95) / 1_000
        ),
        "observed_recall": observed_recall.to_dict(),
    }, indent=2))


def latency_summary(samples_ms):
    q25, median, q75, p95 = samples_ms.quantile([0.25, 0.5, 0.75, 0.95]) / 1_000
    return {"median": float(median), "iqr": float(q75 - q25), "p95": float(p95)}


if __name__ == "__main__":
    main()
