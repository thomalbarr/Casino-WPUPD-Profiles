# app.py — PyScript/Pyodide version of your NWPUPD histogram tool
# This adapts the original Matplotlib+widgets code into an HTML+PyScript app
# that runs fully in the browser. No server required.

from js import document
# Force non-interactive backend before importing pyplot
import matplotlib as _mpl
_mpl.use("agg")

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
import io, base64
from math import isfinite
from pyodide.ffi import create_proxy

def _report_error(msg):
    try:
        from js import document
        box = document.getElementById("py-errors")
        if box:
            box.style.display = "block"
            box.textContent = str(msg)
    except Exception:
        pass


# --- Configuration ---
MEAN_VALUE = 100
STD_DEV = 10
DEFAULT_TOTAL = 1000
SLIDER_MAX = 400  # per-bin cap, like your original

# Bin edges (copied from your script)
BIN_EDGES = [40, 50, 60, 70, 80, 90, 100, 110, 120, 130, 140, 150, 160, 170, 180, 190, 200, 220, 240, 260, 280, 300, 320, 340, 360, 380, 400]
NUM_BINS = len(BIN_EDGES) - 1
BIN_CENTERS = np.array([(BIN_EDGES[i] + BIN_EDGES[i+1]) / 2 for i in range(NUM_BINS)])
BIN_WIDTHS = np.array([BIN_EDGES[i+1] - BIN_EDGES[i] for i in range(NUM_BINS)])

# --- App State ---
_proxies = {"slider": [], "total": None, "reset": None}
state = {
    "total_count": DEFAULT_TOTAL,
    "counts": None,
    "initial_counts": None
}

rng = np.random.default_rng(42)  # deterministic for repeatable start

def _initial_counts(total):
    # Generate initial distribution then bin to counts
    random_numbers = rng.normal(loc=MEAN_VALUE, scale=STD_DEV, size=total)
    hist_counts, _ = np.histogram(random_numbers, bins=BIN_EDGES)
    return hist_counts.astype(int).tolist()

def compute_mean(counts, total):
    if total <= 0:
        return 0.0
    s = float(sum(counts))
    if s <= 0:
        return 0.0
    # Use the target total (not actual sum) for mean weight, like original
    weighted = sum(BIN_CENTERS[i] * counts[i] for i in range(NUM_BINS))
    return float(weighted / total)

def get_dynamic_color(index, new_mean):
    # Port of your HSV-based coloring split at the midpoint nearest to mean
    midpoint = int(np.argmin(np.abs(BIN_CENTERS - new_mean)))
    if index < midpoint:
        normalized_position = index / (midpoint - 1) if midpoint > 1 else 0
        rgb = mcolors.hsv_to_rgb([0.2 * normalized_position, 1, 1])
        return mcolors.to_hex(rgb)
    else:
        denom = (NUM_BINS - midpoint - 1)
        normalized_position = (index - midpoint) / denom if denom > 0 else 0
        rgb = mcolors.hsv_to_rgb([0.33, 1, 1 - 0.5 * normalized_position])
        return mcolors.to_hex(rgb)

def render_plot(counts, total):
    # Compose Matplotlib figure and return as base64 PNG
    fig, ax = plt.subplots(figsize=(11, 5.2))
    ax.set_title("NWPUPD and Floor Average")
    ax.set_xlabel("NWPUPD")
    ax.set_ylabel("Number of EGMs")

    # Bars
    new_mean = compute_mean(counts, total)
    colors = [get_dynamic_color(i, new_mean) for i in range(NUM_BINS)]
    ax.bar(BIN_CENTERS, counts, width=BIN_WIDTHS, edgecolor="black", alpha=0.8, color=colors)

    # Mean line and labels
    ax.axvline(new_mean, color="black", linestyle="dotted", linewidth=2)
    ax.text(0.99, 0.97, f"Mean: {new_mean:.2f}", transform=ax.transAxes, ha="right",
            va="top", fontsize=11, bbox=dict(facecolor="white", edgecolor="black", alpha=0.9))
    net_win = total * new_mean
    ax.text(0.99, 0.90, f"Net Win: ${net_win:,.0f}", transform=ax.transAxes, ha="right",
            va="top", fontsize=11, bbox=dict(facecolor="white", edgecolor="black", alpha=0.9))

    ax.margins(x=0.02)
    ax.grid(axis="y", linestyle=":", alpha=0.4)

    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=144, bbox_inches="tight")
    plt.close(fig)
    buf.seek(0)
    b64 = base64.b64encode(buf.read()).decode("ascii")
    return b64, new_mean, net_win

def rebalance(counts, total, modified_index=None):
    # Adjust other bins so the sum equals 'total', mimicking original behavior
    s = sum(counts)
    diff = s - total
    if diff == 0:
        return counts

    # We attempt up to two passes to resolve residuals
    for _ in range(2):
        if diff == 0:
            break
        if diff > 0:
            # Need to reduce other sliders
            for i in range(NUM_BINS):
                if i == modified_index:
                    continue
                if diff == 0:
                    break
                if counts[i] > 0:
                    reduction = min(diff, counts[i])
                    counts[i] -= reduction
                    diff -= reduction
        else:
            # Need to increase other sliders
            need = -diff
            for i in range(NUM_BINS):
                if i == modified_index:
                    continue
                if need == 0:
                    break
                cap = SLIDER_MAX - counts[i]
                if cap > 0:
                    add = min(need, cap)
                    counts[i] += add
                    need -= add
            diff = -need

    return counts

def _update_meta(mean, netwin, counts, total):
    document.getElementById("mean").textContent = f"{mean:.2f}"
    document.getElementById("netwin").textContent = f"${netwin:,.0f}"
    document.getElementById("sumNow").textContent = f"{sum(counts)}"
    document.getElementById("sumTarget").textContent = f"{total}"

def _update_plot(counts, total):
    b64, mean, netwin = render_plot(counts, total)
    document.getElementById("plot").setAttribute("src", "data:image/png;base64," + b64)
    _update_meta(mean, netwin, counts, total)

def _update_slider_value_display(i, val):
    document.getElementById(f"val-{i}").textContent = str(val)
    document.getElementById(f"sl-{i}").value = str(val)

def _build_slider_row(i, label, value):
    row = document.createElement("div")
    row.setAttribute("class", "slider-row")

    lab = document.createElement("label")
    lab.setAttribute("for", f"sl-{i}")
    lab.textContent = label

    rng = document.createElement("input")
    rng.setAttribute("type", "range")
    rng.setAttribute("min", "0")
    rng.setAttribute("max", str(SLIDER_MAX))
    rng.setAttribute("step", "1")
    rng.setAttribute("id", f"sl-{i}")
    rng.value = str(value)

    val = document.createElement("div")
    val.setAttribute("class", "value")
    val.setAttribute("id", f"val-{i}")
    val.textContent = str(value)

    def on_input(evt):
        try:
            new_val = int(evt.target.value)
        except Exception:
            return
        state["counts"][i] = new_val
        # Rebalance all other bins to hit target
        rebalance(state["counts"], state["total_count"], modified_index=i)
        # Reflect adjusted values back into DOM
        for k in range(NUM_BINS):
            _update_slider_value_display(k, state["counts"][k])
        _update_plot(state["counts"], state["total_count"])

    prox = create_proxy(on_input)
    rng.addEventListener("input", prox)
    _proxies["slider"].append(prox)

    row.appendChild(lab)
    row.appendChild(rng)
    row.appendChild(val)
    return row

def _render_all_sliders():
    holder = document.getElementById("sliders")
    holder.innerHTML = ""
    for i in range(NUM_BINS):
        label = f"{int(BIN_EDGES[i])}–{int(BIN_EDGES[i+1])}"
        holder.appendChild(_build_slider_row(i, label, state["counts"][i]))

def on_total_change(evt):
    try:
        new_total = int(evt.target.value)
        if new_total <= 0:
            return
    except Exception:
        return
    state["total_count"] = new_total
    # Try proportional scaling to preserve shape, then rebalance residuals
    s = sum(state["counts"])
    if s > 0:
        scale = new_total / s
        scaled = [min(SLIDER_MAX, int(round(c * scale))) for c in state["counts"]]
        state["counts"] = scaled
    rebalance(state["counts"], state["total_count"], modified_index=None)
    # Reflect into UI
    for k in range(NUM_BINS):
        _update_slider_value_display(k, state["counts"][k])
    _update_plot(state["counts"], state["total_count"])

def on_reset(evt):
    state["counts"] = state["initial_counts"][:]
    state["total_count"] = DEFAULT_TOTAL
    document.getElementById("totalCount").value = str(DEFAULT_TOTAL)
    for k in range(NUM_BINS):
        _update_slider_value_display(k, state["counts"][k])
    _update_plot(state["counts"], state["total_count"])

def init():
    try:
        # Seed state
        state["counts"] = _initial_counts(DEFAULT_TOTAL)
        state["initial_counts"] = state["counts"][:]

        # Wire top controls
        total_el = document.getElementById("totalCount")
        total_el.value = str(DEFAULT_TOTAL)
        total_proxy = create_proxy(on_total_change)
        total_el.addEventListener("change", total_proxy)
        _proxies["total"] = total_proxy

        reset_proxy = create_proxy(on_reset)
        document.getElementById("reset").addEventListener("click", reset_proxy)
        _proxies["reset"] = reset_proxy

        # Build sliders and initial plot
        _render_all_sliders()
        _update_plot(state["counts"], state["total_count"])
    except Exception as e:
        _report_error(e)
