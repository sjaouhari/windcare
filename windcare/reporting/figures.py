"""Figures du rapport (reports/figures/*.png)."""
from __future__ import annotations

import json
import logging

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from windcare.config import Paths  # noqa: E402
from windcare.data.loader import load_events  # noqa: E402
from windcare.models import MODEL_LABELS  # noqa: E402

log = logging.getLogger(__name__)

INK, INK2, MUTED, GRID, BASE, SURF = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7", "#fcfcfb"
SERIES = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4", "#008300", "#6250d6", "#e34948"]

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": BASE, "axes.labelcolor": INK2, "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
    "axes.spines.top": False, "axes.spines.right": False, "font.size": 9.5, "axes.titlesize": 11,
    "axes.titleweight": "bold", "axes.titlecolor": INK, "axes.titlelocation": "left", "legend.frameon": False,
})


def _save(fig, name: str) -> None:
    p = Paths().ensure().figures / name
    fig.tight_layout()
    fig.savefig(p, dpi=170)
    plt.close(fig)
    log.info("figure %s", p)


def fig_dataset() -> None:
    ev = load_events()
    fig, axes = plt.subplots(1, 3, figsize=(12, 3.4))
    # 1. evenements par parc
    ax = axes[0]
    farms = ["A", "B", "C"]
    an = [int(((ev.farm == f) & (ev.event_label == "anomaly")).sum()) for f in farms]
    no = [int(((ev.farm == f) & (ev.event_label == "normal")).sum()) for f in farms]
    x = np.arange(3)
    ax.bar(x - 0.19, an, 0.36, color=SERIES[1], label="avant panne")
    ax.bar(x + 0.19, no, 0.36, color=SERIES[0], label="normal")
    for i in range(3):
        ax.text(x[i] - 0.19, an[i] + 0.5, an[i], ha="center", color=INK2, fontsize=8.5)
        ax.text(x[i] + 0.19, no[i] + 0.5, no[i], ha="center", color=INK2, fontsize=8.5)
    ax.set_xticks(x, [f"Parc {f}" for f in farms]); ax.grid(axis="x", visible=False)
    ax.set_title("Événements par parc"); ax.legend(loc="upper left")
    # 2. duree de la periode surveillee
    ax = axes[1]
    for i, f in enumerate(farms):
        d = ev.loc[ev.farm == f, "pred_days"].dropna()
        ax.scatter(d, np.full(len(d), i) + np.random.default_rng(i).uniform(-0.15, 0.15, len(d)),
                   s=22, color=SERIES[0], alpha=0.75, edgecolor=SURF, linewidth=1)
    ax.set_yticks(range(3), [f"Parc {f}" for f in farms]); ax.set_xlabel("jours de prédiction")
    ax.set_title("Durée de la période surveillée"); ax.grid(axis="y", visible=False)
    # 3. part des points en fonctionnement normal
    ax = axes[2]
    vals = [ev.loc[ev.farm == f, "normal_frac_train"].mean() * 100 for f in farms]
    ax.barh(range(3), vals, color=SERIES[0], height=0.5)
    for i, v in enumerate(vals):
        ax.text(v + 1, i, f"{v:.0f} %", va="center", color=INK2, fontsize=8.5)
    ax.set_yticks(range(3), [f"Parc {f}" for f in farms]); ax.set_xlim(0, 110); ax.grid(axis="y", visible=False)
    ax.set_title("Apprentissage en statut normal (0 ou 2)")
    _save(fig, "01_dataset.png")


def fig_care(run: str) -> None:
    d = Paths().run_dir(run)
    summ = pd.read_csv(d / "care_summary.csv")
    t = summ[summ["split"] == "test"].sort_values("care")
    if t.empty:
        return
    labels = [MODEL_LABELS.get(m, m) for m in t["model"]]
    fig, axes = plt.subplots(1, 5, figsize=(15, 3.4), sharey=True, gridspec_kw={"width_ratios": [1.4, 1, 1, 1, 1]})
    for ax, (col, title) in zip(axes, [("care", "Score CARE (test)"), ("coverage", "Couverture"),
                                      ("accuracy", "Exactitude"), ("reliability", "Fiabilité"),
                                      ("earliness", "Précocité")]):
        ax.barh(labels, t[col], color=SERIES[0], height=0.55)
        for i, v in enumerate(t[col]):
            ax.text(v + 0.01, i, f"{v:.2f}", va="center", fontsize=8.5, color=INK2)
        ax.set_xlim(0, 1.12); ax.set_title(title); ax.grid(axis="y", visible=False)
    _save(fig, "02_care_modeles.png")

    det = pd.read_csv(d / "care_events.csv")
    det = det[(det["event_label"] == "anomaly") & det["detected"] & (det["lead_time_days"] >= 0)]
    order = list(t["model"])
    fig, ax = plt.subplots(figsize=(8, 3.4))
    for i, m in enumerate(order):
        v = det.loc[det["model"] == m, "lead_time_days"]
        ax.scatter(v, np.full(len(v), i) + np.random.default_rng(i).uniform(-0.13, 0.13, len(v)), s=26,
                   color=SERIES[0], alpha=0.7, edgecolor=SURF, linewidth=1)
        if len(v):
            ax.plot([v.median()] * 2, [i - 0.3, i + 0.3], color=INK, lw=1.6)
    ax.set_yticks(range(len(order)), [MODEL_LABELS.get(m, m) for m in order]); ax.grid(axis="y", visible=False)
    ax.set_xlabel("jours entre la première alerte et la panne (trait : médiane)")
    ax.set_title("Avance d'alerte des pannes détectées (95 événements)")
    _save(fig, "03_avance_alerte.png")


def fig_ablation(run: str) -> None:
    d = Paths().run_dir(run)
    f = d / "ablation_anonymization.csv"
    if f.exists():
        a = pd.read_csv(f)
        a = a[a["split"].isin(["dev", "test", "all"])]
        fig, ax = plt.subplots(figsize=(6.5, 3.2))
        splits = ["dev", "test", "all"]
        x = np.arange(len(splits))
        for k, (m, lab) in enumerate([("autoencoder", "avec descriptions"), ("autoencoder_blind", "capteurs anonymes")]):
            vals = [a.loc[(a.model == m) & (a.split == s), "care"].squeeze() if ((a.model == m) & (a.split == s)).any()
                    else np.nan for s in splits]
            ax.bar(x + (k - 0.5) * 0.36, vals, 0.34, color=SERIES[k], label=lab)
            for xi, v in zip(x, vals):
                if v == v:
                    ax.text(xi + (k - 0.5) * 0.36, v + 0.01, f"{v:.2f}", ha="center", fontsize=8.5, color=INK2)
        ax.set_xticks(x, ["dev", "test", "95 événements"]); ax.set_ylim(0, 1); ax.grid(axis="x", visible=False)
        ax.set_title("Autoencodeur : effet de l'anonymisation (CARE)"); ax.legend(loc="upper left", ncols=2)
        _save(fig, "04_anonymisation.png")
    f = d / "ablation_sensitivity.csv"
    if f.exists():
        s = pd.read_csv(f)
        fig, ax = plt.subplots(figsize=(6.5, 3.4))
        for k, (ct, g) in enumerate(s.groupby("criticality_threshold")):
            g = g.sort_values("threshold_quantile")
            ax.plot(range(len(g)), g["care"], marker="o", color=SERIES[k], lw=2, ms=6, label=f"alerte à {ct} pas ({ct / 6:.0f} h)")
        ax.set_xticks(range(len(g)), [str(q) for q in g["threshold_quantile"]])
        ax.set_xlabel("quantile du seuil (validation)"); ax.set_ylabel("CARE")
        ax.set_title(f"Sensibilité des réglages ({MODEL_LABELS.get(s['model'].iloc[0], s['model'].iloc[0])})")
        ax.legend(loc="upper right")
        _save(fig, "05_sensibilite.png")


def fig_examples(run: str, n: int = 3) -> None:
    from api import report, service
    d = Paths().run_dir(run)
    det = pd.read_csv(d / "care_events.csv")
    model = service.default_model(run)
    sub = det[(det["model"] == model) & (det["event_label"] == "anomaly") & det["detected"]]
    picks = sub.sort_values("lead_time_days", ascending=False).head(n)["event_id"].tolist()
    miss = det[(det["model"] == model) & (det["event_label"] == "anomaly") & ~det["detected"]]["event_id"].head(1).tolist()
    for eid in picks + miss:
        tl = service.timeline(run, model, int(eid))
        (Paths().figures / f"06_frise_evenement_{int(eid)}.png").write_bytes(report.timeline_png(tl))


def make_all(run: str = "main") -> None:
    fig_dataset()
    fig_care(run)
    fig_ablation(run)
    fig_examples(run)
