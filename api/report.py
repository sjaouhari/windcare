"""Rapport PDF d'un evenement : frise du score et de la criticite, alerte, capteurs responsables."""
from __future__ import annotations

import io
from datetime import datetime

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import pandas as pd  # noqa: E402
from reportlab.lib import colors  # noqa: E402
from reportlab.lib.pagesizes import A4  # noqa: E402
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet  # noqa: E402
from reportlab.lib.units import cm  # noqa: E402
from reportlab.platypus import Image, Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle  # noqa: E402

from api import service  # noqa: E402
from windcare.models import MODEL_LABELS  # noqa: E402

INK, INK2, MUTED, GRID, BASE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9", "#c3c2b7"
SERIES, CRITICAL, BAND = "#2a78d6", "#d03b3b", "#f0efec"


def timeline_png(tl: dict) -> bytes:
    s = tl["series"]
    ts = pd.to_datetime(s["ts"])
    ev = tl["event"]
    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(10, 5.2), sharex=True, gridspec_kw={"height_ratios": [3, 2]})
    for ax in (ax1, ax2):
        ax.axvspan(pd.Timestamp(ev["event_start"]), pd.Timestamp(ev["event_end"]), color=BAND, zorder=0)
        ax.axvline(pd.Timestamp(ev["event_end"]), color=INK, lw=1)
        ax.grid(axis="y", color=GRID, lw=0.6)
        for side in ("top", "right"):
            ax.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            ax.spines[side].set_color(BASE)
        ax.tick_params(colors=MUTED, labelsize=8)
    ax1.plot(ts, s["score"], color=SERIES, lw=1.2)
    ax1.axhline(tl["threshold"], color=INK2, lw=1)
    ax1.text(ts[0], tl["threshold"], "  seuil", va="bottom", fontsize=8, color=INK2)
    ax1.set_ylabel("Score d'anomalie", color=INK2, fontsize=9)
    ax2.plot(ts, s["criticality"], color=SERIES, lw=1.2)
    ax2.axhline(tl["criticality_threshold"], color=INK2, lw=1)
    ax2.text(ts[0], tl["criticality_threshold"], "  seuil d'alerte (12 h)", va="bottom", fontsize=8, color=INK2)
    ax2.set_ylabel("Criticité", color=INK2, fontsize=9)
    label = "Fenêtre d'anomalie (journal)" if ev["event_label"] == "anomaly" else "Fenêtre évaluée (normale)"
    ax1.text(pd.Timestamp(ev["event_start"]), ax1.get_ylim()[1], " " + label, va="top", fontsize=8, color=INK2)
    if ev["event_label"] == "anomaly":
        ax1.text(pd.Timestamp(ev["event_end"]), ax1.get_ylim()[1], " panne", va="top", fontsize=8, color=INK)
    if tl["first_alarm"]:
        t = pd.Timestamp(tl["first_alarm"]["ts"])
        for ax in (ax1, ax2):
            ax.axvline(t, color=CRITICAL, lw=1.4)
        ax2.text(t, tl["criticality_threshold"] * 1.05, " ! alerte", color=CRITICAL, fontsize=8, va="bottom")
    ax2.xaxis.set_major_formatter(mdates.DateFormatter("%d/%m"))
    fig.tight_layout()
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=160)
    plt.close(fig)
    return buf.getvalue()


def event_report_pdf(run: str, model: str, eid: int) -> bytes:
    tl = service.timeline(run, model, eid)
    if tl is None:
        raise FileNotFoundError(f"pas de resultats pour l'evenement {eid} / modele {model}")
    top = service.top_sensors(run, model, eid)
    ev = tl["event"]
    styles = getSampleStyleSheet()
    small = ParagraphStyle("small", parent=styles["BodyText"], fontSize=8.5, leading=11)
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.4 * cm,
                            bottomMargin=1.4 * cm, title=f"WindCARE - événement {eid}")
    story = [
        Paragraph(f"WindCARE - Rapport de surveillance, événement {eid}", styles["Title"]),
        Paragraph(f"Parc {ev['farm']}, turbine {ev['asset_id']} - modele : {MODEL_LABELS.get(model, model)} - "
                  f"généré le {datetime.now():%d/%m/%Y %H:%M}", small),
        Spacer(1, 8),
    ]
    alarm = tl["first_alarm"]
    if ev["event_label"] == "anomaly":
        verdict = (f"Alerte levée le {pd.Timestamp(alarm['ts']):%d/%m/%Y %H:%M}, soit "
                   f"{alarm['lead_time_h'] / 24:.1f} jours avant la panne inscrite au journal."
                   if alarm and alarm["lead_time_h"] >= 0 else "Aucune alerte avant la panne.")
    else:
        verdict = ("Période normale : aucune fausse alerte." if not alarm
                   else f"Fausse alerte levée le {pd.Timestamp(alarm['ts']):%d/%m/%Y %H:%M}.")
    info = [
        ["Type d'événement", "Anomalie menant à une panne" if ev["event_label"] == "anomaly" else "Fonctionnement normal"],
        ["Description (journal)", Paragraph(ev["event_description"] or "-", small)],
        ["Fenêtre évaluée", f"{pd.Timestamp(ev['event_start']):%d/%m/%Y %H:%M} -> "
                            f"{pd.Timestamp(ev['event_end']):%d/%m/%Y %H:%M}"],
        ["Seuil du score", f"{tl['threshold']:.3f} (quantile {tl['detection']['threshold_quantile']} de la validation)"],
        ["Criticité maximale", str(max(tl["series"]["criticality"]))],
        ["Conclusion", Paragraph(f"<b>{verdict}</b>", small)],
    ]
    t = Table(info, colWidths=[4.2 * cm, 13.3 * cm])
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8.5), ("TEXTCOLOR", (0, 0), (0, -1), colors.HexColor(INK2)),
                           ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor(GRID)),
                           ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    story += [t, Spacer(1, 10), Image(io.BytesIO(timeline_png(tl)), width=17.5 * cm, height=9.1 * cm), Spacer(1, 8)]
    story.append(Paragraph(f"Capteurs qui s'écartent le plus (24 h avant le pas {top['end_step']})", styles["Heading3"]))
    rows = [["Capteur", "Description", "Sous-système", "Part de l'écart", "Sens"]]
    for s in top["sensors"][:6]:
        rows.append([s["sensor"], Paragraph(s["description"], small), Paragraph(s["subsystem_label"], small),
                     f"{s['share'] * 100:.1f} %", "plus haut que prévu" if s["mean_z"] > 0 else "plus bas que prévu"])
    t2 = Table(rows, colWidths=[2.6 * cm, 6.2 * cm, 4.2 * cm, 2.2 * cm, 2.6 * cm], repeatRows=1)
    t2.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), 8), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor(BAND)),
                            ("LINEBELOW", (0, 0), (-1, -1), 0.3, colors.HexColor(GRID)),
                            ("VALIGN", (0, 0), (-1, -1), "TOP")]))
    sub = ", ".join(f"{s['label']} ({s['share'] * 100:.0f} %)" for s in top["subsystems"][:4])
    story += [Paragraph(f"<b>Sous-systèmes à inspecter en priorité :</b> {sub}", small), Spacer(1, 4), t2]
    doc.build(story)
    return buf.getvalue()
