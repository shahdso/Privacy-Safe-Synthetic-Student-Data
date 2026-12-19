# F1 - Interactive Plotly dashboard (reads the CSV files made by the export cell)
import os, shutil, pandas as pd, plotly.express as px, plotly.graph_objects as go

PBI = os.environ.get("PBI_DIR", "/content/powerbi")            # folder with the exported CSV files
if not os.path.exists(PBI) and os.path.exists("/content/powerbi_data.zip"):
    shutil.unpack_archive("/content/powerbi_data.zip", PBI)
csv = lambda name: pd.read_csv(f"{PBI}/{name}.csv")

by_state, compare = csv("students_by_state"), csv("students_vs_nonstudents")
fidelity, privacy = csv("fidelity"), csv("privacy")
scal, log = csv("scalability"), csv("training_log")
facts = pd.read_csv(f"{PBI}/key_facts.csv", index_col=0)          # E1 output: full real_test vs 50k synthetic rows
# Spark timings as printed in the notebook: A6 (CSV vs Parquet query) and C5 (join strategies)
perf = pd.DataFrame({"test": ["Query on CSV", "Query on Parquet", "SortMergeJoin (shuffle)", "BroadcastHashJoin"],
                     "seconds": [18.0, 1.9, 29.3, 23.0]})
compare["group"] = compare["is_student"].astype(str).map({"0": "Not student", "1": "Student"})
SIZE = {10000: "10k", 100000: "100k", 500000: "500k"}
COL = {"CTGAN": "#1f77b4", "GaussianCopula": "#ff7f0e", "Real holdout (reference)": "#7f7f7f", "Real": "#7f7f7f"}
figs = []

# 1) Map: students by state
f = px.choropleth(by_state, locations="state_code", locationmode="USA-states", scope="usa", color="students",
                  hover_data={"disability_rate": ":.1%", "insured_rate": ":.1%", "employed_rate": ":.1%"},
                  color_continuous_scale="Blues", title="Students aged 16-30 by state (hover for rates)")
figs.append(f)

# 2) Students vs non-students, with a dropdown to pick the measure
metrics = {"Disability rate": "disability_rate", "Health insurance rate": "insured_rate",
           "Internet at home": "internet_rate", "Employment rate": "employed_rate"}
f = go.Figure()
for g, c in [("Student", "#1f77b4"), ("Not student", "#ff7f0e")]:
    d = compare[compare.group == g]
    f.add_bar(x=d.age_group, y=d.disability_rate, name=g, marker_color=c)
f.update_layout(barmode="group", title="Students vs non-students by age (15.9M persons)", yaxis_tickformat=".0%",
                updatemenus=[dict(x=1, y=1.18, buttons=[dict(label=k, method="restyle",
                    args=[{"y": [compare[compare.group == g][v] for g in ["Student", "Not student"]]}])
                    for k, v in metrics.items()])])
figs.append(f)

# 3) Fidelity vs training size
d = fidelity[fidelity.model != "Real data (reference)"].copy(); d["size"] = d.train_rows.map(SIZE)
f = px.line(d, x="size", y="quality", color="model", markers=True, color_discrete_map=COL,
            hover_data=["column_shapes", "pair_trends"], title="Fidelity vs training size (higher = more realistic)")
ref = fidelity.loc[fidelity.model == "Real data (reference)", "quality"].item()
f.add_hline(y=ref, line_dash="dash", line_color="gray", annotation_text=f"Real vs real = {ref}%")
f.update_layout(yaxis_title="Quality score (%)", xaxis_title="Real training rows", yaxis_range=[80, 100])
figs.append(f)

# 4) Privacy: distance to the closest real record
d = privacy.copy(); d["size"] = d.train_rows.map(SIZE)
f = px.bar(d, x="size", y="median_DCR", color="model", barmode="group", color_discrete_map=COL,
           hover_data=["exact_copies_%"], log_y=True,
           title="Privacy: distance to closest real record (higher = safer)")
f.update_layout(yaxis_title="Median DCR (log scale)", xaxis_title="Real training rows")
figs.append(f)

# 5) Real vs synthetic: key rates from E1 (key_facts), with a dropdown to pick the rate
rows = {"Employed %": "employed %", "Disability %": "disability %", "Insured %": "insured %", "Undergraduate %": "undergraduate %"}
rates = facts.loc[list(rows.values())].T
rates.columns = list(rows.keys())
rates.index = ["Real" if i == "Real (test)" else i for i in rates.index]
order = ["Real"] + [f"{m} {s}" for m in ["GaussianCopula", "CTGAN"] for s in ["10k", "100k", "500k"]]
rates = rates.reindex(order).round(1)
colors = ["#7f7f7f"] + ["#ff7f0e"] * 3 + ["#1f77b4"] * 3
first = "Disability %"
f = go.Figure(go.Bar(x=rates.index, y=rates[first], marker_color=colors, text=rates[first], textposition="outside"))
f.update_layout(title="Real (grey) vs synthetic: are the real rates kept?",
                yaxis_title="%", updatemenus=[dict(x=1, y=1.18, buttons=[dict(label=c, method="restyle",
                    args=[{"y": [rates[c]], "text": [rates[c]]}]) for c in ["Disability %", "Employed %", "Insured %", "Undergraduate %"]])])
figs.append(f)

# 6) Scalability: time vs data size and cores
d = scal.copy(); d["cores"] = d.cores.astype(str) + " core(s)"
f = px.line(d, x="data_pct", y="seconds", color="cores", markers=True,
            title="Scalability: time vs data size (2.69x speedup with 4 cores)")
f.update_layout(xaxis_title="Share of the person data (%)", yaxis_title="Time (s)")
figs.append(f)

# 7) Spark optimisations
f = px.bar(perf, x="seconds", y="test", orientation="h", text="seconds",
           title="Spark optimisations (seconds)")
f.update_layout(yaxis_title="", xaxis_title="Time (s)")
figs.append(f)

# 8) Training time
d = log.copy(); d["size"] = d.train_rows.map(SIZE)
f = px.bar(d, x="size", y="train_s", color="synthesizer", barmode="group", log_y=True, color_discrete_map=COL,
           text="train_s", title="Synthesizer training time (log scale)")
f.update_layout(yaxis_title="Seconds", xaxis_title="Real training rows")
figs.append(f)

# ---- Put everything on one HTML page ----
best = fidelity[fidelity.model != "Real data (reference)"].sort_values("quality").iloc[-1]
cards = [("14.5 GB", "raw CSV data (8 files)"), ("23.6 M", "person + household records"),
         (f"{by_state.students.sum():,}", "students aged 16-30"),
         (f"{best.quality}%", f"best fidelity ({best.model}, {SIZE[best.train_rows]})"), ("0 - 0.6%", "exact copies of real students")]
card_html = "".join(f"<div class='card'><b>{v}</b><span>{t}</span></div>" for v, t in cards)
sections = [("1. Big data pipeline and the students", figs[:2]), ("2. Synthetic data evaluation", figs[2:5]),
            ("3. Big data performance", figs[5:])]
body, first_fig = "", True
for title, fs in sections:
    body += f"<h2>{title}</h2><div class='grid'>"
    for fg in fs:
        fg.update_layout(template="plotly_white", height=430, autosize=True, margin=dict(t=90, l=50, r=20, b=50))
        body += "<div class='panel'>" + fg.to_html(full_html=False, include_plotlyjs=True if first_fig else False, default_width="100%", config={"responsive": True}) + "</div>"
        first_fig = False
    body += "</div>"

html = f"""<!DOCTYPE html><html><head><meta charset='utf-8'><title>Privacy-Safe Synthetic Student Data - Dashboard</title>
<style>body{{font-family:Arial,sans-serif;margin:24px;background:#f6f7f9;color:#222}} h1{{margin:0 0 4px}}
.sub{{color:#555;margin-bottom:16px}} .cards{{display:flex;gap:12px;flex-wrap:wrap;margin-bottom:8px}}
.card{{background:#fff;border-radius:10px;padding:14px 18px;box-shadow:0 1px 3px #0002;min-width:170px}}
.card b{{display:block;font-size:26px;color:#1f77b4}} .card span{{color:#555;font-size:13px}}
.grid{{display:grid;grid-template-columns:repeat(auto-fit,minmax(520px,1fr));gap:14px}}
.panel{{background:#fff;border-radius:10px;padding:6px;box-shadow:0 1px 3px #0002;min-width:0;overflow:hidden}} h2{{margin-top:28px}}</style></head>
<body><h1>Privacy-Safe Synthetic Student Data</h1>
<div class='sub'>ACS 2019-2023 PUMS processed with Apache Spark; Gaussian Copula (baseline) vs CTGAN (proposed). Hover, zoom and use the dropdowns.</div>
<div class='cards'>{card_html}</div>{body}<script>window.addEventListener('load',function(){{document.querySelectorAll('.js-plotly-plot').forEach(function(d){{Plotly.Plots.resize(d)}})}});</script></body></html>"""

OUT_HTML = os.environ.get("OUT_HTML", "/content/dashboard.html")
open(OUT_HTML, "w").write(html)
print("Dashboard saved:", OUT_HTML)
try:                                                    # in Colab: show it and download it
    from IPython.display import HTML, display
    from google.colab import files
    display(HTML(html)); files.download(OUT_HTML)
except Exception:
    pass
