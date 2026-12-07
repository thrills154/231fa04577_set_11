"""Task 5 - builds report/SLA_Breach_MLOps_Report.pdf from the artefacts the workflow produced.
Optional screenshots (MLflow UI, Prefect UI, GitHub Actions) placed in report/evidence/*.png are embedded."""
import json
from pathlib import Path
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.units import cm
from reportlab.platypus import (SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image,
                                PageBreak, Preformatted, KeepTogether)
from slapipe import config as C

R, FIG, EVID = C.REPORT_DIR, C.FIG_DIR, C.ROOT / "report" / "evidence"
OUT = C.ROOT / "report" / "SLA_Breach_MLOps_Report.pdf"
ss = getSampleStyleSheet()
H1, H2, B = ss["Heading1"], ss["Heading2"], ss["BodyText"]
H1.keepWithNext = 1
SM = ParagraphStyle("sm", parent=B, fontSize=8, leading=10)
CODE = ParagraphStyle("code", fontName="Courier", fontSize=6.5, leading=8)


def architecture_png(path):
    fig, ax = plt.subplots(figsize=(10, 4.6)); ax.axis("off"); ax.set_xlim(0, 10); ax.set_ylim(0, 5)
    def box(x, y, w, h, t, c):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.05", fc=c, ec="#333"))
        ax.text(x + w / 2, y + h / 2, t, ha="center", va="center", fontsize=8)
    def arrow(x1, y1, x2, y2): ax.annotate("", (x2, y2), (x1, y1), arrowprops=dict(arrowstyle="->", lw=1.3))
    box(0.1, 3.4, 1.9, 1.1, "generate_data.py\nV1 (800, seed 42)\nV2 (400, seed 43)", "#dbeafe")
    box(2.4, 3.4, 1.9, 1.1, "Split 60/20/20\nseed 21, stratified\n(locked test)", "#dbeafe")
    box(4.7, 3.4, 2.0, 1.1, "Feature store\nsla_features.csv\n+ registry.json", "#dcfce7")
    box(7.1, 3.4, 2.7, 1.1, "sklearn Pipeline\nFeatureEngineer -> Scaler -> Model\n(fit on train only)", "#dcfce7")
    box(0.1, 1.5, 2.6, 1.2, "Prefect flow (flow.py)\n5 tasks, automated", "#fef9c3")
    box(3.1, 1.5, 2.6, 1.2, "MLflow tracking + registry\nsla_breach_model@champion", "#fef9c3")
    box(6.1, 1.5, 3.7, 1.2, "Frozen model\nmodels/final_pipeline.joblib (+SHA-256)", "#fee2e2")
    box(0.1, 0.0, 2.6, 1.0, "GitHub Actions CI\npytest valid/invalid", "#ede9fe")
    box(3.1, 0.0, 2.6, 1.0, "FastAPI  /predict  /health", "#ede9fe")
    box(6.1, 0.0, 3.7, 1.0, "predict.py --input --output", "#ede9fe")
    for a in ((2.0, 3.95, 2.4, 3.95), (4.3, 3.95, 4.7, 3.95), (6.7, 3.95, 7.1, 3.95),
              (8.4, 3.4, 4.4, 2.7), (4.4, 2.1, 6.1, 2.1), (7.9, 1.5, 4.4, 1.0), (7.9, 1.5, 7.9, 1.0), (1.4, 2.7, 1.4, 3.4)):
        arrow(*a)
    fig.tight_layout(); fig.savefig(path, dpi=140); plt.close(fig)


def table(df, widths=None, fs=7):
    data = [list(df.columns)] + [[f"{v:.4f}" if isinstance(v, float) else str(v) for v in r] for r in df.itertuples(index=False)]
    t = Table(data, colWidths=widths, repeatRows=1)
    t.setStyle(TableStyle([("FONTSIZE", (0, 0), (-1, -1), fs), ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#e5e7eb")),
                           ("GRID", (0, 0), (-1, -1), 0.3, colors.grey), ("VALIGN", (0, 0), (-1, -1), "MIDDLE")]))
    return t


def img(p, w):
    from PIL import Image as PI
    iw, ih = PI.open(p).size
    return Image(str(p), width=w, height=w * ih / iw)


def read(p, default=""):
    return Path(p).read_text(errors="ignore") if Path(p).exists() else default


def main():
    s = []
    man = json.loads(C.MANIFEST.read_text()); meta = json.loads(C.MODEL_META.read_text())
    s += [Paragraph("Predicting Service-Level Breaches in a Digital Payment Gateway", ss["Title"]),
          Paragraph("SET 11 - End-to-end MLOps solution (data versioning, feature store, MLflow, Prefect, CI/CD, FastAPI)", B),
          Paragraph("Goal: predict whether the coming five-minute interval will experience an SLA breach "
                    "(<b>sla_breach = 1 -> 'SLA Breach Risk'</b>, 0 -> 'Service Stable'). Primary metric: macro F1-score.", B), Spacer(1, 8)]

    s += [Paragraph("1. Architecture", H1)]
    architecture_png(FIG / "architecture.png"); s += [img(FIG / "architecture.png", 17 * cm)]

    s += [Paragraph("2. Data creation, versioning and pipeline", H1),
          Paragraph("V1 = 800 normal-operation records (seed 42); V2 = 400 flash-sale records (seed 43) where a, c, d, e ~ U(0.25, 1). "
                    "Integers are rounded, normalised values recomputed, label = [risk + N(0, 0.09^2) >= 0.55]. "
                    "The generator (<font face='Courier'>slapipe/data.py</font>, <font face='Courier'>generate_data.py</font>) and both raw CSVs are in the repo; "
                    "MD5 hashes are stored in <font face='Courier'>data/data_manifest.json</font> and logged as MLflow tags. "
                    "Each version is split 60/20/20 (stratified, seed 21); the pipeline (feature engineering + StandardScaler) is fitted on training data only.", B)]
    rows = [{"version": k, "file": man[k]["file"], "rows": man[k]["rows"], "seed": man[k]["seed"],
             "breach_rate": man[k]["breach_rate"], "md5": man[k]["md5"][:12]} for k in ("V1", "V2")]
    s += [table(pd.DataFrame(rows), fs=8)]

    s += [Paragraph("3. Feature engineering and feature store", H1),
          Paragraph("Derived features (never using the target, noise or the full simulation equation): load_per_instance, pending_per_instance, "
                    "retry_load, upstream_miss_latency, cpu_latency_stress. All are materialised in <font face='Courier'>feature_store/sla_features.csv</font> "
                    "(definitions in feature_registry.json) and are computed by the same <font face='Courier'>FeatureEngineer</font> transformer that is "
                    "embedded in the saved pipeline, so training, predict.py and the API share one transformation (parity verified in the notebook and unit tests). "
                    "Alternative feature sets were compared on validation data (mean macro-F1 of a Logistic Regression and a Random Forest probe):", B)]
    fsc = pd.read_csv(R / "feature_set_comparison.csv")
    s += [table(fsc.round(4), fs=7)]

    s += [Paragraph("4. Experiments and model comparison (validation set)", H1),
          Paragraph("Five models were tracked in MLflow with data version, parameters and validation metrics. Grid searches used 5-fold stratified CV on the training split. "
                    f"Selected by validation macro-F1: <b>{meta['model']}</b> (feature set <i>{meta['feature_set']}</i>, params {meta['best_params']}). "
                    "The untuned Logistic Regression on raw features is the baseline reference.", B)]
    mc = pd.read_csv(R / "model_comparison.csv")[["model", "feature_set", "cv_macro_f1", "val_macro_f1", "val_precision", "val_recall", "val_accuracy", "val_tn", "val_fp", "val_fn", "val_tp"]]
    s += [table(mc.round(4), fs=6.5), Spacer(1, 6)]
    cms = [FIG / f"cm_val_{m}.png" for m in mc["model"] if (FIG / f"cm_val_{m}.png").exists()][:5]
    s += [Table([[img(p, 5.4 * cm) for p in cms[i:i + 3]] for i in range(0, len(cms), 3)])]

    s += [Paragraph("5. Locked test-set evaluation", H1),
          Paragraph("The test split was touched only after model selection. Final model vs. baseline on V1, V2 and pooled test records:", B)]
    tr = pd.read_csv(R / "test_results.csv")
    s += [table(tr.round(4), fs=6.5), Spacer(1, 6),
          Table([[img(FIG / f"cm_test_{k}.png", 5.4 * cm) for k in ("V1", "V2", "pooled")]])]

    s += [PageBreak(), Paragraph("6. Workflow automation and CI/CD evidence", H1),
          Paragraph("Prefect flow <font face='Courier'>flow.py</font> automates data generation/splitting, feature comparison, training/tuning, "
                    "evaluation, registration and freezing. Excerpt of the run log:", B),
          Preformatted("\n".join(read(R / "prefect_run.log", "(run the notebook to produce reports/prefect_run.log)").splitlines()[-28:])[:3500], CODE),
          Paragraph("GitHub Actions (<font face='Courier'>.github/workflows/ci.yml</font>) runs pytest on every push: valid inputs return a label, "
                    "negative requests_per_second and cpu_utilization outside 10-100 are rejected (HTTP 422). Local pytest output:", B),
          Preformatted(read(R / "pytest_output.txt", "(run the notebook to produce reports/pytest_output.txt)")[-2500:], CODE)]
    for p in sorted(EVID.glob("*.png")):
        s += [Paragraph(p.stem.replace("_", " "), SM), img(p, 15 * cm), Spacer(1, 4)]

    s += [Paragraph("7. Model serving - API outputs", H1),
          Paragraph("FastAPI serves the registered MLflow model (alias <i>champion</i>, falling back to the frozen joblib file) via /predict and /health. "
                    "Calls below were made with the <i>requests</i> client (no Swagger UI):", B)]
    api = json.loads(read(R / "api_demo.json", "[]"))
    for c in api:
        s += [Preformatted(f"{c['name']}\nrequest : {json.dumps(c['request'])}\nstatus  : {c['status']}\nresponse: {json.dumps(c['response'])}", CODE), Spacer(1, 4)]

    s += [Paragraph("8. Reproducibility / freeze", H1),
          Paragraph(f"Frozen model: <font face='Courier'>models/final_pipeline.joblib</font>, SHA-256 <font face='Courier' size=7>{meta['sha256']}</font>, "
                    f"scikit-learn {meta['sklearn_version']}, Python {meta['python']}. "
                    "Batch scoring: <font face='Courier'>python predict.py --input new.csv --output preds.csv</font> -> columns record_id, prediction.", B)]
    SimpleDocTemplate(str(OUT), pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.5 * cm, bottomMargin=1.5 * cm).build(s)
    print("wrote", OUT)


if __name__ == "__main__":
    main()
