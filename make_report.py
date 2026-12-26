"""Builds Task4_Report.pdf (2-3 pages) from outputs/results.json and figures. Run the notebook first."""
import json
from pathlib import Path
from PIL import Image as PI
from reportlab.lib.pagesizes import A4
from reportlab.lib.units import cm
from reportlab.lib import colors
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Image, Table, TableStyle, ListFlowable, ListItem, KeepTogether

OUT = Path("outputs"); R = json.load(open(OUT / "results.json"))
NAVY = colors.HexColor("#1a365d")
ss = getSampleStyleSheet()
base = ParagraphStyle("b", parent=ss["Normal"], fontName="Helvetica", fontSize=8.8, leading=11.6, spaceAfter=3)
cellp = ParagraphStyle("cp", parent=base, fontSize=7.6, leading=9, spaceAfter=0)
h1 = ParagraphStyle("h1", parent=base, fontName="Helvetica-Bold", fontSize=11.2, leading=13.5, spaceBefore=6, spaceAfter=3, textColor=NAVY)
title = ParagraphStyle("t", parent=base, fontName="Helvetica-Bold", fontSize=16, leading=19, textColor=NAVY, spaceAfter=1)
sub = ParagraphStyle("s", parent=base, fontSize=9.2, textColor=colors.HexColor("#4a5568"), spaceAfter=4)
cap = ParagraphStyle("c", parent=base, fontSize=7.6, leading=9.3, textColor=colors.HexColor("#4a5568"), alignment=1, spaceAfter=4)

def img(name, w):
    iw, ih = PI.open(OUT / name).size
    return Image(str(OUT / name), width=w * cm, height=w * cm * ih / iw)
def bullets(items):
    return ListFlowable([ListItem(Paragraph(i, base), leftIndent=11) for i in items], bulletType="bullet", start="•", leftIndent=11, bulletFontSize=7)
def table(data, widths, bold=()):
    t = Table(data, colWidths=[w * cm for w in widths], repeatRows=1)
    st = [("BACKGROUND", (0, 0), (-1, 0), NAVY), ("TEXTCOLOR", (0, 0), (-1, 0), colors.white), ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
          ("FONTSIZE", (0, 0), (-1, -1), 7.6), ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#edf2f7")]),
          ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e0")), ("ALIGN", (1, 0), (-1, -1), "CENTER"), ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
          ("TOPPADDING", (0, 0), (-1, -1), 2), ("BOTTOMPADDING", (0, 0), (-1, -1), 2)]
    for r in bold: st.append(("FONTNAME", (0, r), (-1, r), "Helvetica-Bold"))
    t.setStyle(TableStyle(st)); return t
def pair(a, b, wa, wb):
    return Table([[img(a, wa), img(b, wb)]], colWidths=[(wa + 0.3) * cm, (wb + 0.3) * cm], style=[("VALIGN", (0, 0), (-1, -1), "MIDDLE"), ("LEFTPADDING", (0, 0), (-1, -1), 0)])

cc, bc, imb, thr, cw = R["class_counts"], R["baseline_cm"], R["imbalance_table"], R["threshold_table"], R["classweight_natural"]
comp, fm, fc, best, tn = R["comparison"], R["final_metrics"], R["final_cm"], R["best_model"], R["tuning_table"]
dummy = imb[0]; lr_i = imb[1]; lrb_i = imb[2]
by = {c["Model"]: c for c in comp}; fin = by[best]
dtn, dtt, rf, lrb = by["Decision Tree (no limits)"], by["Decision Tree (tuned)"], by["Random Forest (extra)"], by["Logistic Regression (baseline)"]
tot = R["n_test"]

S = [Paragraph("Classification Models, Evaluation Metrics &amp; Handling Imbalanced Data", title),
     Paragraph("AI &amp; ML Internship – Task 4 &nbsp;|&nbsp; Breast Cancer dataset (scikit-learn) &nbsp;|&nbsp; Prepared by: Jewel Kariya", sub)]

S += [Paragraph("1. Objective and set-up", h1),
      Paragraph(f"Move from regression to <b>binary classification</b>: predict whether a breast tumour is malignant or benign from {R['n_features']} measurements ({R['n_samples']} tumours: "
                f"{cc['malignant']} malignant = {cc['malignant']/R['n_samples']:.0%}, {cc['benign']} benign). Labels were recoded so that <b>malignant = 1 is the positive class</b> (the event to detect). "
                f"Stratified 80/20 split ({R['n_train']} train / {R['n_test']} test); scaling inside a Pipeline so there is no leakage. Models: Logistic Regression and Decision Tree (as in the brief), "
                "tuned versions (GridSearchCV, scored by F1) and a Random Forest as an extra. <i>Educational project, not a diagnostic tool.</i>", base)]

rows = [["Metric", "Question it answers", "Why it matters here"],
        ["Accuracy", "How many predictions are correct overall?", "Misleading: ignores which error is made; can be high while finding no cancers"],
        ["Precision", "Of tumours flagged malignant, how many really are?", "Low precision = false alarms, extra tests, anxiety"],
        ["Recall", "Of all malignant tumours, how many are found?", "<b>Most important</b>: a missed cancer (false negative) is the dangerous error"],
        ["F1-score", "Balance of precision and recall", "Cannot be inflated by the majority class; preferred for imbalanced data"],
        ["ROC-AUC / PR-AUC", "How well are classes separated at every threshold?", "Threshold-free; PR-AUC is more informative when the positive class is rare"]]
rows = [rows[0]] + [[Paragraph(c, cellp) for c in r] for r in rows[1:]]
S += [Paragraph("2. Metric selection", h1), table(rows, [2.8, 6.2, 8.8], bold=()),
      Spacer(1, 3),
      Paragraph(f"<b>Baseline Logistic Regression (test set):</b> TP = {bc['TP']}, TN = {bc['TN']}, FP = {bc['FP']}, FN = {bc['FN']}. Of the {bc['TP'] + bc['FN']} malignant tumours, {bc['TP']} were found "
                f"(recall {bc['TP'] / (bc['TP'] + bc['FN']):.3f}) and {bc['FN']} were <b>missed</b>; only {bc['FP']} benign tumour was wrongly flagged. AUC = {R['baseline_auc']:.3f}. "
                "A false negative (missed cancer) is far more costly than a false positive, so <b>recall of the malignant class</b> is the priority metric, read together with precision and F1; "
                "accuracy is reported but never used alone.", base),
      pair("fig_confusion_baseline.png", "fig_roc_baseline.png", 6.3, 6.3),
      Paragraph("Figure 1 – Confusion matrix (TN/FP/FN/TP) and ROC curve of the baseline model.", cap)]

rows = [["Model (5 x 5-fold repeated CV)", "Accuracy", "Precision", "Recall", "F1", "PR-AUC"]]
for r in imb: rows.append([r["Model"], f"{r['Accuracy']:.3f}", f"{r['Precision']:.3f}", f"{r['Recall']:.3f}", f"{r['F1']:.3f}", f"{r['PR-AUC']:.3f}"])
tt = {t["Setting"].split(" ")[0]: t for t in thr}; d0, d1 = thr[0], thr[1]
S += [Paragraph("3. Handling class imbalance", h1),
      Paragraph(f"The real data is only mildly imbalanced, so <font face='Courier'>class_weight=\"balanced\"</font> changed little (test recall {cw[0]['Recall']:.3f} to {cw[1]['Recall']:.3f}, about one more tumour caught). "
                f"To see the real effect, an <b>imbalanced version</b> was created: all {cc['benign']} benign tumours but only {R['imb_counts']['malignant']} malignant ones ({R['imb_counts']['share']:.1%} positives), "
                "evaluated with repeated stratified cross-validation because a single split would contain only about 5 positives.", base),
      table(rows, [6.4, 2.2, 2.2, 2.2, 2.2, 2.4], bold=(1,)), Spacer(1, 3),
      Paragraph(f"<b>The accuracy paradox:</b> a model that always predicts 'benign' reaches {dummy['Accuracy']:.1%} accuracy but has recall {dummy['Recall']:.0f}: it finds no cancer at all. "
                f"Among real models accuracy only varies between {min(r['Accuracy'] for r in imb[1:]):.0%} and {max(r['Accuracy'] for r in imb[1:]):.0%}, while recall ranges from {min(r['Recall'] for r in imb[1:]):.2f} to {max(r['Recall'] for r in imb[1:]):.2f}. "
                f"Class weights raised Logistic Regression's recall from {lr_i['Recall']:.2f} to {lrb_i['Recall']:.2f} but lowered precision from {lr_i['Precision']:.2f} to {lrb_i['Precision']:.2f}: they shift the balance between the two errors rather than improving both. "
                f"<b>Threshold tuning</b> did better: lowering the threshold from 0.50 to {d1['Threshold']:.2f} moved recall from {d0['Recall']:.2f} to {d1['Recall']:.2f} with precision {d0['Precision']:.2f} to {d1['Precision']:.2f} "
                "(chosen on out-of-fold predictions, so slightly optimistic). The right operating point is a business decision. Oversampling (SMOTE) is a further option for severe imbalance.", base),
      pair("fig_imbalance_experiment.png", "fig_threshold.png", 9.2, 8.0),
      Paragraph("Figure 2 – Imbalanced data: accuracy vs. recall/F1/PR-AUC (left); precision, recall and F1 by decision threshold (right).", cap)]

rows = [["Model", "CV F1", "Recall", "Precision", "F1", "ROC-AUC", "Acc. gap"]]
for c in comp: rows.append([Paragraph(c["Model"], cellp), f"{c['CV F1']:.3f} ± {c['CV F1 std']:.3f}", f"{c['Recall']:.3f}", f"{c['Precision']:.3f}", f"{c['F1']:.3f}", f"{c['ROC-AUC']:.3f}", f"{(0.0 if abs(c['Acc gap (train-test)']) < 0.005 else c['Acc gap (train-test)']):.2f}"])
S += [KeepTogether([Paragraph("4. Model comparison (real data)", h1),
      Paragraph("CV F1 is the 5-fold cross-validated F1 on the training data; Recall, Precision, F1 and ROC-AUC are on the held-out test set. "
                "Acc. gap = training accuracy minus test accuracy (a large gap signals overfitting). Ranked by CV F1.", base),
      table(rows, [5.6, 2.9, 1.7, 1.9, 1.5, 1.9, 1.6], bold=(1,)), Spacer(1, 3),
      img("fig_roc_pr_comparison.png", 14.5), Paragraph("Figure 3 – ROC and precision-recall curves of all models on the test set.", cap)])]

S += [Paragraph("5. Final model decision", h1),
      Paragraph(f"<b>Selected: {best}</b> ({', '.join(f'{k} = {v}' for k, v in tn[0]['Best parameters'].items())}). Selection rule: highest cross-validated F1 on the training data; the test set was used once.", base),
      bullets([f"<b>Performance:</b> on the {tot} test patients the model missed {fc['FN']} cancer and raised {fc['FP']} false alarm (recall {fm['Recall']:.3f}, precision {fm['Precision']:.3f}, F1 {fm['F1']:.3f}, AUC {fm['ROC-AUC']:.3f}); "
               f"cross-validated F1 {fin['CV F1']:.3f} ± {fin['CV F1 std']:.3f}.",
               f"<b>Logistic Regression vs. Decision Tree:</b> the un-limited tree memorises the training data (100% training accuracy, {dtn['Accuracy']:.0%} test, gap {dtn['Acc gap (train-test)']:.2f}); even the tuned tree "
               f"is clearly weaker (recall {dtt['Recall']:.2f}, AUC {dtt['ROC-AUC']:.2f}) and less stable (CV std {dtt['CV F1 std']:.3f}). The tree gives the most readable rules; "
               "Logistic Regression is steadier and its coefficients are still interpretable (stability vs. interpretability).",
               f"<b>Random Forest</b> has no better CV score and a lower recall ({rf['Recall']:.2f}) while being less transparent, so its extra complexity is not justified.",
               f"<b>Caveats:</b> with only {tot} test patients one error equals about {100/tot:.1f} percentage points, and the three Logistic Regression variants differ by less than the cross-validation spread, "
               "so tuning is not proven to be better than the baseline; the choice follows the pre-set rule and simplicity. The dataset is small and single-source. If missed cancers are judged much worse than false alarms, "
               "the decision threshold should be lowered below 0.5."]),
      img("fig_final_model.png", 12.5), Paragraph("Figure 4 – Final model: confusion matrix and ROC curve on the test set.", cap)]

def footer(c, d):
    c.saveState(); c.setFont("Helvetica", 7.5); c.setFillColor(colors.grey)
    c.drawString(1.6 * cm, 0.9 * cm, "AI & ML Internship – Task 4: Classification & Evaluation"); c.drawRightString(A4[0] - 1.6 * cm, 0.9 * cm, f"Page {d.page}"); c.restoreState()
doc = SimpleDocTemplate("Task4_Report.pdf", pagesize=A4, leftMargin=1.6 * cm, rightMargin=1.6 * cm, topMargin=1.2 * cm, bottomMargin=1.5 * cm, title="Task 4 – Classification & Evaluation")
doc.build(S, onFirstPage=footer, onLaterPages=footer); print("Report written")
