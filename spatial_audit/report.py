"""Write a portable HTML report and a locally exportable review form."""
import base64
from html import escape
from io import BytesIO
import json

from PIL import Image, ImageDraw
import pandas as pd


def review_examples(predictions, images, limit):
    candidates = predictions[predictions.model.eq("joint spatial")].copy()
    candidates["error"] = (candidates.probability - candidates.label).abs()
    candidates = (candidates.sort_values(["error", "section", "spot"], ascending=[False, True, True])
                  .drop_duplicates("section").head(limit)
                  .sort_values(["section", "spot"]))
    out = []
    for row in candidates.itertuples():
        item = {"patient": str(row.patient), "section": str(row.section), "spot": str(row.spot),
                "x": float(row.x), "y": float(row.y), "label": int(row.label),
                "probability": round(float(row.probability), 6)}
        if row.section in images:
            with Image.open(images[row.section]) as original:
                # A wider context crop is sampled in native pixels.
                x, y = round(row.x), round(row.y)
                radius = max(24, round(min(original.size) * .035))
                bounds = (max(0, x-radius), max(0, y-radius),
                          min(original.width, x+radius), min(original.height, y+radius))
                if bounds[0] < bounds[2] and bounds[1] < bounds[3]:
                    crop = original.crop(bounds).convert("RGB")
                    center = (x-bounds[0], y-bounds[1])
                    # The crosshair marks the spot centre, not an ROI boundary.
                    pen = ImageDraw.Draw(crop)
                    cx, cy = center
                    pen.line((cx-10, cy, cx+10, cy), fill=(0, 255, 215), width=3)
                    pen.line((cx, cy-10, cx, cy+10), fill=(0, 255, 215), width=3)
                    crop.thumbnail((300, 300))
                    buffer = BytesIO()
                    crop.save(buffer, format="JPEG", quality=72)
                    item["image"] = base64.b64encode(buffer.getvalue()).decode("ascii")
        out.append(item)
    return out


def make_report(output, results, audit, review, split, title, sensitivity):
    macro = (results.groupby("model", sort=False)
             .agg(folds=("auroc", "count"), macro_auroc=("auroc", "mean"),
                  macro_average_precision=("average_precision", "mean"),
                  overlap_folds=("overlap_auroc", "count"),
                  overlap_macro_auroc=("overlap_auroc", "mean")).reset_index())
    macro.to_csv(output / "summary.csv", index=False, float_format="%.7g")
    def table(data):
        return data.to_html(index=False, escape=True, na_rep="—", border=0,
                            float_format=lambda x: f"{x:.3f}")
    details = ("Folds hold out whole patients." if split == "patient" else
               "Folds hold out tissue sections. Patients can appear on both sides of this analysis.")
    adjustment = (", ".join(sensitivity) if sensitivity else "No sensitivity covariates supplied.")
    cases = []
    for index, item in enumerate(review):
        scan = (f'<img alt="H&E or DAPI tissue context with a spot centre marker" '
                f'src="data:image/jpeg;base64,{item["image"]}">' if item.get("image") else
                '<p>Image unavailable. The spot key and pixel coordinates identify this example.</p>')
        cases.append(f"""<article id="case-{index}"><h3>{escape(item['section'])} · {escape(item['spot'])}</h3>
{scan}<p>Pixel centre ({item['x']:.1f}, {item['y']:.1f})</p>
<label>Review assessment
<select><option value="">Select an assessment</option><option>Supports label 0</option>
<option>Supports label 1</option><option>Mixed tissue</option><option>Uncertain morphology</option>
<option>Registration concern</option><option>Other</option></select></label>
<label>Reason <textarea rows="2"></textarea></label>
<button type="button" class="reveal" disabled>Reveal reference and model</button>
<p class="reveal-result" aria-live="polite"></p></article>""")
    records = json.dumps([{k:v for k,v in item.items() if k != "image"} for item in review],
                         ensure_ascii=True).replace("<", "\\u003c")
    script = """
const cases = JSON.parse(document.getElementById('records').textContent);
const drafts = cases.map(() => ({decision:'', reason:'', revealed:false, preRevealDecision:'', preRevealReason:''}));
cases.forEach((item, i) => {
  const el = document.getElementById('case-' + i);
  const select = el.querySelector('select'), reason = el.querySelector('textarea');
  const reveal = el.querySelector('.reveal');
  const refresh = () => {
    drafts[i].decision = select.value;
    drafts[i].reason = reason.value;
    reveal.disabled = !select.value || drafts[i].revealed;
  };
  select.onchange = refresh;
  reason.oninput = refresh;
  reveal.onclick = () => {
    drafts[i].preRevealDecision = drafts[i].decision;
    drafts[i].preRevealReason = drafts[i].reason;
    drafts[i].revealed = true;
    el.querySelector('.reveal-result').textContent =
      'Reference label ' + item.label + ' · spatial model probability of label 1: ' + item.probability.toFixed(3);
    refresh();
  };
});
document.getElementById('export').onclick = () => {
  const quote = x => {
    const value = String(x);
    return '"' + (/^[=+@\\-\\t\\r]/.test(value) ? "'" : "") + value.replaceAll('"','""') + '"';
  };
  const rows = [['patient','section','spot','assessment','reason','revealed',
                 'pre_reveal_assessment','pre_reveal_reason']];
  cases.forEach((x,i) => {
    const d=drafts[i];
    if(d.decision) rows.push([x.patient,x.section,x.spot,d.decision,d.reason,d.revealed,
                               d.preRevealDecision,d.preRevealReason]);
  });
  const url=URL.createObjectURL(new Blob([rows.map(r=>r.map(quote).join(',')).join('\\n')],
                                         {type:'text/csv;charset=utf-8'}));
  const a=document.createElement('a');
  a.href=url; a.download='reviews.csv'; a.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
};
"""
    style = """
body{max-width:1100px;margin:auto;padding:28px;color:#202b33;font:16px/1.5 system-ui;background:#f6f8fa}
h1,h2,h3{line-height:1.2}table{border-collapse:collapse;background:white;width:100%;font-size:.9rem}
td,th{padding:.55rem;border-bottom:1px solid #d5dee4;text-align:left}
.scroll{overflow:auto}article{padding:15px;background:white;border:1px solid #d5dee4;border-radius:12px}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(250px,1fr));gap:14px}
img{max-width:100%;height:auto}label{display:block;margin:.6rem 0}
textarea,select,button{max-width:100%;font:inherit}textarea{width:96%}button{padding:.35rem .7rem}
"""
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>{escape(title)}</title>
<style>{style}</style><main><h1>{escape(title)}</h1>
<p>{details} Label 0 and label 1 follow the dataset definition in the run documentation.</p>
<h2>Performance</h2><p>Macro averages give each scorable held-out fold equal weight.</p>
<div class="scroll">{table(macro)}</div>
<h2>Sampling sensitivity</h2><p>{escape(adjustment)}</p>
<p>Overlap estimates balance labels within strata defined by training-fold medians. Regions
outside strata containing both labels receive zero weight. Fold-specific metrics and retained counts are in <code>metrics.csv</code>.</p>
<h2>Alignment</h2><div class="scroll">{table(audit)}</div>
<h2>Review examples</h2>
<p>One high-error example per selected section. This set is for inspecting disagreements.
Reference labels and probabilities start hidden. Save assessments before closing the page.
The data are embedded in this file, so the reveal is a presentation feature.</p>
<p><button type="button" id="export">Download recorded reviews</button></p>
<div class="cards">{''.join(cases) or '<p>No review examples requested.</p>'}</div></main>
<script id="records" type="application/json">{records}</script><script>{script}</script></html>"""
    (output / "report.html").write_text(html, encoding="utf-8")
