"""Generate a self-contained, blinded dental image review form."""
from html import escape
import json

STYLE = """
:root{color:#18312e;background:#f4f7f5;font:16px/1.5 system-ui,sans-serif}
body{max-width:1080px;margin:auto;padding:28px 20px 45px}h1,h2{line-height:1.15;margin:.3em 0}
header{border-bottom:1px solid #cad7d2;padding-bottom:16px}p{max-width:75ch}
.controls{display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin:18px 0}
button,select,textarea{font:inherit;color:inherit;border:1px solid #829d93;border-radius:6px;padding:.52rem}
button{background:white;cursor:pointer}button:hover{background:#e6f0ec}
button.primary{background:#18584b;color:white;border-color:#18584b}
button[aria-current="true"]{outline:2px solid #18584b}
.card{background:white;padding:20px;border:1px solid #cad7d2;border-radius:12px}
.images{display:grid;grid-template-columns:1fr 1.24fr;gap:12px;margin:14px 0}
figure{margin:0}figure img{display:block;max-width:100%;width:100%;background:#141b1b;border-radius:5px}
figcaption{font-size:.84rem;color:#4d625b;margin:.3rem 0}
label{display:block;margin:10px 0}textarea,select{display:block;width:min(100%,540px);box-sizing:border-box}
small{color:#4d625b}[hidden]{display:none!important}
@media(max-width:640px){.images{grid-template-columns:1fr}.card{padding:12px}}
"""

JS = """
const cards = [...document.querySelectorAll('.card')];
const jumps = [...document.querySelectorAll('.jump')];
const key = 'dentex-research-review-v1';
const state = {index:0, reviews:{}};
try {
  const saved = JSON.parse(localStorage.getItem(key));
  if (saved?.reviews) state.reviews = saved.reviews;
} catch {}
function persist() {
  try {localStorage.setItem(key,JSON.stringify(state));} catch {}
}
function nav(index) {
  state.index = index;
  cards.forEach((card,i) => {card.hidden=i!==index; jumps[i].setAttribute('aria-current',String(i===index));});
}
function counts() {
  const n = cards.filter(c => state.reviews[c.dataset.case]?.assessment).length;
  document.getElementById('status').textContent = n+' of '+cards.length+' assessed';
}
cards.forEach((c,i) => {
  const id=c.dataset.case;
  const old=state.reviews[id] || {};
  const controls=c.querySelectorAll('[data-field]');
  controls.forEach(el => {
    const field=el.dataset.field;
    el.value=old[field] || '';
    el.addEventListener('input', () => {
      state.reviews[id] ??= {};
      state.reviews[id][field]=el.value;
      persist(); counts();
    });
  });
  jumps[i].onclick=()=>nav(i);
});
document.getElementById('download').onclick=()=>{
  const quote = x => {
    let s = String(x ?? '');
    if (/^[=+@\t\r-]/.test(s)) s = "'" + s;
    return '"' + s.replaceAll('"','""') + '"';
  };
  const lines=[['case','assessment','confidence','reason']];
  cards.forEach(c=>{
    const id=c.dataset.case, r=state.reviews[id] || {};
    lines.push([id,r.assessment,r.confidence,r.reason]);
  });
  const blob=new Blob([lines.map(row=>row.map(quote).join(',')).join(String.fromCharCode(10))],
                      {type:'text/csv;charset=utf-8'});
  const url=URL.createObjectURL(blob), a=document.createElement('a');
  a.href=url; a.download='DENTEX_Reviewer_Assessments.csv'; a.click();
  setTimeout(()=>URL.revokeObjectURL(url),1000);
};
nav(0);counts();
"""


def write_report(cases, destination):
    cards = []
    jump = "".join(f'<button type="button" class="jump">{escape(c["case"])}</button>' for c in cases)
    for item in cases:
        case = escape(item["case"])
        cards.append(f"""<section hidden class="card" data-case="{case}" aria-labelledby="h-{case}">
<h2 id="h-{case}">Case {case}</h2>
<div class="images">
<figure><img alt="Crop of the tooth region and adjacent structures" src="data:image/jpeg;base64,{item['detail']}">
<figcaption>Detail centred on the region</figcaption></figure>
<figure><img alt="Panoramic radiograph with the region outlined in teal" src="data:image/jpeg;base64,{item['context']}">
<figcaption>Panoramic context and region boundary</figcaption></figure>
</div>
<label>Assessment
<select data-field="assessment" aria-label="{case} assessment">
<option value="">Choose an assessment</option>
<option>Caries</option><option>Deep Caries</option><option>Other or no convincing caries</option>
<option>Indeterminate on this image</option></select></label>
<label>Confidence <select data-field="confidence" aria-label="{case} confidence">
<option value="">Choose confidence</option><option>Low</option><option>Moderate</option><option>High</option></select></label>
<label>What is visible in the marked region? <textarea data-field="reason" rows="3" aria-label="{case} reason"></textarea></label>
</section>""")
    html = f"""<!doctype html><html lang="en"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1"><title>Blinded dental X-ray review</title>
<style>{STYLE}</style><main><header><h1>Blinded dental X-ray review</h1>
<p>Review the marked region in each panoramic radiograph. Record your assessment, confidence and a short reason. Choose “Indeterminate” if the image does not support a confident distinction.</p>
<p>These eight research examples are selected for review of agreement and disagreement. Reference labels and model scores are held separately. Download your assessments before closing the file.</p></header>
<nav class="controls" aria-label="Review cases">{jump}</nav>{''.join(cards)}
<div class="controls"><button type="button" class="primary" id="download">Download assessments</button>
<span id="status" role="status"></span></div>
<p><small>Source <a href="https://huggingface.co/datasets/ibrahimhamamci/DENTEX/tree/main/DENTEX">DENTEX author distribution</a>.
Citation <a href="https://doi.org/10.5281/zenodo.7812323">Hamamci et al., DENTEX Challenge (2023)</a>.
Images cropped, resized and outlined for non-commercial research review. <a href="https://creativecommons.org/licenses/by-nc-sa/4.0/">CC BY-NC-SA 4.0</a>.
The review concerns public retrospective images and is intended for research evaluation.</small></p>
</main><script>{JS}</script></html>"""
    destination.write_text(html.replace("/^[=+@\t\r-]/", r"/^[=+@\t\r-]/"), encoding="utf-8")
