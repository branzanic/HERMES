#!/usr/bin/env python3
"""Assemble 08_grs_from_scratch.html from the computed H2+ data."""
import json
from pathlib import Path

L = Path(__file__).resolve().parent
style = (L/"_style.html").read_text()
d = json.load(open(L/"h2plus.json"))
HA = 27.211386
e0, e1 = d["eps"]; delta = d["delta"]; mid = d["midgap"]
p0 = d["Ct"][0][0]*d["Ct"][1][0]
p1 = d["Ct"][0][1]*d["Ct"][1][1]
data_js = json.dumps({"eps": d["eps"], "prod": [p0, p1], "mid": mid, "delta": delta,
                      "S12": d["S12"], "C": d["C"], "Ct": d["Ct"],
                      "scan": d["distance_scan"]})

SCRIPT_PLACEHOLDER = None
EXTRA_CSS = """
<style>
  .panel { background: var(--surface); border: 1px solid var(--border);
           border-radius: 8px; padding: 1.25rem; margin: 1.75rem 0; }
  .panel h3 { font-size: 1rem; margin-bottom: .9rem; color: var(--accent); font-weight: 600; }
  .ctl { display: flex; align-items: center; gap: .9rem; margin: .5rem 0 1.1rem; flex-wrap: wrap; }
  .ctl label { font-size: .85rem; color: var(--text-muted); min-width: 8.5rem; }
  .ctl input[type=range] { flex: 1 1 260px; accent-color: var(--accent); }
  .ctl output { font-variant-numeric: tabular-nums; font-size: .9rem;
                min-width: 8.5rem; text-align: right; color: var(--accent); }
  .readout { display: grid; grid-template-columns: repeat(auto-fit, minmax(160px, 1fr));
             gap: .75rem; margin-top: 1rem; }
  .readout div { background: var(--code-bg); border: 1px solid var(--border);
                 border-radius: 6px; padding: .7rem .85rem; }
  .readout .lbl { font-size: .72rem; color: var(--text-muted); text-transform: uppercase;
                  letter-spacing: .05em; }
  .readout .val { font-size: 1.15rem; font-variant-numeric: tabular-nums; margin-top: .2rem; }
  .pos { color: var(--accent2); } .neg { color: var(--red); }
  table { border-collapse: collapse; width: 100%; margin: 1.25rem 0; font-size: .9rem; }
  th, td { border: 1px solid var(--border); padding: .5rem .7rem; text-align: right; }
  th { background: var(--surface); color: var(--text-muted); font-weight: 600;
       text-transform: uppercase; font-size: .75rem; letter-spacing: .04em; }
  td:first-child, th:first-child { text-align: left; }
  td { font-variant-numeric: tabular-nums; }
  .verdict { font-size: .9rem; padding: .6rem .8rem; border-radius: 6px; margin-top: .9rem;
             border: 1px solid var(--border); background: var(--code-bg); }
</style>"""

SCRIPT = r"""<script>
"use strict";
// Any failure here must be visible rather than silent: a dead slider with no console open
// looks identical to a slider that is working but doing nothing interesting.
function boom(where, e) {
  const v = document.getElementById("verdict");
  if (v) { v.innerHTML = "<strong style='color:#f85149'>Script error in " + where + ":</strong> "
           + (e && e.message ? e.message : e); }
  console.error(where, e);
}
window.addEventListener("error", ev => boom("page", ev.error || ev.message));

const D = __DATA_JS__;
const HA = 27.211386;
const SVGNS = "http://www.w3.org/2000/svg";
const fmt = x => (x>=0?"+":"") + x.toFixed(4);

// Build SVG children with createElementNS. Assigning .innerHTML on an <svg> element is
// namespace-sensitive and does not construct SVG nodes in every engine; this does.
function el(tag, attrs, text) {
  const n = document.createElementNS(SVGNS, tag);
  for (const k in attrs) n.setAttribute(k, attrs[k]);
  if (text !== undefined) n.textContent = text;
  return n;
}
function clear(node) { while (node.firstChild) node.removeChild(node.firstChild); }

function draw() {
 try {
  const ef = parseFloat(document.getElementById("ef").value);
  const t = [D.prod[0]/(ef-D.eps[0]), D.prod[1]/(ef-D.eps[1])];
  const g = t[0]+t[1];
  const dmin = Math.min(Math.abs(ef-D.eps[0]), Math.abs(ef-D.eps[1]));
  document.getElementById("efout").textContent = ef.toFixed(3)+" Ha";
  const set = (id,v) => { const e=document.getElementById(id);
      e.textContent = fmt(v); e.className = "val "+(v>=0?"pos":"neg"); };
  set("t0",t[0]); set("t1",t[1]); set("gt",g);
  const dm=document.getElementById("dm");
  dm.textContent = (dmin*HA).toFixed(3)+" eV"; dm.className = "val "+(dmin<0.02?"neg":"pos");

  let msg;
  if (dmin < 0.015) msg = "<strong>On a level.</strong> A denominator is passing through zero: "
    + "G<sub>12</sub> diverges and the superexchange expression no longer applies.";
  else if (ef > D.eps[0] && ef < D.eps[1]) msg = "<strong>Inside the gap.</strong> Denominators of "
    + "opposite sign meet numerators of opposite sign, so both terms are positive and reinforce.";
  else msg = "<strong>Outside the levels.</strong> Both denominators share a sign, the opposite "
    + "numerators survive, and the terms partially cancel &#8212; destructive interference.";
  document.getElementById("verdict").innerHTML = msg;

  const fig = document.getElementById("fig"); clear(fig);
  const L=60,R=470,TOP=30,BOT=250, lo=-1.60, hi=-0.10;
  const y = e => BOT - (e-lo)/(hi-lo)*(BOT-TOP);
  fig.appendChild(el("rect",{x:L, y:y(D.eps[1]), width:R-L,
      height:Math.max(0,y(D.eps[0])-y(D.eps[1])), fill:"#1f6feb", opacity:"0.10"}));
  fig.appendChild(el("line",{x1:L,y1:TOP,x2:L,y2:BOT,stroke:"#30363d"}));
  [["\u03c3",0,"#3fb950"],["\u03c3*",1,"#d2a8ff"]].forEach(function(a){
    const lab=a[0], i=a[1], col=a[2];
    fig.appendChild(el("line",{x1:L,y1:y(D.eps[i]),x2:R,y2:y(D.eps[i]),
        stroke:col,"stroke-width":2.5}));
    fig.appendChild(el("text",{x:R+8,y:y(D.eps[i])+4,fill:col,"font-size":13},
        lab+" = "+D.eps[i].toFixed(3)));
  });
  fig.appendChild(el("line",{x1:L-14,y1:y(ef),x2:R,y2:y(ef),stroke:"#f85149",
      "stroke-width":2,"stroke-dasharray":"6 4"}));
  fig.appendChild(el("text",{x:L-18,y:y(ef)+4,fill:"#f85149","font-size":13,
      "text-anchor":"end"},"E_F"));
  const bx=520,bw=70,zero=(TOP+BOT)/2,sc=28;
  fig.appendChild(el("line",{x1:bx-10,y1:zero,x2:bx+2*bw+30,y2:zero,stroke:"#30363d"}));
  [[t[0],"#3fb950","\u03c3"],[t[1],"#d2a8ff","\u03c3*"]].forEach(function(a,i){
    const v=a[0], col=a[1], lab=a[2];
    const h=Math.max(-110,Math.min(110,v*sc)), x=bx+i*(bw+16);
    fig.appendChild(el("rect",{x:x, y:(h>=0?zero-h:zero), width:bw,
        height:Math.abs(h), fill:col, opacity:"0.85"}));
    fig.appendChild(el("text",{x:x+bw/2,y:BOT+18,fill:"#8b949e","font-size":12,
        "text-anchor":"middle"},lab));
  });
  fig.appendChild(el("text",{x:bx,y:TOP-8,fill:"#8b949e","font-size":11},"signed contribution"));
 } catch(e) { boom("draw()", e); }
}

function draw2() {
 try {
  const fig=document.getElementById("fig2"); clear(fig);
  const L=64,R=680,TOP=24,BOT=228,H=280;
  const sc=D.scan, Rs=sc.map(p=>p.R), gs=sc.map(p=>Math.abs(p.g_mid)),
        ds=sc.map(p=>(p.eps[1]-p.eps[0])*HA);
  const xr=[Math.min.apply(null,Rs),Math.max.apply(null,Rs)];
  const gr=[0,Math.max.apply(null,gs)], dr=[0,Math.max.apply(null,ds)];
  const X=v=>L+(v-xr[0])/(xr[1]-xr[0])*(R-L);
  const Y=(v,r)=>BOT-(v-r[0])/(r[1]-r[0])*(BOT-TOP);
  fig.appendChild(el("line",{x1:L,y1:BOT,x2:R,y2:BOT,stroke:"#30363d"}));
  fig.appendChild(el("line",{x1:L,y1:TOP,x2:L,y2:BOT,stroke:"#30363d"}));
  const addPath=(arr,r,col)=>{
    const d=arr.map((v,i)=>(i?"L":"M")+X(Rs[i]).toFixed(1)+","+Y(v,r).toFixed(1)).join(" ");
    fig.appendChild(el("path",{d:d,fill:"none",stroke:col,"stroke-width":2.2})); };
  addPath(gs,gr,"#58a6ff"); addPath(ds,dr,"#d29922");
  fig.appendChild(el("text",{x:L+8,y:TOP+14,fill:"#58a6ff","font-size":12},
      "|G12| (Ha\u207b\u00b9, left)"));
  fig.appendChild(el("text",{x:L+8,y:TOP+32,fill:"#d29922","font-size":12},
      "\u0394 splitting (eV, right)"));
  [0.5,1,1.5,2,2.5,3,3.5,4].forEach(v=>fig.appendChild(
      el("text",{x:X(v),y:BOT+18,fill:"#8b949e","font-size":11,"text-anchor":"middle"},String(v))));
  fig.appendChild(el("text",{x:(L+R)/2,y:H-6,fill:"#8b949e","font-size":12,
      "text-anchor":"middle"},"R (\u00c5)"));
 } catch(e) { boom("draw2()", e); }
}

function init() {
  try {
    const sl = document.getElementById("ef");
    if (!sl) { boom("init", "slider #ef not found"); return; }
    sl.addEventListener("input", draw);
    sl.addEventListener("change", draw);
    draw(); draw2();
  } catch(e) { boom("init", e); }
}
if (document.readyState === "loading") document.addEventListener("DOMContentLoaded", init);
else init();
</script>
"""

SCRIPT = SCRIPT.replace("__DATA_JS__", data_js)

BODY = f"""
<div class="lesson-header">
  <div class="series">HERMES &#183; Lesson 8</div>
  <h1>Golden Rule No.&nbsp;1, With Only Two Terms</h1>
  <div class="subtitle">H$_2^+$ from integrals to $G_{{rs}}$ &#8212; where the sum over intermediate
  states comes from, why it needs an orthonormal basis, and when its terms cancel</div>
</div>

<p>The supporting material for the coupling paper claims that the quantity HERMES computes,</p>
<div class="math-block">$$ G_{{rs}} \;=\; \\sum_k \\frac{{C_{{rk}} C_{{sk}}}}{{E_F - \\varepsilon_k}}, $$</div>
<p>has <em>exactly</em> the structure of Fermi&#8217;s Golden Rule No.&nbsp;1 &#8212; the second-order rule,
Eq.&nbsp;(2) of that document,</p>
<div class="math-block">$$ \\Gamma_{{i \\to f}} = \\frac{{2\\pi}}{{\\hbar}}
   \\left| \\sum_m \\frac{{\\langle f|V|m\\rangle \\langle m|V|i\\rangle}}{{E_i - E_m}} \\right|^2 \\rho(E_f), $$</div>
<p>with the molecular orbitals playing the part of the intermediate states $|m\\rangle$. That is
a claim about structure, and structural claims are easiest to check where nothing can hide.
This lesson checks it on H$_2^+$, where the sum has <strong>two terms</strong>.</p>

<div class="key-box">
  <div class="box-title">The one-sentence answer</div>
  <p>Each molecular orbital contributes one term to $G_{{rs}}$; the sign of that term is the sign
  of $C_{{rk}}C_{{sk}}$ divided by the sign of $E_F - \\varepsilon_k$, and whether the terms reinforce
  or cancel is decided entirely by where $E_F$ sits relative to the orbital energies.</p>
</div>

<h2>1. Why H$_2^+$</h2>
<p>One electron, two hydrogens, and in a minimal STO-3G basis exactly two basis functions &#8212;
therefore exactly two molecular orbitals, and exactly two intermediate states. Nothing is
truncated and nothing is approximated away.</p>
<p>It also needs no SCF. With a single electron there is no Coulomb or exchange contribution,
so the Fock operator <em>is</em> the core Hamiltonian and the orbitals follow from one
generalised eigenproblem, $\\mathbf{{H}}\\mathbf{{c}} = \\varepsilon\\,\\mathbf{{S}}\\mathbf{{c}}$. Every
number below comes from the integral engine in <code>hf_no.py</code>, at $R = {d['R']}$&nbsp;&#197;.</p>

<table>
  <tr><th>quantity</th><th>value (Ha)</th><th>value (eV)</th></tr>
  <tr><td>overlap $S_{{12}}$</td><td>{d['S12']:.6f}</td><td>&#8212;</td></tr>
  <tr><td>$\\varepsilon_\\sigma$</td><td>{e0:+.6f}</td><td>{e0*HA:+.4f}</td></tr>
  <tr><td>$\\varepsilon_{{\\sigma^*}}$</td><td>{e1:+.6f}</td><td>{e1*HA:+.4f}</td></tr>
  <tr><td>splitting $\\Delta$</td><td>{delta:.6f}</td><td>{delta*HA:.4f}</td></tr>
</table>

<h2>2. The step that makes it Golden Rule No.&nbsp;1</h2>
<p>Eq.&nbsp;(2) sums over <em>orthonormal</em> intermediate states. Atomic orbitals on different
centres are not orthonormal &#8212; here they overlap by
$S_{{12}} = {d['S12']:.4f}$, which is not small. Summing $C_{{rk}}C_{{sk}}$ over a non-orthonormal
basis gives something that resembles the golden-rule sum without being it.</p>
<p>L&#246;wdin&#8217;s symmetric orthogonalisation is the minimal repair. With
$\\mathbf{{X}} = \\mathbf{{S}}^{{-1/2}}$ the orthogonalised functions
$|\\tilde\\phi_r\\rangle = \\sum_s X_{{sr}} |\\phi_s\\rangle$ stay atom-centred, and the coefficients
transform as $\\tilde{{\\mathbf{{C}}}} = \\mathbf{{S}}^{{1/2}}\\mathbf{{C}}$, which satisfies
$\\tilde{{\\mathbf{{C}}}}^{{\\mathsf{{T}}}}\\tilde{{\\mathbf{{C}}}} = \\mathbf{{C}}^{{\\mathsf{{T}}}}\\mathbf{{S}}\\mathbf{{C}} = \\mathbf{{I}}$.</p>
<p>Watch what it does to the numbers:</p>
<table>
  <tr><th></th><th>$c_1$</th><th>$c_2$</th><th>$c_1c_2$</th></tr>
  <tr><td>$\\sigma$, AO basis</td><td>{d['C'][0][0]:+.6f}</td><td>{d['C'][1][0]:+.6f}</td>
      <td>{d['C'][0][0]*d['C'][1][0]:+.6f}</td></tr>
  <tr><td>$\\sigma^*$, AO basis</td><td>{d['C'][0][1]:+.6f}</td><td>{d['C'][1][1]:+.6f}</td>
      <td>{d['C'][0][1]*d['C'][1][1]:+.6f}</td></tr>
  <tr><td>$\\sigma$, L&#246;wdin</td><td>{d['Ct'][0][0]:+.6f}</td><td>{d['Ct'][1][0]:+.6f}</td>
      <td>{p0:+.6f}</td></tr>
  <tr><td>$\\sigma^*$, L&#246;wdin</td><td>{d['Ct'][0][1]:+.6f}</td><td>{d['Ct'][1][1]:+.6f}</td>
      <td>{p1:+.6f}</td></tr>
</table>
<p>The L&#246;wdin coefficients are $\\pm 1/\\sqrt{{2}}$ to six decimals, and the products are exactly
$\\pm\\tfrac{{1}}{{2}}$. That is not a coincidence of this molecule: in an orthonormal two-site basis
with a symmetry plane, the eigenvectors <em>must</em> be $(1,1)/\\sqrt2$ and $(1,-1)/\\sqrt2$. The
overlap was the only thing standing between the raw coefficients and that result.</p>

<div class="note-box">
  <div class="box-title">Why this matters beyond the toy</div>
  <p>The same requirement is why HERMES works in the natural atomic orbital basis rather than in
  raw AOs. NAOs are orthonormal by construction and remain atom-centred, so the atom-pair label
  on $G_{{rs}}$ keeps its meaning. L&#246;wdin orthogonalisation here plays exactly that role in
  miniature &#8212; see Lesson&nbsp;2 for the difference between the two schemes.</p>
</div>

<h2>3. The sum, with both terms visible</h2>
<p>With the products fixed at $\\pm\\tfrac12$, the whole of $G_{{12}}$ is</p>
<div class="math-block">$$ G_{{12}}(E_F) \;=\; \\underbrace{{\\frac{{+1/2}}{{E_F - \\varepsilon_\\sigma}}}}_{{\\text{{bonding}}}}
   \;+\; \\underbrace{{\\frac{{-1/2}}{{E_F - \\varepsilon_{{\\sigma^*}}}}}}_{{\\text{{antibonding}}}}. $$</div>
<p>Two terms, opposite numerator signs. Drag $E_F$ and watch them.</p>

<div class="panel">
  <h3>Interactive: the two terms of $G_{{12}}$</h3>
  <div class="ctl">
    <label for="ef">$E_F$ (Ha)</label>
    <input type="range" id="ef" min="-1.60" max="-0.10" step="0.002" value="{mid:.3f}">
    <output id="efout"></output>
  </div>
  <svg id="fig" viewBox="0 0 720 300" style="width:100%;height:auto"></svg>
  <div class="readout">
    <div><div class="lbl">term &#963; (bonding)</div><div class="val" id="t0"></div></div>
    <div><div class="lbl">term &#963;* (antibonding)</div><div class="val" id="t1"></div></div>
    <div><div class="lbl">$G_{{12}}$ total</div><div class="val" id="gt"></div></div>
    <div><div class="lbl">nearest level</div><div class="val" id="dm"></div></div>
  </div>
  <div class="verdict" id="verdict"></div>
</div>

<h2>4. What the slider shows</h2>
<p>Three regimes, and they are the whole content of the frontier-orbital rule.</p>
<p><strong>Inside the gap.</strong> $E_F - \\varepsilon_\\sigma > 0$ while
$E_F - \\varepsilon_{{\\sigma^*}} < 0$. The two denominators have opposite signs, and so do the two
numerators, so the minus signs cancel twice over and <em>both terms come out positive</em>. They
reinforce. At the midpoint each contributes ${p0/ (mid-e0):.6f}$ and</p>
<div class="math-block">$$ G_{{12}}(\\text{{midgap}}) \;=\; \\frac{{2}}{{\\Delta}} \;=\; {2/delta:.6f}\\ \\text{{Ha}}^{{-1}}, $$</div>
<p>which the code reproduces exactly. The coupling is inversely proportional to the
$\\sigma\\!\\to\\!\\sigma^*$ splitting &#8212; McConnell&#8217;s intuition, in one line, with no
approximation.</p>
<p><strong>Outside the levels.</strong> Push $E_F$ above $\\varepsilon_{{\\sigma^*}}$ or below
$\\varepsilon_\\sigma$ and both denominators take the same sign. Now the opposite numerator signs
survive, the terms <em>subtract</em>, and $G_{{12}}$ collapses towards zero. This is destructive
interference, and it is the two-orbital ancestor of the meta-suppression rule in benzene.</p>
<p><strong>On a level.</strong> A denominator passes through zero and $G_{{12}}$ diverges. Nothing
physical happens to the molecule; the expression has simply left its domain, because
superexchange presumes a tunnelling energy inside a gap. Slide $E_F$ onto
$\\varepsilon_\\sigma$ and watch the readout.</p>

<div class="warning-box">
  <div class="box-title">This is not an academic worry</div>
  <p>The divergence you can produce with the slider is the same failure that appears in real
  systems whenever a prescription places $E_F$ near a level. An iron porphyrin whose lowest
  excitation is a dark $d$&#8211;$d$ state at $0.19$&nbsp;eV, dressed by
  $E_F = \\varepsilon_{{\\rm HOMO}} + \\omega_1/2$, puts the tunnelling energy $0.095$&nbsp;eV from the
  HOMO and inflates $|G_{{rs}}|$ by more than an order of magnitude relative to a midgap choice.
  Two terms here; four hundred orbitals there; identical arithmetic.</p>
</div>

<h2>5. Distance</h2>
<p>Repeat the whole calculation as a function of $R$, taking $E_F$ at the midgap each time.
Both the overlap and the splitting shrink as the atoms separate, and $G_{{12}} = 2/\\Delta$
therefore <em>grows</em> &#8212; until the basis stops describing anything bound. The panel plots
$|G_{{12}}|$ and $\\Delta$ together so the inverse relation is visible.</p>

<div class="panel">
  <h3>Interactive: distance dependence</h3>
  <svg id="fig2" viewBox="0 0 720 280" style="width:100%;height:auto"></svg>
  <p style="font-size:.85rem;color:var(--text-muted);margin-top:.6rem">
    Midgap $E_F$ at every point. The rise in $|G_{{12}}|$ at large $R$ is real arithmetic but poor
    physics: a minimal basis cannot describe the dissociating one-electron bond, and the midgap
    prescription follows a collapsing gap downwards. A cautionary case, not a decay curve.</p>
</div>

<h2>6. What to carry forward</h2>
<ol>
  <li>Every orbital contributes one term. The sum in $G_{{rs}}$ is the sum over intermediate
      states in Eq.&nbsp;(2), not an analogy to it.</li>
  <li>The sum is meaningful only in an orthonormal atom-centred basis. L&#246;wdin here, NAO in
      HERMES; without it the products $C_{{rk}}C_{{sk}}$ are contaminated by overlap.</li>
  <li>$G_{{rs}}$ knows nothing about occupation. Only orbital energies and coefficients enter, so
      H$_2$ and H$_2^+$ at the same geometry give the same $G_{{12}}$ from the same two orbitals.</li>
  <li>Constructive or destructive is set by $E_F$, not by the molecule alone.</li>
  <li>Near a level the expression diverges and stops meaning anything. Report
      $\\min_k |E_F - \\varepsilon_k|$ beside any coupling.</li>
</ol>

<h2>References</h2>
<ol>
  <li>Dirac, P.&nbsp;A.&nbsp;M. <em>Proc. R. Soc. London, Ser. A</em> <strong>1927</strong>, <em>114</em>,
      243. The second-order rule that Eq.&nbsp;(2) states.</li>
  <li>L&#246;wdin, P.-O. <em>J. Chem. Phys.</em> <strong>1950</strong>, <em>18</em>, 365. Symmetric
      orthogonalisation.</li>
  <li>Yoshizawa, K. <em>Acc. Chem. Res.</em> <strong>2012</strong>, <em>45</em>, 1612. The
      frontier-orbital sign rule that Section&nbsp;4 reproduces with two orbitals.</li>
  <li>HERMES supporting information, <em>The Relation Between $G_{{rs}}$ and the Marcus Coupling</em>,
      Eqs.&nbsp;(2), (17) and the conditions-of-validity table.</li>
</ol>

{SCRIPT}
"""

html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>Lesson 8: Golden Rule No. 1, With Only Two Terms</title>
<script>
  MathJax = {{
    tex: {{ inlineMath: [['$','$']], displayMath: [['$$','$$']] }},
    svg: {{ fontCache: 'global' }},
    startup: {{ ready: () => {{ MathJax.startup.defaultReady();
      document.querySelectorAll('mjx-container svg').forEach(s => s.style.color = '#e6edf3'); }} }}
  }};
</script>
<script src="https://cdn.jsdelivr.net/npm/mathjax@3/es5/tex-svg.js" async></script>
{style}
{EXTRA_CSS}
</head>
<body>
{BODY}
</body>
</html>
"""
out = L.parent/"08_grs_from_scratch.html"
out.write_text(html)
print(f"  wrote {out}  ({len(html)//1024} KB)")
