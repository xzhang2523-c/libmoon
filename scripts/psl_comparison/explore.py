"""Generate a fully offline slider for the archived preferences and losses."""

import io
import json

import numpy as np
from matplotlib.ticker import MaxNLocator

from . import mapping as d


def scene(blocks, i, mode):
    t = d.TASKS[i]
    fig, ax = d.plt.subplots(figsize=(4.8, 3.72))
    fig.subplots_adjust(left=0.158, right=0.963, top=0.96, bottom=0.157)
    if mode == "zoom":
        d.objective(ax, blocks, i)
        if i < 2:
            # Keep every individual seed inside the axes, even outside one SD.
            raw = np.vstack([blocks[t, m][1].reshape(-1, 2) for m in d.METHODS])
            for k, axis in enumerate(["x", "y"]):
                a, b = getattr(ax, "get_" + axis + "lim")()
                pad = (b - a) * 0.038
                getattr(ax, "set_" + axis + "lim")(
                    min(a, raw[:, k].min() - pad), max(b, raw[:, k].max() + pad)
                )
            ax.xaxis.set_major_locator(MaxNLocator(4))
            ax.yaxis.set_major_locator(MaxNLocator(5))
    else:
        d.style(ax)
        end = max([0.45, 0.70, 1.07][i], d.limits(blocks, t)[:, 1].max())
        ax.set(xlim=(-0.04 * end, end), ylim=(-0.04 * end, end))
        for j, m in enumerate(d.METHODS):
            pref, _, avg, cov, _ = blocks[t, m]
            d.add_band(ax, avg, cov, d.C[j])
            d.curve(ax, avg, j, size=4.4, lw=1.8, close=i == 2)
        d.front(ax, i)
        ax.plot(*(0.4 * pref).T, color=d.PREF, lw=1.2, ms=3.1, marker="o", zorder=3)
    fig.canvas.draw()
    coords = []
    for j, m in enumerate(d.METHODS):
        w, y, avg, _, sd = blocks[t, m]

        def coord(v):
            a, b = ax.transData.transform(v)
            return [round(a * 72 / fig.dpi, 3), round(3.72 * 72 - b * 72 / fig.dpi, 3)]

        coords.append(
            [
                dict(
                    center=coord(u),
                    input=coord(0.4 * w[k]),
                    loss=u.tolist(),
                    sd=sd[k].tolist(),
                    seeds=[coord(x) for x in y[:, k]],
                )
                for k, u in enumerate(avg)
            ]
        )
    buf = io.StringIO()
    fig.savefig(buf, format="svg", metadata={"Date": None})
    d.plt.close(fig)
    svg = buf.getvalue()
    return dict(svg=svg[svg.index("<svg") :], points=coords)


PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>LibMOON+ · Preference mappings</title>
<style>
*{box-sizing:border-box}body{margin:0;background:#f4f7fa;color:#152f46;font:15px/1.5 system-ui,"Microsoft YaHei",sans-serif}
main{max-width:1500px;margin:auto;padding:34px clamp(12px,3.3vw,52px)}header,.bar,.legend,.toggle,.controls{display:flex;align-items:center;gap:16px;flex-wrap:wrap}header{justify-content:space-between}
h1{font-size:clamp(23px,2.15vw,33px);line-height:1.3;margin:5px 0 8px;letter-spacing:-.02em}p{color:#52697c;margin:0 0 12px}.brand{font-size:12px;letter-spacing:.16em;font-weight:700;color:#406583}
.bar{margin:16px 0 22px;justify-content:space-between}.toggle{gap:2px;background:#e1e9ef;border-radius:9px;padding:4px}
button{background:none;cursor:pointer;border:none;color:#375369;font:inherit;font-size:14px;padding:6px 14px;border-radius:6px}
button[aria-pressed=true]{background:white;color:#102c47;box-shadow:0 1px 4px #28445820;font-weight:650}
.controls{background:#fff;padding:19px 24px;border:1px solid #d8e2eb;border-radius:13px;gap:22px}
input{accent-color:#165cb0}input[type=range]{min-width:150px;flex:1;cursor:pointer}
output,table{font-variant-numeric:tabular-nums}output{color:#103f72;font-size:17px;font-weight:650}
.legend{margin:22px 0 12px;gap:20px;font-size:13px;color:#536782}.ph{color:#125fbb}.lo{color:#bd420a}
.grid{display:grid;gap:14px;grid-template-columns:repeat(3,minmax(0,1fr))}
section{background:white;padding:19px 13px 12px;border-radius:14px;border:1px solid #d8e2eb}
h2{font-size:17px;margin:0 0 10px;text-align:center}svg{display:block;width:100%;height:auto}
table{border-collapse:collapse;width:100%;font-size:clamp(11px,1vw,14px)}td,th{text-align:right;padding:7px 3px;border-top:1px solid #e1e8ef;white-space:nowrap}
th{font-weight:550;color:#63768a}td:first-child,th:first-child{text-align:left;font-weight:650}
footer{font-size:13px;color:#52697c;margin:18px 1px;line-height:1.9}
@media(max-width:1060px){.grid{grid-template-columns:1fr}main{max-width:740px}.controls{gap:9px}table{font-size:14px}}
@media(max-width:500px){.controls{padding:13px}table{font-size:11px}.toggle{gap:0}button{padding:7px 10px}.bar{gap:8px}}
</style></head>
<body><main>
<header><div><div class="brand">LIBMOON+ &nbsp; / &nbsp; PARETO SET LEARNING</div>
<h1>How do the two losses change with preference?</h1><p>Move the slider to compare the two methods at the same preference. Lower values are better for both losses.</p></div>
</header>
<div class="bar"><div class="toggle"><button id="zoom" aria-pressed="true">Loss curves</button><button id="map" aria-pressed="false">Preference mapping</button></div>
<label><input type="checkbox" id="dots"> Show the six seeds at this preference</label></div>
<div class="controls"><label for="weight">Weight on objective 1</label><input type="range" min="0" max="19" step="1" id="weight" value="9"><output id="val" for="weight"></output></div>
<div class="legend"><strong class="ph">● &nbsp;HyperNet</strong><strong class="lo">◆ &nbsp;LORPMAN</strong><span>Shading shows one sample SD</span><span>The dashed line is the VLMOP1 front</span><span id="hint"></span></div>
<div class="grid" id="charts"></div>
<footer>Each line joins 20 measured means in input order. The tables show mean ± sample SD across seeds 0–5. On images, L₁ and L₂ are test cross-entropies for the bottom-right and top-left labels.<br>Preference mapping uses a display scale of 0.4 and connects the selected input to its two mean loss pairs. The two curves can overlap on VLMOP1.</footer>
</main><script>
const data=__PAYLOAD__,names=['MultiMNIST','Multi-Fashion-MNIST','VLMOP1'],colors=['#125fbb','#d94e12'];
let mode='zoom';
const el=id=>document.getElementById(id),f=n=>n.toFixed(5);
function chart(i){
 const o=data[mode][i],k=+el('weight').value;
 const marks=o.points.map((pts,j)=>{
   const p=pts[k],[x,y]=p.center,[a,b]=p.input,c=colors[j];
   const line=mode==='map'?'<line x1="'+a+'" y1="'+b+'" x2="'+x+'" y2="'+y+'" stroke-width="1.7" stroke="'+c+'"/><circle cx="'+a+'" cy="'+b+'" r="3.15" fill="#526478"/>':'';
   const dots=el('dots').checked?p.seeds.map(([u,v])=>'<circle cx="'+u+'" cy="'+v+'" r="2.75" fill="'+c+'" stroke="white" stroke-width=".7" opacity=".84"/>').join(''):'';
   const highlight=j===0?'<circle r="7.8" fill="none" stroke="'+c+'" stroke-width="2.25"/>':'<rect x="-4.2" y="-4.2" width="8.4" height="8.4" transform="rotate(45)" fill="'+c+'" stroke="white" stroke-width="1.1"/>';
   return line+dots+'<g transform="translate('+x+' '+y+')">'+highlight+'</g>';
 }).join('');
 const tr=o.points.map((pts,j)=>'<tr><td class="'+(j?'lo':'ph')+'">'+(j?'LORPMAN':'HyperNet')+'</td>'+pts[k].loss.map((v,n)=>'<td>'+f(v)+' ± '+f(pts[k].sd[n])+'</td>').join('')+'</tr>').join('');
 return '<section><h2>'+names[i]+'</h2>'+o.svg.replace('</svg>',marks+'</svg>')+'<table><thead><tr><th>Method</th><th>L₁</th><th>L₂</th></tr></thead><tbody>'+tr+'</tbody></table></section>';
}
function render(){
 const k=+el('weight').value, w=.01+.98*k/19;
 el('val').textContent='α₁ = '+w.toFixed(3)+'　α₂ = '+(1-w).toFixed(3)+'　·　'+(k+1)+' / 20';
 el('charts').innerHTML=names.map((_,i)=>chart(i)).join('');
 el('hint').textContent=mode==='map'?'Grey line shows the scaled weights':'';
 for(const id of ['zoom','map'])el(id).setAttribute('aria-pressed',String(id===mode));
}
for(const id of ['zoom','map'])el(id).onclick=()=>{mode=id;render()};
el('weight').oninput=render;
el('dots').onchange=render;
render();
</script></body></html>"""


def build(blocks, out):
    data = {mode: [scene(blocks, i, mode) for i in range(len(d.TASKS))] for mode in ("zoom", "map")}
    html = PAGE.replace("__PAYLOAD__", json.dumps(data, allow_nan=False, separators=(",", ":")))
    (out / "explore.html").write_text(html, encoding="utf8")
