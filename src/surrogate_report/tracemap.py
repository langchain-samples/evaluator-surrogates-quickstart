"""Map the traffic. Every trace goes on a flat map so similar traces land close together,
nearby traces are grouped into clusters, and each cluster is described by its size, how
much of it the evaluators scored, how often they failed it, and how its share changed.

The map uses the same measurements the surrogates train on plus a local text embedding
of the question and answer. Each block carries half the distance between traces, so two
similar questions land apart when the agent handled them differently. UMAP lays the
traces out and HDBSCAN finds the clusters. Traces in no cluster are the anomalies.
Needs the map extra (``uv sync --extra map``). Nothing calls an LLM.
"""

from __future__ import annotations

import html
import json
import warnings
from collections.abc import Callable, Sequence

import numpy as np

from . import checks as chk
from .features import FEATURES
from .traces import Trace

EMBED_MODEL = "minishlab/potion-base-8M"  # a 30 MB static embedding that runs on the CPU
STRUCTURE_SHARE = 0.5  # share of the distance between traces that the measurements carry
MIN_MAP_TRACES = 60
RECENT_SHARE = 0.25  # drift compares the newest quarter of the window with the rest
DRIFT_POINTS = 0.03  # a cluster's share must move by at least 3 points...
DRIFT_RATIO = 1.5  # ...and by at least half again, up or down, to count as drift
BLIND_MIN_SHARE = 0.02  # clusters smaller than this are too small to call a blind spot
MAIN_MIN_SHARE = 1 / 50  # a cluster in the first pass holds at least 2% of traces
SMALL_MIN_SHARE = 1 / 200  # a small group in the second pass holds at least 0.5%
SEED = 42

Evaluator = tuple[str, bool, float]  # feedback key, higher is better, pass threshold


def missing() -> str | None:
    """What to run if the map extra is not installed, else None."""
    try:
        import model2vec  # noqa: F401
        import umap  # noqa: F401
    except ImportError:
        return "--map needs the map extra. Run `uv sync --extra map` and try again."
    return None


def embed(texts: Sequence[str]) -> np.ndarray:
    """A local embedding of each text. The model downloads once from Hugging Face."""
    from model2vec import StaticModel

    return np.asarray(StaticModel.from_pretrained(EMBED_MODEL).encode(list(texts)), dtype=float)


def _unit_rows(E: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(E, axis=1, keepdims=True)
    return E / np.where(norms > 1e-9, norms, 1.0)


def space(S: np.ndarray, E: np.ndarray, share: float = STRUCTURE_SHARE) -> np.ndarray:
    """The measurements and the text embedding in one space, with each block carrying its
    share of the average squared distance between traces.

    Counts, tokens, and lengths are log-scaled first so a few huge traces do not set the
    scale, then every measurement is standardised, with missing values at the average.
    Without the weighting, 19 standardised columns would outweigh one unit-length embedding
    by about 19 to 1. The embedding is centred because embeddings of related text point
    roughly the same way, so their unit length overstates how far apart they are."""
    S, E = np.asarray(S, dtype=float), np.asarray(E, dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", RuntimeWarning)  # columns that are all missing
        lo, hi = np.nanmin(S, axis=0), np.nanmax(S, axis=0)
        log = (np.nan_to_num(lo, nan=-1.0) >= 0) & (np.nan_to_num(hi, nan=0.0) > 1)
        L = np.where(log, np.log1p(np.clip(S, 0, None)), S)
        mean, std = np.nanmean(L, axis=0), np.nanstd(L, axis=0)
    varying = np.nan_to_num(std) > 1e-9
    Z = np.nan_to_num((L[:, varying] - mean[varying]) / std[varying])
    Xs = Z * np.sqrt(share / max(1, Z.shape[1]))
    U = _unit_rows(E)
    U = U - U.mean(axis=0)
    spread = float((U ** 2).sum(axis=1).mean())
    Xe = U * (np.sqrt((1.0 - share) / spread) if spread > 1e-12 else 0.0)
    return np.hstack([Xs, Xe])


def layout(X: np.ndarray) -> np.ndarray:
    """Two map coordinates per trace."""
    import umap

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")  # a fixed seed makes UMAP single-threaded, and says so
        reducer = umap.UMAP(n_components=2, n_neighbors=min(30, len(X) - 1), min_dist=0.0, random_state=SEED)
        return reducer.fit_transform(X)


def _hdbscan(xy: np.ndarray, min_size: int) -> np.ndarray:
    """HDBSCAN labels renumbered 0, 1, ... by size, largest first, and -1 for no cluster."""
    from sklearn.cluster import HDBSCAN

    if len(xy) <= min_size:
        return np.full(len(xy), -1)
    raw = HDBSCAN(min_cluster_size=min_size, min_samples=5).fit_predict(xy)
    sizes = {c: int((raw == c).sum()) for c in set(raw.tolist()) - {-1}}
    rank = {c: i for i, c in enumerate(sorted(sizes, key=lambda c: -sizes[c]))}
    return np.array([rank.get(c, -1) for c in raw.tolist()])


def cluster(xy: np.ndarray) -> tuple[np.ndarray, int]:
    """A cluster number per trace, and how many clusters came from the first pass.

    The first pass finds clusters of at least 2% of traces, numbered from 1 by size. Chat
    traffic also holds tight groups smaller than that, such as the same greeting or an empty
    input sent many times, which the first pass leaves out. A second pass over the traces left
    out numbers those groups after the clusters, so -1 marks only traces unlike any group."""
    n = len(xy)
    labels = _hdbscan(xy, max(10, int(n * MAIN_MIN_SHARE))) + 1
    labels[labels == 0] = -1
    n_main = int(labels.max()) if (labels > 0).any() else 0
    left = np.flatnonzero(labels == -1)
    small = _hdbscan(xy[left], max(10, int(n * SMALL_MIN_SHARE)))
    labels[left[small >= 0]] = small[small >= 0] + n_main + 1
    return labels, n_main


def keywords(questions: Sequence[str], labels: np.ndarray, top: int = 4) -> dict[int, list[str]]:
    """The words that set each cluster's questions apart from the rest."""
    from sklearn.feature_extraction.text import TfidfVectorizer

    try:
        vec = TfidfVectorizer(stop_words="english", max_features=5000, min_df=2,
                              token_pattern=r"(?u)\b[^\W\d_][\w-]{2,}\b")
        T = vec.fit_transform(questions)
    except ValueError:  # no words left, such as every question in a script the vectorizer skips
        return {}
    terms = vec.get_feature_names_out()
    overall = np.asarray(T.mean(axis=0)).ravel()
    out = {}
    for c in sorted(set(labels.tolist()) - {-1}):
        lift = np.asarray(T[labels == c].mean(axis=0)).ravel() - overall
        out[c] = [str(terms[i]) for i in np.argsort(-lift)[:top] if lift[i] > 0]
    return out


def behaviour(traces: Sequence[Trace]) -> str:
    """How the agent handled a cluster's traces, in a few plain words."""
    def median(k: str) -> float:
        vals = [t.features[k] for t in traces if not np.isnan(t.features[k])]
        return float(np.median(vals)) if vals else float("nan")

    def share(k: str) -> float:
        return float(np.mean([t.features[k] for t in traces]))

    calls, chars, empty = median("n_tool_calls"), median("answer_chars"), share("answer_empty")
    parts = []
    if not np.isnan(calls):
        parts.append(f"median {calls:.0f} tool call{'' if calls == 1 else 's'}")
    if empty < 0.5 and not np.isnan(chars):
        parts.append(f"median answer about {chars:,.0f} characters")
    errored = float(np.mean([t.error for t in traces]))
    if errored >= 0.05:
        parts.append(f"{errored:.0%} errored")
    if empty >= 0.2:
        parts.append(f"{empty:.0%} empty answers")
    if share("a_has_link") >= 0.5:
        parts.append("most answers link out")
    if share("a_has_code_block") >= 0.5:
        parts.append("most answers have code")
    return ", ".join(parts) or "nothing measured"


def _nearest_question(xy: np.ndarray, idx: np.ndarray, questions: Sequence[str]) -> str:
    centre = np.median(xy[idx], axis=0)
    best = idx[int(np.argmin(((xy[idx] - centre) ** 2).sum(axis=1)))]
    return questions[best]


def summarise(traces: Sequence[Trace], labels: np.ndarray, evaluators: Sequence[Evaluator],
              xy: np.ndarray | None = None, n_main: int | None = None) -> dict:
    """Per-cluster sizes, scored counts, failure rates, and drift, plus the clusters that
    look like blind spots or drift. Failure rates count scored traces that did not error,
    the same traces the surrogates train on. Clusters numbered above n_main are the small
    groups from the second pass."""
    labels = np.asarray(labels)
    n = len(traces)
    order = np.argsort([t.start_time for t in traces], kind="stable")
    recent = np.zeros(n, dtype=bool)
    recent[order[int(round(n * (1 - RECENT_SHARE))):]] = True
    scored = np.array([any(k in t.scores for k, _, _ in evaluators) for t in traces])
    questions = [t.question for t in traces]
    words = keywords(questions, labels)
    clusters = []
    for c in sorted(set(labels.tolist()), key=lambda c: (c == -1, c)):
        idx = np.flatnonzero(labels == c)
        ts = [traces[i] for i in idx]
        fails = {}
        for key, hib, threshold in evaluators:
            s = [t.scores[key] for t in ts if key in t.scores and not t.error]
            fails[key] = (sum(not chk.passed(v, hib, threshold) for v in s), len(s))
        clusters.append({
            "id": int(c),
            "small": n_main is not None and int(c) > n_main,
            "n": int(len(idx)),
            "share": len(idx) / n,
            "share_early": float((labels[~recent] == c).mean()) if (~recent).any() else 0.0,
            "share_recent": float((labels[recent] == c).mean()) if recent.any() else 0.0,
            "scored": int(scored[idx].sum()),
            "fails": fails,
            "keywords": words.get(int(c), []),
            "behaviour": behaviour(ts),
            "example": _nearest_question(xy, idx, questions) if xy is not None and c != -1 else "",
        })
    overall_scored = float(scored.mean()) if n else 0.0
    blind = [c["id"] for c in clusters
             if c["id"] != -1 and c["share"] >= BLIND_MIN_SHARE and c["scored"] / c["n"] < overall_scored / 2]
    drift = []
    for c in clusters:
        lo, hi = sorted((c["share_early"], c["share_recent"]))
        if hi - lo >= DRIFT_POINTS and hi >= DRIFT_RATIO * lo:
            drift.append(c["id"])
    return {"n": n, "scored_share": overall_scored, "clusters": clusters, "blind_spots": blind, "drift": drift}


def build(traces: Sequence[Trace], evaluators: Sequence[Evaluator],
          embed_fn: Callable[[Sequence[str]], np.ndarray] = embed) -> dict | None:
    """The trace map for every trace with a question, or None if there are too few."""
    with_q = [t for t in traces if t.question.strip()]
    if len(with_q) < MIN_MAP_TRACES:
        return None
    E = embed_fn([f"{t.question}\n{t.answer}" for t in with_q])
    keep = np.linalg.norm(E, axis=1) > 1e-9  # text the model has no words for embeds to zero
    with_q, E = [t for t, k in zip(with_q, keep) if k], E[keep]
    if len(with_q) < MIN_MAP_TRACES:
        return None
    S = np.array([[t.features[f] for f in FEATURES] for t in with_q], dtype=float)
    xy = layout(space(S, E))
    labels, n_main = cluster(xy)
    out = summarise(with_q, labels, evaluators, xy, n_main)
    out.update({"n_no_question": len(traces) - len(with_q), "xy": xy, "labels": labels,
                "questions": [t.question for t in with_q]})
    return out


_PAGE = """<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Trace map, __TITLE__</title>
<style>
:root{color-scheme:light;--surface:#ffffff;--text:#191919;--muted:#666666;--point:#8c8c8c;--ring:#7a7a7a;--accent:#257de0;--line:#e3e3e3}
@media (prefers-color-scheme:dark){:root:not([data-theme="light"]){color-scheme:dark;--surface:#191919;--text:#efefef;--muted:#9c9c9c;--point:#7a7a7a;--ring:#a3a3a3;--accent:#338ced;--line:#333333}}
:root[data-theme="dark"]{color-scheme:dark;--surface:#191919;--text:#efefef;--muted:#9c9c9c;--point:#7a7a7a;--ring:#a3a3a3;--accent:#338ced;--line:#333333}
body{margin:0;padding:24px 16px;background:var(--surface);color:var(--text);font:14px/1.5 system-ui,-apple-system,sans-serif}
main{max-width:1000px;margin:0 auto}
h1{font-size:18px;margin:0 0 4px} p{margin:0 0 12px;color:var(--muted);max-width:70ch}
.bar{display:flex;gap:6px;justify-content:flex-end;margin-bottom:6px}
button{font:inherit;font-size:13px;color:var(--text);background:var(--surface);border:1px solid var(--line);border-radius:6px;padding:2px 10px;cursor:pointer}
button:hover{border-color:var(--muted)}
.wrap{position:relative} canvas{width:100%;aspect-ratio:4/3;display:block;border:1px solid var(--line);border-radius:8px;cursor:grab}
canvas.drag{cursor:grabbing}
#tip{position:absolute;pointer-events:none;background:var(--surface);color:var(--text);border:1px solid var(--line);border-radius:6px;padding:6px 8px;max-width:320px;font-size:13px;box-shadow:0 2px 8px rgba(0,0,0,.15)}
.tbl{overflow-x:auto;margin-top:16px} table{border-collapse:collapse;width:100%;font-variant-numeric:tabular-nums}
th,td{text-align:left;padding:6px 8px;border-bottom:1px solid var(--line);vertical-align:top} th{color:var(--muted);font-weight:600}
td.num,th.num{text-align:right} tr[data-c]{cursor:pointer} tr[data-c]:hover,tr.on{background:color-mix(in srgb,var(--accent) 12%,transparent)}
</style></head><body><main>
<h1>Trace map, __TITLE__</h1>
<p>Each dot is a trace. Similar traces sit close together, numbers mark clusters, and rings are traces unlike any cluster. Hover a dot to see its question. Click a row to zoom to its cluster, drag to move around, and pinch or hold Ctrl and scroll to zoom.</p>
<div class="bar"><button id="out" aria-label="Zoom out">&minus;</button><button id="in" aria-label="Zoom in">+</button><button id="all">Show all</button></div>
<div class="wrap"><canvas id="map" aria-label="Trace map"></canvas><div id="tip" hidden></div></div>
<div class="tbl"><table><thead><tr><th>Cluster</th><th class="num">Traces</th><th class="num">Share</th><th class="num">Scored</th><th>Keywords</th><th>How the agent handled it</th></tr></thead><tbody id="rows"></tbody></table></div>
</main>
<script>
const D=__DATA__;
const cv=document.getElementById('map'),tip=document.getElementById('tip'),ctx=cv.getContext('2d');
let on=null,hover=null,pick=null,W=0,H=0,P=[],queued=false,drag=null;
const css=k=>getComputedStyle(document.documentElement).getPropertyValue(k).trim();
const xs=D.points.map(p=>p[0]),ys=D.points.map(p=>p[1]),pad=24;
const x0=Math.min(...xs),x1=Math.max(...xs),y0=Math.min(...ys),y1=Math.max(...ys);
// the view: data point at the centre of the canvas and zoom k, where k=1 fits every trace
const V={mx:(x0+x1)/2,my:(y0+y1)/2,k:1};
const base=()=>Math.min((W-2*pad)/((x1-x0)||1),(H-2*pad)/((y1-y0)||1));
const sx=v=>W/2+(v-V.mx)*base()*V.k,sy=v=>H/2-(v-V.my)*base()*V.k;
const clampK=k=>Math.max(0.5,Math.min(400,k));
function zoomAt(f,X,Y){const s=base()*V.k,dx=V.mx+(X-W/2)/s,dy=V.my-(Y-H/2)/s;V.k=clampK(V.k*f);
  const s2=base()*V.k;V.mx=dx-(X-W/2)/s2;V.my=dy+(Y-H/2)/s2;redraw()}
function showAll(){V.mx=(x0+x1)/2;V.my=(y0+y1)/2;V.k=1;setPick(null)}
// a hovered row highlights its cluster for the moment; a clicked row keeps it highlighted
function setPick(id){pick=id;for(const tr of document.querySelectorAll('tr[data-c]'))tr.classList.toggle('on',pick!==null&&tr.dataset.c==String(pick));redraw()}
function q(a,t){const b=[...a].sort((u,v)=>u-v);return b[Math.min(b.length-1,Math.floor(t*(b.length-1)))]}
function fit(id){const pts=D.points.filter(p=>p[2]===id);if(id<0||!pts.length){showAll();return}
  const a=q(pts.map(p=>p[0]),0.02),b=q(pts.map(p=>p[0]),0.98),c=q(pts.map(p=>p[1]),0.02),d=q(pts.map(p=>p[1]),0.98);
  V.mx=(a+b)/2;V.my=(c+d)/2;V.k=clampK(Math.min((W-2*pad)/((b-a)||1e-9),(H-2*pad)/((d-c)||1e-9))/base()*0.8);redraw()}
function redraw(){if(!queued){queued=true;requestAnimationFrame(()=>{queued=false;draw()})}}
function draw(){
  on=hover!==null?hover:pick;const r=cv.getBoundingClientRect(),dpr=window.devicePixelRatio||1;W=r.width;H=r.height;
  cv.width=W*dpr;cv.height=H*dpr;ctx.setTransform(dpr,0,0,dpr,0,0);ctx.clearRect(0,0,W,H);
  P=D.points.map(p=>[sx(p[0]),sy(p[1]),p[2],p[3]]);
  const point=css('--point'),ring=css('--ring'),accent=css('--accent');
  for(const p of P){if(p[0]<-4||p[0]>W+4||p[1]<-4||p[1]>H+4)continue;ctx.beginPath();ctx.arc(p[0],p[1],2.5,0,7);
    if(p[2]<0){ctx.strokeStyle=on===-1?accent:ring;ctx.globalAlpha=on===null||on===-1?0.7:0.25;ctx.lineWidth=1;ctx.stroke()}
    else{ctx.fillStyle=p[2]===on?accent:point;ctx.globalAlpha=on===null||p[2]===on?0.8:0.25;ctx.fill()}
    ctx.globalAlpha=1}
  // cluster numbers just above each cluster's middle, so a stack of identical traces stays visible, largest first;
  // a label that would overlap one already drawn moves further up or down, or waits for a closer zoom
  ctx.font='600 13px system-ui,sans-serif';ctx.textAlign='center';ctx.textBaseline='middle';
  const placed=[];
  for(const c of D.clusters){if(c.id<0)continue;const x=sx(c.cx);
    for(const off of [-12,12,-28,28,-44,44]){const y=sy(c.cy)+off,w=ctx.measureText(c.id).width+6;
      if(x<0||x>W||y<8||y>H-8)break;
      if(placed.some(b=>Math.abs(b[0]-x)<(b[2]+w)/2&&Math.abs(b[1]-y)<15))continue;
      placed.push([x,y,w]);ctx.lineWidth=3;ctx.strokeStyle=css('--surface');ctx.strokeText(c.id,x,y);
      ctx.fillStyle=css('--text');ctx.fillText(c.id,x,y);break}}
}
function near(mx,my){let b=null,bd=24*24;for(const p of P){const d=(p[0]-mx)**2+(p[1]-my)**2;if(d<bd){bd=d;b=p}}return b}
const local=e=>{const r=cv.getBoundingClientRect();return [e.clientX-r.left,e.clientY-r.top]};
cv.addEventListener('pointerdown',e=>{if(e.pointerType!=='mouse'||e.button!==0)return;drag=local(e);cv.classList.add('drag');cv.setPointerCapture(e.pointerId);tip.hidden=true});
cv.addEventListener('pointerup',e=>{drag=null;cv.classList.remove('drag')});
cv.addEventListener('pointermove',e=>{const [X,Y]=local(e);
  if(drag){const s=base()*V.k;V.mx-=(X-drag[0])/s;V.my+=(Y-drag[1])/s;drag=[X,Y];redraw();return}
  const p=near(X,Y);if(!p){tip.hidden=true;return}const c=D.clusters.find(c=>c.id===p[2]);
  tip.textContent='';const h=document.createElement('strong');h.textContent=p[2]<0?'Unlike any cluster':'Cluster '+p[2]+(c&&c.small?' (small)':'')+(c&&c.keywords?', '+c.keywords:'');
  const t=document.createElement('div');t.textContent=p[3];tip.append(h,t);tip.hidden=false;
  tip.style.left=Math.max(0,Math.min(p[0]+12,W-330))+'px';tip.style.top=(p[1]>H-120?p[1]-12-tip.offsetHeight:p[1]+12)+'px'});
cv.addEventListener('pointerleave',()=>{tip.hidden=true});
cv.addEventListener('wheel',e=>{if(!e.ctrlKey&&!e.metaKey)return;e.preventDefault();const [X,Y]=local(e);zoomAt(Math.exp(-e.deltaY*0.01),X,Y)},{passive:false});
cv.addEventListener('dblclick',showAll);
document.getElementById('in').onclick=()=>zoomAt(1.6,W/2,H/2);
document.getElementById('out').onclick=()=>zoomAt(1/1.6,W/2,H/2);
document.getElementById('all').onclick=showAll;
const tb=document.getElementById('rows');
for(const c of D.clusters){const tr=document.createElement('tr');tr.dataset.c=c.id;
  for(const [v,cls] of [[c.id<0?'None':c.small?c.id+' (small)':c.id,''],[c.n.toLocaleString(),'num'],[c.share,'num'],[c.scored.toLocaleString(),'num'],[c.keywords,''],[c.behaviour,'']]){
    const td=document.createElement('td');td.textContent=v;if(cls)td.className=cls;tr.append(td)}
  tr.addEventListener('mouseenter',()=>{hover=c.id;redraw()});
  tr.addEventListener('mouseleave',()=>{hover=null;redraw()});
  tr.addEventListener('click',()=>{fit(c.id);setPick(c.id);cv.scrollIntoView({behavior:'smooth',block:'nearest'})});tb.append(tr)}
new ResizeObserver(redraw).observe(cv);
matchMedia('(prefers-color-scheme: dark)').addEventListener('change',redraw);
new MutationObserver(redraw).observe(document.documentElement,{attributes:true,attributeFilter:['data-theme']});
</script></body></html>
"""


def write_html(m: dict, path, title: str) -> None:
    """A standalone page with the map and its cluster table. It holds each trace's question,
    so treat it like the project's data."""
    xy, labels = m["xy"], m["labels"]
    clusters = []
    for c in m["clusters"]:
        idx = labels == c["id"]
        cx, cy = (np.median(xy[idx], axis=0) if idx.any() else (0.0, 0.0))
        clusters.append({"id": c["id"], "small": c["small"], "n": c["n"], "share": f"{100 * c['share']:.0f}%", "scored": c["scored"],
                         "keywords": ", ".join(c["keywords"]), "behaviour": c["behaviour"],
                         "cx": round(float(cx), 4), "cy": round(float(cy), 4)})
    points = [[round(float(x), 4), round(float(y), 4), int(lab), q[:160]]
              for (x, y), lab, q in zip(xy, labels, m["questions"])]
    data = json.dumps({"points": points, "clusters": clusters}).replace("</", "<\\/")
    page = _PAGE.replace("__TITLE__", html.escape(title)).replace("__DATA__", data)
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)
