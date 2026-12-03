"""Browser-rendered test pairs for m-spec.

Spec side = Firefox at 1x (stands in for the Figma export), implementation side =
Chromium at 2x (the Playwright screenshot). Each fixture page is rendered with a
data seed (text, numbers, photos, chart values, row count) and an optional DOM
mutation (structural drift).

  nix develop .#web -c python webtest.py [--out out/web] [--only SUBSTR] [--render-only]
"""
import argparse, base64, io, json, random, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
from PIL import Image
from scipy.ndimage import gaussian_filter

HERE = Path(__file__).parent
WORDS = ("casa luce giardino terrazzo bilocale centro navigli porta romana studio moderno "
         "arredato luminoso balcone ascensore metro parco tranquillo ristrutturato ampio").split()


def photo(rng, w=320, h=220):
    """Procedural 'photo': smooth colour fields plus fine texture, so it is high-entropy."""
    r = np.random.default_rng(rng.randrange(1 << 30))
    a = np.stack([gaussian_filter(r.random((h, w)), s) for s in (18, 9, 3)], -1)
    a = (a - a.min((0, 1))) / np.ptp(a, (0, 1)) * 0.8 + r.random((h, w, 3)) * 0.2
    buf = io.BytesIO()
    Image.fromarray((a * 255).astype(np.uint8)).save(buf, "JPEG", quality=85)
    return "data:image/jpeg;base64," + base64.b64encode(buf.getvalue()).decode()


def text(rng, lo, hi):
    return " ".join(rng.choice(WORDS) for _ in range(rng.randint(lo, hi))).capitalize()


CSS = """
*{box-sizing:border-box}body{margin:0;font:14px/1.4 sans-serif;color:#1c2333;background:#eceef2}
.nav{background:#1f2937;color:#fff;height:64px;display:flex;align-items:center;padding:0 32px;gap:16px}
.nav b{font-size:20px;flex:1}.btn{border:1px solid #c9cfdc;background:#fff;color:#1f2937;border-radius:8px;padding:8px 14px;display:inline-block}
.btn.pri{background:#0d9488;color:#fff;border-color:#0d9488}
.wrap{display:flex;gap:24px;padding:24px 32px;align-items:flex-start}
.side{width:220px;background:#fff;border-radius:14px;padding:12px}.side div{padding:10px 12px;border-radius:8px}
.side .on{background:#d9f2ef;color:#0d9488}
.main{flex:1;min-width:0}.card{background:#fff;border-radius:14px;padding:24px;margin-bottom:24px}
.head{display:flex;align-items:center;gap:12px;margin-bottom:20px}.head h2{margin:0;font-size:18px;flex:1}
.chip{background:#eef0f4;border-radius:6px;padding:2px 8px;font-size:12px}
.kpis{display:flex;gap:24px}.kpis div{flex:1}.kpis b{display:block;font-size:32px}
.chart{display:flex;align-items:flex-end;gap:6px;height:160px;margin-top:24px}.chart i{flex:1;background:#0d9488;border-radius:4px}
table{width:100%;border-collapse:collapse}th{text-align:left;font-size:11px;color:#667;background:#f3f4f7;padding:10px}
td{padding:12px 10px;border-top:1px solid #e3e5ea;vertical-align:middle}td img{width:64px;height:44px;border-radius:6px;display:block}
.bar{background:#d9f2ef;border-radius:6px;padding:6px 10px;margin:8px 0;white-space:nowrap}
.cols{display:flex;gap:32px}.cols>div{flex:1}
.item{display:flex;gap:20px;background:#fff;border-radius:14px;padding:16px;margin-bottom:20px}
.item img{width:240px;height:170px;border-radius:10px}.item h3{margin:0 0 6px;font-size:18px}
.tags span{display:inline-block;background:#eef0f4;border-radius:6px;padding:3px 8px;margin:6px 6px 0 0;font-size:12px}
.price{margin-left:auto;text-align:right;font-size:22px;font-weight:700;align-self:flex-end}
.map{width:420px;height:560px;border-radius:14px;flex:none}
.dark{background:#12151c;color:#e6e8ee}.dark .card,.dark .side,.dark .item{background:#1d222d}
.dark th{background:#262c39;color:#9aa}.dark td{border-color:#2d3442}.dark .chip,.dark .tags span{background:#2d3442}
.dark .btn{background:#1d222d;color:#cdd6f4;border-color:#3a4254}.dark .btn.pri{background:#0d9488;color:#fff}
.form label{display:block;margin:14px 0 6px;font-size:13px}.form input{width:100%;padding:10px;border:1px solid #c9cfdc;border-radius:8px;font:inherit}
.modal{width:480px;margin:60px auto;background:#fff;border-radius:18px;padding:28px;box-shadow:0 10px 40px #0004}
.row{display:flex;gap:12px;justify-content:flex-end;margin-top:24px;align-items:center}
.toggle{width:44px;height:26px;border-radius:13px;background:#0d9488;position:relative;flex:none}
.toggle:after{content:"";position:absolute;right:3px;top:3px;width:20px;height:20px;border-radius:50%;background:#fff}
"""


def dashboard(rng, dark=False):
    kpis = "".join(f"<div>{text(rng,1,2)}<b>{rng.randint(3,9999)}</b></div>" for _ in range(4))
    bars = "".join(f'<i style="height:{rng.randint(5,100)}%"></i>' for _ in range(24))
    lists = "".join("<div>" + "".join(
        f'<div style="display:flex;align-items:center"><div class="bar" style="width:{rng.randint(15,70)}%">{text(rng,1,2)}</div>'
        f'<span style="margin-left:auto">{rng.randint(1,999)}</span></div>' for _ in range(5)) + "</div>" for _ in range(2))
    rows = "".join(f'<tr><td><img src="{photo(rng)}"></td><td><b>{text(rng,2,4)}</b><br>{rng.randint(500,2500)} €/mese</td>'
                   f"<td>{rng.randint(0,2000)}</td><td>{rng.randint(0,300)}</td><td class='act'><span class='btn'>Apri</span></td></tr>"
                   for _ in range(rng.randint(3, 6)))
    side = "".join(f'<div class="{"on" if i == 2 else ""}">{text(rng,1,1)}</div>' for i in range(6))
    return f"""<body class="{'dark' if dark else ''}"><div class="nav"><b>acme</b><span class="btn" id="pub">Nuova inserzione</span><span class="btn" id="menu">☰</span></div>
<div class="wrap"><div class="side" id="side">{side}</div><div class="main">
<div class="card" id="stats"><div class="head"><h2>{text(rng,2,4)}</h2><span class="btn" id="dd1">{text(rng,2,3)} ▾</span><span class="btn" id="dd2">{rng.randint(1,28)} ott – {rng.randint(1,28)} nov ▾</span></div>
<div class="kpis" id="kpis">{kpis}</div><div class="chart">{bars}</div></div>
<div class="card" id="analisi"><div class="head"><h2>{text(rng,2,3)}</h2></div><div class="cols">{lists}</div></div>
<div class="card" id="tbl"><div class="head"><h2>{text(rng,2,3)}</h2><span class="chip">{text(rng,1,1)}</span></div>
<table><tr><th></th><th>ANNUNCIO</th><th>RICERCHE</th><th>CONTATTI</th><th class="act"></th></tr>{rows}</table></div>
</div></div></body>"""


def listing(rng, dark=False):
    items = "".join(f'<div class="item"><img src="{photo(rng)}"><div><h3>{text(rng,3,5)}</h3>{rng.randint(30,140)} m² · {rng.randint(1,5)}° piano'
                    f'<div class="tags">{"".join(f"<span>{text(rng,1,1)}</span>" for _ in range(rng.randint(1,4)))}</div></div>'
                    f'<div class="price">{rng.randint(500,2500)} €</div></div>' for _ in range(rng.randint(2, 4)))
    chips = "".join(f'<span class="btn" style="border-radius:20px">{text(rng,1,2)}</span> ' for _ in range(4))
    return f"""<body class="{'dark' if dark else ''}"><div class="nav"><b>acme</b><span class="btn" id="pub">Nuova inserzione</span></div>
<div style="padding:16px 32px" id="chips">{chips}<span class="btn" id="save" style="float:right">Salva ricerca</span></div>
<div class="wrap" style="padding-top:8px"><div class="main" id="list"><h2 style="margin:0 0 16px">{text(rng,3,5)}</h2>{items}</div>
<img class="map" id="map" src="{photo(rng, 420, 560)}"></div></body>"""


def modal(rng, dark=False):
    return f"""<body class="{'dark' if dark else ''}" style="min-height:700px"><div class="nav"><b>acme</b></div>
<div class="modal form" id="modal"><div class="head"><h2>{text(rng,2,3)}</h2><span class="btn" id="x">✕</span></div>
<div>{text(rng,5,9)}.</div><label>{text(rng,1,1)}</label><input id="inp" value="{text(rng,2,5)}">
<div class="row" style="justify-content:flex-start" id="tg"><div class="toggle"></div><span>{text(rng,3,5)}</span></div>
<div class="row"><span id="cancel">Annulla</span><span class="btn pri" id="ok">{text(rng,1,2)}</span></div></div></body>"""


PAGES = {"dashboard": (dashboard, 1280), "listing": (listing, 1280), "modal": (modal, 900), "mdash": (dashboard, 820)}
# name -> JS run on the implementation side only. Every one of these is structural drift.
DRIFT = {
    "dashboard": {
        "rm-dropdown": "dd1.remove()", "rm-both-dropdowns": "dd1.remove();dd2.remove()", "rm-section": "analisi.remove()",
        "rm-column": "document.querySelectorAll('.act').forEach(e=>e.remove())", "rm-menu-btn": "menu.remove()",
        "shift-kpis-20": "kpis.style.marginLeft='20px'", "recolor-card": "stats.style.background='#f3e9d2'",
        "swap-sections": "tbl.parentNode.insertBefore(tbl,analisi)", "wider-sidebar": "side.style.width='280px'",
        "add-chip": "document.querySelector('#stats h2').insertAdjacentHTML('afterend','<span class=chip>esempio</span>')",
        "rm-chart": "document.querySelector('.chart').remove()", "pad-card": "stats.style.padding='40px'",
    },
    "listing": {
        "rm-map": "map.remove()", "blank-map": "map.outerHTML='<div class=map style=\"background:#c9ccd3\"></div>'",
        "rm-save": "save.remove()", "rm-photos": "document.querySelectorAll('.item img').forEach(e=>e.remove())",
        "photo-right": "document.querySelectorAll('.item img').forEach(e=>e.style.order=3)",
        "bigger-photos": "document.querySelectorAll('.item img').forEach(e=>{e.style.width='300px';e.style.height='210px'})",
        "recolor-pub": "pub.style.background='#2bb673';pub.style.color='#fff'",
    },
    "modal": {
        "rm-close": "x.remove()", "rm-toggle": "tg.remove()", "rm-input": "inp.previousElementSibling.remove();inp.remove()",
        "rm-cancel": "cancel.remove()", "wider-modal": "modal.style.width='600px'", "buttons-left": "ok.parentNode.style.justifyContent='flex-start'",
        "recolor-ok": "ok.style.background='#b91c1c';ok.style.borderColor='#b91c1c'", "shift-modal-24": "modal.style.marginLeft='calc(50% - 216px)'",
    },
}
DRIFT["mdash"] = {k: DRIFT["dashboard"][k] for k in ("rm-dropdown", "rm-section", "recolor-card", "rm-chart")}


def cases():
    """(name, expected, page, spec_seed, impl_seed, dark, js)"""
    for page in PAGES:
        for dark in (False, True) if page != "mdash" else (False,):
            t = f"{page}{'-dark' if dark else ''}"
            yield f"{t}/same-data", "IN_SPEC", page, 1, 1, dark, ""
            for s in (2, 3, 4):
                yield f"{t}/data-seed{s}", "IN_SPEC", page, 1, s, dark, ""
            for k, js in DRIFT[page].items():
                yield f"{t}/{k}", "DRIFT", page, 1, 1, dark, js
                if not dark:  # drift hidden among different data: the realistic case
                    yield f"{t}/{k}+data", "DRIFT", page, 1, 2, dark, js


def render(todo, out):
    from playwright.sync_api import sync_playwright
    with sync_playwright() as p:
        ff, ch = p.firefox.launch(), p.chromium.launch()
        for name, _, page, s1, s2, dark, js in todo:
            d = out / name
            d.mkdir(parents=True, exist_ok=True)
            fn, width = PAGES[page]
            for browser, scale, seed, script, f in ((ff, 1, s1, "", "figma.png"), (ch, 2, s2, js, "playwright.png")):
                pg = browser.new_page(viewport={"width": width, "height": 700}, device_scale_factor=scale)
                pg.set_content(f"<!doctype html><style>{CSS}</style>{fn(random.Random(seed), dark)}")
                if script:
                    pg.evaluate(script)
                pg.screenshot(path=d / f, full_page=True)
                pg.close()


def judge(case, out):
    d = out / case[0]
    r = subprocess.run([sys.executable, HERE / "mspec.py", d / "figma.png", d / "playwright.png", "--out", d],
                       capture_output=True, text=True)
    try:
        j = json.loads(r.stdout)
        return j["verdict"], j["score"], len(j["regions"])
    except Exception:
        return "ERROR", 0, (r.stderr or r.stdout)[-200:]


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=HERE / "out/web")
    ap.add_argument("--only", default="")
    ap.add_argument("--render-only", action="store_true")
    a = ap.parse_args()
    todo = [c for c in cases() if a.only in c[0]]
    render(todo, a.out)
    if a.render_only:
        sys.exit(print(f"rendered {len(todo)} pairs to {a.out}"))
    with ThreadPoolExecutor(6) as ex:
        res = list(ex.map(lambda c: judge(c, a.out), todo))
    bad = 0
    for c, (v, s, n) in zip(todo, res):
        ok = v == c[1]
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {c[0]:38} expected {c[1]:8} got {v:8} score {s:<8.4g} regions {n}")
    for exp in ("IN_SPEC", "DRIFT"):
        sel = [(c, r) for c, r in zip(todo, res) if c[1] == exp]
        print(f"{exp}: {sum(r[0] == exp for _, r in sel)}/{len(sel)} correct")
    sys.exit(bool(bad))
