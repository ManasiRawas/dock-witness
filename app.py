"""
Dock Witness: prove what arrived.

    streamlit run app.py
"""
from __future__ import annotations

import json
from html import escape
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from witness.case import Order, judge, letter, open_photo, pack, tower_link
from witness.eye import Eye, mark

ROOT = Path(__file__).parent
FIRE, GH = "https://manasi-live-fire.streamlit.app", "https://github.com/ManasiRawas/dock-witness"
RED, GREEN, AMBER, GREY, INK, KRAFT = "#b3261e", "#2b6a3d", "#8f5600", "#6d6259", "#1b1713", "#7a4f28"
SAY = {"damaged": ("DAMAGED", RED), "intact": ("NO DAMAGE SEEN", GREEN), "unsure": ("NOT SURE", AMBER), "retake": ("TAKE AGAIN", GREY)}

st.set_page_config(page_title="Dock Witness", page_icon="📦", layout="wide")
st.markdown(f"""<style>
.block-container{{padding-top:3.2rem;max-width:1200px}}[data-testid=stHeader]{{background:transparent}}
.tape{{display:grid;grid-template-columns:auto 1fr auto;border:3px solid {INK};margin-bottom:8px}}
.tape b{{background:{INK};color:#fff;font:700 2.2rem/1 'Archivo Narrow',sans-serif;padding:14px 18px}}.tape span{{padding:0 18px;align-self:center;font-size:1.08rem}}
.tape i{{width:150px;margin:8px 12px;background:repeating-linear-gradient(90deg,{INK} 0 3px,#fff 3px 5px,{INK} 5px 6px,#fff 6px 11px,{INK} 11px 15px,#fff 15px 17px)}}
.v{{font:700 1.25rem/1.2 'Archivo Narrow',sans-serif;margin:2px 0 0}}.s{{color:{GREY};font-size:.93rem;line-height:1.45;margin:0 0 6px;overflow-wrap:anywhere}}
.lead{{font-size:1.12rem;max-width:70ch;margin:.3rem 0 .8rem}}.note{{color:{GREY};font-size:.93rem;max-width:78ch}}
.po{{display:grid;grid-template-columns:repeat(auto-fit,minmax(130px,1fr));border:2px solid {INK};margin:6px 0 14px}}.po div{{padding:8px 14px;border-right:1px solid #d6cbbd}}.po small{{display:block;color:{GREY}}}.po strong{{font:700 1.25rem 'Archivo Narrow',sans-serif}}
.bill{{background:{INK};color:#fff;padding:16px 20px}}.bill .n{{font:700 3rem/1.05 'Archivo Narrow',sans-serif}}.bill p{{margin:.2rem 0;color:#e8dfd4}}
.wait{{border:3px solid {AMBER};padding:12px 18px}}.wait h4{{margin:0;padding:0;color:{AMBER};font:700 1.4rem 'Archivo Narrow',sans-serif}}.wait ul{{margin:.3rem 0 0 1.1rem;padding:0}}.wait li{{margin:.25rem 0}}
@media(max-width:700px){{.tape{{grid-template-columns:1fr}}.tape i{{display:none}}.tape span{{padding:10px 18px}}.tape b{{font-size:1.7rem}}}}
</style>""", unsafe_allow_html=True)
ss = st.session_state
ss.setdefault("person", {})


@st.cache_resource(show_spinner="Opening my eyes")
def eye() -> Eye:
    e = Eye()
    _ = e.net
    return e


@st.cache_resource(show_spinner="Looking at the photos", max_entries=60)
def see(name: str, data: bytes):
    return open_photo(name, data, eye())


@st.cache_data
def deliveries() -> dict:
    return json.loads((ROOT / "data" / "deliveries.json").read_text())


@st.cache_data
def report() -> dict:
    return json.loads((ROOT / "model" / "report.json").read_text())


def verdict(v: str, extra: str = "") -> str:
    w, c = SAY[v]
    return f'<p class="v" style="color:{c}">{w}{extra}</p>'


st.markdown('<div class="tape"><b>DOCK WITNESS</b><span>Prove what arrived, before anyone argues about it.</span><i></i></div>', unsafe_allow_html=True)
view = st.segmented_control("View", ["Check a delivery", "Try your own box", "How often is it right?", "How it works"], default="Check a delivery", label_visibility="collapsed") or "Check a delivery"


def delivery():
    d = deliveries()
    po = st.radio("Delivery", list(d), horizontal=True, format_func=lambda k: d[k]["title"], label_visibility="collapsed")
    s = d[po]
    order = Order(po, s["supplier"], s["part"], s["plant"], s["boxes"], s["units_per_box"], s["unit_price"])
    st.markdown(f'<p class="lead">{escape(s["story"])}</p><div class="po">' + "".join(f"<div><small>{a}</small><strong>{escape(str(b))}</strong></div>" for a, b in (
        ("Order", po), ("Supplier", s["supplier"]), ("Item", s["part"]), ("Ordered", f"{order.boxes} boxes, {order.units} units"), ("To", s["plant"]), ("Value", f"€{order.units * order.unit_price:,.0f}"))) + "</div>", unsafe_allow_html=True)
    photos = [see(f, (ROOT / "data" / "photos" / f).read_bytes()) for f in s["photos"]]
    for p in photos:
        p.person = ss.person.get(p.name)
    left, right = st.columns([1.75, 1], gap="large")
    with left:
        cols = st.columns(3)
        for i, p in enumerate(photos):
            with cols[i % 3], st.container(border=True):
                st.image(mark(p.rgb, p.look) if p.verdict != "intact" else p.rgb, width="stretch")
                lab = p.reading.label
                st.markdown(verdict(p.verdict, " (you)" if p.person else "") + f'<p class="s">{f"{lab.po}, box {lab.box} of {lab.boxes}" if lab else "Label not readable"}'
                            f'{f"<br>{escape(p.look.reasons[0])}" if p.verdict in ("retake", "unsure") else ""}</p>', unsafe_allow_html=True)
                if p.look.verdict == "unsure":
                    if st.button("It is damaged", key=f"d{p.name}", width="stretch"):
                        ss.person[p.name] = "damaged"
                        st.rerun()
                    if st.button("It is fine", key=f"f{p.name}", width="stretch"):
                        ss.person[p.name] = "intact"
                        st.rerun()
    with right:
        n = st.number_input("How many boxes do you count on the dock?", 0, 200, s["counted"], key=f"n{po}", help="You are the second witness. The photos are the first.")
        c = judge(order, photos, int(n))
        stops = [f.text for f in c.findings if f.kind == "stop"]
        if stops:
            st.markdown('<div class="wait"><h4>No claim yet</h4><ul>' + "".join(f"<li>{escape(t)}</li>" for t in stops) + "</ul></div>", unsafe_allow_html=True)
        elif not c.lost_units:
            st.markdown(f'<div class="bill"><div class="n">All good</div><p>{c.received} of {order.boxes} boxes arrived with no visible damage. Nothing to claim.</p></div>', unsafe_allow_html=True)
        else:
            bits = [f"{len(c.missing)} missing (box {', '.join(map(str, c.missing))})"] * bool(c.missing) + [f"{len(c.damaged)} damaged (box {', '.join(map(str, c.damaged))})"] * bool(c.damaged)
            st.markdown(f'<div class="bill"><p>Claim</p><div class="n">€{c.claim:,.0f}</div><p>{c.lost_units} of {order.units} units: {" and ".join(bits)}.</p></div>', unsafe_allow_html=True)
        for t in dict.fromkeys(f.text for f in c.findings if f.kind == "fact"):
            st.caption(t)
        if c.ready and c.lost_units:
            st.download_button("Download the evidence pack", pack(c, photos), f"claim_{po}.zip", "application/zip", type="primary", width="stretch")
            st.link_button("What does this do to production?", tower_link(c, FIRE), width="stretch", help="Opens Control Tower: Live Fire with this delivery.")
            with st.expander("Read the claim letter", expanded=True):
                st.text(letter(c))
    st.markdown('<p class="note">Orders and companies are invented. The boxes are real public photos (CC BY 4.0) with a printed label added; the final model was not trained on these parcels. They were picked to show each situation, so judge accuracy by the test page, not by these. The outline shows the area that led the model to its answer. '
                'It is a rough pointer, not a measurement.</p>', unsafe_allow_html=True)


def own():
    st.markdown('<p class="lead">Point your phone at any cardboard box. Better still, find a crushed one. Then try to fool it: a blurred photo, a dark one, or no box at all.</p>', unsafe_allow_html=True)
    how = st.segmented_control("Photo from", ["Camera", "File"], default="Camera") or "Camera"
    f = st.camera_input("Take a photo of one box") if how == "Camera" else st.file_uploader("Choose a photo", type=["jpg", "jpeg", "png", "webp"])
    st.caption("Your photo stays in this session's memory and is not saved.")
    if not f:
        return
    try:
        p = see(f.name, f.getvalue())
    except ValueError as e:
        st.error(str(e))
        return
    a, b = st.columns([1.2, 1], gap="large")
    a.image(mark(p.rgb, p.look), width="stretch")
    with b:
        st.markdown(verdict(p.look.verdict) + f'<p class="lead">{escape(p.look.reasons[0])}</p>', unsafe_allow_html=True)
        if p.look.verdict != "retake":
            e = eye()
            fig = go.Figure(go.Scatter(x=[p.look.score], y=[0], mode="markers", marker=dict(size=18, color=INK), hovertemplate="Score %{x:.1f}<extra></extra>"))
            for x0, x1, c, t in ((-10, e.lo, "#cfe3d3", "no damage"), (e.lo, e.hi, "#f4e0bb", "ask a person"), (e.hi, 10, "#f1c9c5", "damaged")):
                fig.add_shape(type="rect", x0=x0, x1=x1, y0=-1, y1=1, fillcolor=c, line_width=0, layer="below")
                fig.add_annotation(x=(x0 + x1) / 2, y=1.35, text=t, showarrow=False, font=dict(size=13, color=INK))
            fig.update_layout(height=110, margin=dict(l=0, r=0, t=26, b=0), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", showlegend=False)
            fig.update_xaxes(visible=False, range=[-10, 10])
            fig.update_yaxes(visible=False, range=[-1.2, 1.7])
            st.plotly_chart(fig, width="stretch", config={"displayModeBar": False})
        if p.reading.codes or p.reading.text:
            st.markdown("**What I could read**")
            st.text("\n".join([*(f"Code: {c}" for c in p.reading.codes), *p.reading.text]))
        else:
            st.caption("I found no code or text on it.")


def right():
    r = report()
    asked = r["sent_to_person"]
    st.header("How often is it right?")
    st.markdown(f'<p class="lead">Tested on {r["photos"]} real box photos, {r["damaged"]} of them damaged. Each photo was judged by a model that had never seen that parcel.</p>', unsafe_allow_html=True)
    c = st.columns(3)
    c[0].metric("Right, when it answers", f"{r['sure_accuracy']:.0%}")
    c[1].metric("Photos it hands to a person", f"{asked / r['photos']:.0%}")
    c[2].metric("Damaged boxes it calls fine", f"{r['missed_damage']} of {r['damaged']}", f"{r['plain_missed']} if forced to answer every time", delta_color="off", delta_arrow="off")
    t = pd.DataFrame(r["by_type"]).T.rename(index=lambda k: k.replace("_", " ").capitalize())
    fig = go.Figure()
    for col, name, color in (("flagged", "Found", KRAFT), ("asked", "Asked a person", "#d9b98f"), ("missed", "Missed", RED)):
        fig.add_bar(y=list(t.index), x=t[col], name=name, orientation="h", marker_color=color, text=[v or "" for v in t[col]], textposition="inside", insidetextanchor="middle", hovertemplate="%{y}: %{x} " + name.lower() + "<extra></extra>")
    fig.update_layout(barmode="stack", height=270, margin=dict(l=8, r=8, t=8, b=8), bargap=.35, legend=dict(orientation="h", y=1.18, x=0, traceorder="normal"), paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)", font=dict(family="Archivo, sans-serif", size=14, color=INK))
    fig.update_xaxes(title="Damaged photos", gridcolor="#ece5db")
    st.markdown("**By type of damage**")
    st.plotly_chart(fig, width="stretch")
    st.markdown("""**It is weak on wet stains.** It finds dents, tears and crushed corners, but a stain changes the colour and not the shape, so most stains go to a person and a few are missed. If water damage matters to you, a person should look at every box until there are more photos to learn from.

**Other limits**
- The two decision limits were set on the same test photos, so expect slightly worse results on a new dock.
- It judges the side in the photo. The other five sides are unknown, so the honest answer is "no damage seen", never "undamaged".
- 300 photos is a small set. The first job at a real customer would be to collect and label their own.
- A label on the box can sway the model, so the app covers its own labels before judging. On 120 test photos that cut changed verdicts from 13% to 8%.""")


def how():
    st.header("How it works")
    st.markdown(f"""
| Step | What happens |
|---|---|
| **Is the photo usable?** | Size, light and sharpness are checked first. A bad photo gets "take again", not a guess |
| **Is it a parcel?** | The photo is compared with known parcels. A cat, a wall or a screenshot is refused |
| **Is it damaged?** | A small neural network (MobileNetV3, pretrained, with its last layer trained on 300 box photos) scores the box. In the middle zone it says "not sure" |
| **Which box is it?** | The code on the label is read. If it is torn, the printed text is read instead |
| **How many arrived?** | Labels are counted, not shapes, so photographing one box twice does not make two. Your own count must agree |
| **What do we claim?** | Missing and damaged units are priced from the order. The letter is a template, so it cannot invent anything |
| **Can it be proven?** | The pack holds the original photos with SHA-256 fingerprints, so later changes show |

Everything runs on an ordinary processor in well under a second per photo. No photo is sent to an outside AI service.

**The eyes and the brain:** a claim can be opened in [Control Tower: Live Fire]({FIRE}), which works out what the missing parts do to production.

[Code on GitHub]({GH}) · Built by [Manasi Rawas](https://linkedin.com/in/manasi-rawas-analytics)
""")
    with st.expander("Photo credits"):
        cr = json.loads((ROOT / "data" / "photo_credits.json").read_text())
        st.dataframe(pd.DataFrame(cr).T.reset_index(names="photo"), hide_index=True, width="stretch")


{"Check a delivery": delivery, "Try your own box": own, "How often is it right?": right, "How it works": how}[view]()
