import streamlit as st
import numpy as np
from scipy.interpolate import CubicSpline
import plotly.graph_objects as go

st.set_page_config(page_title="CoasterSim", page_icon="🎢", layout="wide",
                   initial_sidebar_state="expanded")

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Mono:wght@400;500&family=Syne:wght@400;600;700;800&display=swap');
html, body, [class*="css"] { font-family: 'Syne', sans-serif; }
.stApp { background: #0d0f14; color: #e8e6e0; }
section[data-testid="stSidebar"] { background: #111318 !important; border-right: 1px solid #1e2128; }

.top-bar { background:#111318; border-bottom:1px solid #1e2128; padding:1.2rem 2rem 1rem; margin:-1rem -1rem 0; display:flex; align-items:baseline; gap:1rem; }
.top-bar h1 { font-family:'Syne',sans-serif; font-size:1.7rem; font-weight:800; color:#f0ede6; margin:0; letter-spacing:-0.02em; }
.top-bar .sub { font-family:'DM Mono',monospace; font-size:0.72rem; color:#4a5060; text-transform:uppercase; letter-spacing:0.1em; }

.about-band { background:#111318; border-bottom:1px solid #1e2128; padding:1.2rem 2rem; margin:0 -1rem 2rem; }
.about-band p { font-size:0.88rem; color:#8a8f9e; line-height:1.7; margin:0; max-width:900px; }
.about-band .pill-row { display:flex; flex-wrap:wrap; gap:6px; margin-top:0.75rem; }
.pill { font-family:'DM Mono',monospace; font-size:0.65rem; color:#4a5060; border:1px solid #1e2128; border-radius:20px; padding:3px 10px; }
.pill.hi { color:#a78bfa; border-color:#a78bfa44; }

.stat-grid { display:grid; grid-template-columns:repeat(4,1fr); gap:12px; margin-bottom:1.5rem; }
.stat-card { background:#111318; border:1px solid #1e2128; border-radius:8px; padding:1rem 1.2rem; }
.stat-card .label { font-family:'DM Mono',monospace; font-size:0.65rem; color:#4a5060; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:4px; }
.stat-card .value { font-family:'Syne',sans-serif; font-size:1.6rem; font-weight:700; color:#f0ede6; line-height:1; }
.stat-card .unit { font-family:'DM Mono',monospace; font-size:0.7rem; color:#4a5060; margin-left:4px; }
.stat-card.warn .value { color:#ff6b4a; }
.stat-card.ok   .value { color:#4ade80; }

.section-label { font-family:'DM Mono',monospace; font-size:0.65rem; color:#4a5060; text-transform:uppercase; letter-spacing:0.12em; margin:1.8rem 0 0.6rem; padding-bottom:0.4rem; border-bottom:1px solid #1e2128; }
.sidebar-section { font-family:'DM Mono',monospace; font-size:0.6rem; color:#4a5060; text-transform:uppercase; letter-spacing:0.12em; margin:1.2rem 0 0.4rem; }

.info-box { background:#111318; border:1px solid #1e2128; border-left:3px solid #a78bfa; border-radius:0 8px 8px 0; padding:0.9rem 1.1rem; margin:0.5rem 0 1.2rem; }
.info-box p { font-family:'DM Mono',monospace; font-size:0.75rem; color:#8a8f9e; line-height:1.7; margin:0; }
.info-box .title { font-size:0.65rem; color:#a78bfa; text-transform:uppercase; letter-spacing:0.1em; margin-bottom:6px; }

.how-grid { display:grid; grid-template-columns:repeat(3,1fr); gap:12px; margin:0.6rem 0 1.5rem; }
.how-card { background:#111318; border:1px solid #1e2128; border-radius:8px; padding:0.9rem 1rem; }
.how-card .num { font-family:'DM Mono',monospace; font-size:0.65rem; color:#a78bfa; margin-bottom:5px; }
.how-card .htitle { font-family:'Syne',sans-serif; font-size:0.88rem; font-weight:600; color:#e8e6e0; margin-bottom:4px; }
.how-card .hdesc { font-family:'DM Mono',monospace; font-size:0.7rem; color:#4a5060; line-height:1.6; }

.formula-block { background:#0a0c10; border:1px solid #1e2128; border-radius:6px; padding:0.7rem 1rem; margin:0.4rem 0; font-family:'DM Mono',monospace; font-size:0.78rem; color:#a78bfa; }
</style>
""", unsafe_allow_html=True)


# ── physics engine ─────────────────────────────────────────────────────────────

def build_track(x_pts, z_pts, N=2000):
    t = np.linspace(0, 1, len(x_pts))
    tf = np.linspace(0, 1, N)
    x = CubicSpline(t, x_pts)(tf)
    z = np.maximum(CubicSpline(t, z_pts)(tf), 0.5)
    return x, z

def run_physics(x, z, v0, mu, mass, g=9.81):
    dx = np.diff(x); dz = np.diff(z)
    ds = np.sqrt(dx**2 + dz**2)
    s = np.concatenate([[0], np.cumsum(ds)])
    dxs = np.gradient(x, s); dzs = np.gradient(z, s)
    d2x = np.gradient(dxs, s); d2z = np.gradient(dzs, s)
    theta = np.arctan2(dzs, dxs)
    kappa = np.abs(dxs*d2z - dzs*d2x) / (dxs**2 + dzs**2)**1.5
    win = max(5, int(len(s)*0.015))
    kappa = np.convolve(kappa, np.ones(win)/win, mode='same')
    kappa = np.clip(kappa, 0, 1/5.0)
    v_ideal = np.sqrt(np.maximum(0, v0**2 + 2*g*(z[0] - z)))
    vf = np.zeros(len(s)); vf[0] = v0
    for i in range(1, len(s)):
        th = theta[i-1]; vn = max(vf[i-1], 0.01)
        dv = (-g*np.sin(th) - mu*g*abs(np.cos(th))) / vn
        vf[i] = max(0, vf[i-1] + dv*ds[i-1])
    G = (vf**2 * kappa) / g + np.cos(theta)
    ride_time = float(np.sum(ds / np.maximum(vf[:-1], 0.01)))
    return s, s[-1], theta, kappa, v_ideal, vf, G, ride_time, ds

def run_fatigue(G, s, vf, mass, ride_time, axle_d, axle_span, g=9.81):
    r = axle_d/2; I = np.pi*r**4/4
    sf = 1655e6; b = -0.076; se = 650e6; su = 1379e6
    sigma = np.abs(mass*g*G) * (axle_span/4) * r / I
    sigma_signed = np.sign(G) * sigma
    dsig = np.diff(sigma_signed)
    sc = np.where(dsig[:-1]*dsig[1:] < 0)[0] + 1
    if len(sc) < 4:
        sc = np.linspace(0, len(sigma_signed)-1, 6, dtype=int)
    pv_idx = np.unique(np.concatenate([[0], sc, [len(sigma_signed)-1]]))
    pv = sigma_signed[pv_idx]
    ranges = np.abs(np.diff(pv)); means = (pv[:-1]+pv[1:])/2
    sa = ranges/2; sm = means
    sa_eff = sa / np.maximum(0.01, 1 - np.minimum(sm, 0.8*su)/su)
    above = sa_eff > se
    with np.errstate(divide='ignore', invalid='ignore'):
        N_f = np.where(sa_eff <= se, np.inf,
              np.where(sa_eff >= su, 1.0,
              0.5*(np.maximum(sa_eff, 1)/sf)**(1/b)))
    D = float(np.sum(1/N_f[N_f < np.inf])) if (N_f < np.inf).any() else 0.0
    SF = 4; rpd = 8*3600/(ride_time+60)
    years = min((1/D)/SF/rpd/365, 999) if D > 0 else 999
    exp_SN = -1/b
    dmg = (np.maximum(sigma, 1e6)/1e6)**exp_SN
    dmg_norm = np.convolve(dmg/dmg.max(), np.ones(40)/40, mode='same')
    d_arr = np.linspace(0.04, 0.16, 60); life_arr = []
    for dj in d_arr:
        rj=dj/2; Ij=np.pi*rj**4/4; scale=(r/rj)*(I/Ij)
        sa_j = sa_eff*scale
        with np.errstate(divide='ignore', invalid='ignore'):
            Nf_j=np.where(sa_j<=se,np.inf,np.where(sa_j>=su,1.0,
                  0.5*(np.maximum(sa_j,1)/sf)**(1/b)))
        Dj=float(np.sum(1/Nf_j[Nf_j<np.inf])) if (Nf_j<np.inf).any() else 0
        life_arr.append(min((1/Dj)/SF/rpd/365, 999) if Dj>0 else 999)
    return dict(sigma_MPa=sigma/1e6, D=D, years=years,
                rides_safe=(1/D)/SF if D>0 else 999e6, rpd=rpd,
                sa_eff_MPa=sa_eff/1e6, N_f=N_f, above=above,
                dmg_norm=dmg_norm, d_arr=d_arr*1000,
                life_arr=np.clip(life_arr, 0.01, 999),
                se_MPa=se/1e6, sf=sf, b=b, SF=SF)


# ── plot theme ─────────────────────────────────────────────────────────────────
AX = dict(gridcolor='#1e2128', linecolor='#1e2128', zerolinecolor='#1e2128')
BASE_LAYOUT = dict(
    paper_bgcolor='#0d0f14', plot_bgcolor='#111318',
    font=dict(family='DM Mono, monospace', color='#8a8f9e', size=11),
    margin=dict(l=55, r=20, t=36, b=45),
    xaxis=AX, yaxis=AX,
    legend=dict(font=dict(family='DM Mono', size=10), bgcolor='rgba(0,0,0,0)'))

def dfig():
    f = go.Figure()
    f.update_layout(**BASE_LAYOUT)
    return f


# ── track presets ──────────────────────────────────────────────────────────────
PRESETS = {
    "Classic out-and-back": dict(
        x=[0,60,120,160,210,270,330,400,460,520,580],
        z=[40,1,22,3,18,2,14,1,10,2,5],
        desc="40m lift hill · big drop · loop valley · two camelbacks"),
    "Tight twister": dict(
        x=[0,35,70,100,140,180,220,265,310,350],
        z=[28,1,16,3,20,2,12,2,8,2],
        desc="28m hill · tighter turns · multiple airtime moments"),
    "Big air (airtime focus)": dict(
        x=[0,80,150,200,260,320,390,450,510,570,630],
        z=[50,1,12,1,10,1,9,1,8,1,4],
        desc="50m hill · long drop · repeated airtime hills"),
    "Custom": dict(
        x=[0,60,120,160,210,270,330,400,460,520,580],
        z=[40,1,22,3,18,2,14,1,10,2,5],
        desc="Edit waypoint heights manually below"),
}


# ── sidebar ────────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown("### 🎢 CoasterSim")
    st.markdown("""
    <div style="font-family:'DM Mono',monospace;font-size:0.68rem;color:#4a5060;line-height:1.6;margin-bottom:1rem;">
    Physics-based roller coaster dynamics and structural fatigue simulator.
    Adjust any parameter and all charts update instantly.
    </div>
    """, unsafe_allow_html=True)
    st.markdown("---")

    st.markdown('<div class="sidebar-section">Track preset</div>', unsafe_allow_html=True)
    pname = st.selectbox("", list(PRESETS.keys()), label_visibility="collapsed")
    preset = PRESETS[pname]
    st.caption(preset["desc"])

    if pname == "Custom":
        st.markdown('<div class="sidebar-section">Waypoint heights (metres)</div>',
                    unsafe_allow_html=True)
        st.caption("x positions are fixed. Edit z (height) for each.")
        x_pts = preset["x"]; z_pts = []
        cols = st.columns(2)
        for i, (xi, zi) in enumerate(zip(x_pts, preset["z"])):
            val = cols[i%2].number_input(f"z at x={xi}m", value=float(zi),
                min_value=0.5, max_value=80.0, step=0.5, key=f"z_{i}")
            z_pts.append(val)
    else:
        x_pts = preset["x"]; z_pts = preset["z"]

    st.markdown('<div class="sidebar-section">Physics parameters</div>',
                unsafe_allow_html=True)
    v0   = st.slider("Initial speed (m/s)", 1.0, 10.0, 3.0, 0.5,
                     help="Speed at the top of the lift hill. Real coasters: 2–5 m/s.")
    mu   = st.slider("Friction coefficient μ", 0.005, 0.08, 0.02, 0.005,
                     help="Rolling resistance. Steel wheels on steel rail: 0.01–0.03. Wooden coaster: 0.03–0.06.")
    mass = st.slider("Car + rider mass (kg)", 200, 1200, 500, 50,
                     help="Total mass of the coaster car plus riders.")

    st.markdown('<div class="sidebar-section">Structural member</div>',
                unsafe_allow_html=True)
    st.caption("Models the wheel axle — the most cyclically loaded component.")
    axle_d    = st.slider("Axle diameter (mm)", 40, 140, 80, 5,
                          help="Smaller axle → higher bending stress → shorter fatigue life. Try dragging this down to see the effect.") / 1000
    axle_span = st.slider("Axle span (mm)", 800, 2000, 1500, 50,
                          help="Distance between the two bearing supports.") / 1000

    st.markdown('<div class="sidebar-section">Display options</div>',
                unsafe_allow_html=True)
    G_limit      = st.slider("G-force safety limit", 3.0, 8.0, 5.0, 0.5,
                             help="ASTM coaster standard is typically 6g peak. Conservative design targets 4–5g.")
    show_fatigue = st.checkbox("Show fatigue analysis", value=True)

    st.markdown("---")
    st.markdown("""
    <div style="font-family:'DM Mono',monospace;font-size:0.62rem;color:#2a3040;line-height:1.7;">
    Physics: energy conservation + Euler integration<br>
    Fatigue: Miner's rule + Goodman correction<br>
    Material: AISI 4340 steel (Basquin's law)<br>
    Track: cubic spline through waypoints
    </div>
    """, unsafe_allow_html=True)


# ── compute ────────────────────────────────────────────────────────────────────
x, z = build_track(x_pts, z_pts)
s, L, theta, kappa, v_ideal, vf, G, ride_time, ds = run_physics(x, z, v0, mu, mass)
fat = run_fatigue(G, s, vf, mass, ride_time, axle_d, axle_span) if show_fatigue else None

peak_kmh = float(vf.max())*3.6
peak_G   = float(G.max()); min_G = float(G.min())
g_ok     = peak_G <= G_limit
life_str = (f"{fat['years']:.0f}" if fat['years'] < 999 else "∞") if fat else "—"
life_ok  = (fat['years'] >= 10) if fat else True


# ══════════════════════════════════════════════════════════════════════════════
#  HEADER
# ══════════════════════════════════════════════════════════════════════════════

st.markdown(f"""
<div class="top-bar">
  <h1>CoasterSim</h1>
  <span class="sub">Roller Coaster Dynamics &amp; Fatigue Simulator — {pname}</span>
</div>
<div class="about-band">
  <p>
    A physics-based simulator for roller coaster dynamics and structural fatigue analysis.
    The track is defined by height waypoints fitted with a cubic spline. Speed is computed
    via energy conservation with rolling friction integrated using Euler's method along arc length.
    G-force is derived from centripetal acceleration and track curvature at every point.
    The fatigue module models a steel wheel axle under cyclic bending load, applying
    Miner's cumulative damage rule with a Goodman mean-stress correction to predict safe operating life.
  </p>
  <div class="pill-row">
    <span class="pill hi">Level 1 — clothoid geometry</span>
    <span class="pill hi">Level 3 — fatigue analysis</span>
    <span class="pill">Euler integration</span>
    <span class="pill">S-N curve (AISI 4340)</span>
    <span class="pill">Miner's rule</span>
    <span class="pill">Goodman correction</span>
    <span class="pill">Basquin's law</span>
    <span class="pill">Mechanics of Materials</span>
  </div>
</div>
""", unsafe_allow_html=True)


# ── stat cards ─────────────────────────────────────────────────────────────────
st.markdown(f"""
<div class="stat-grid">
  <div class="stat-card">
    <div class="label">Track length</div>
    <div class="value">{L:.0f}<span class="unit">m</span></div>
  </div>
  <div class="stat-card">
    <div class="label">Peak speed</div>
    <div class="value">{peak_kmh:.0f}<span class="unit">km/h</span></div>
  </div>
  <div class="stat-card {'ok' if g_ok else 'warn'}">
    <div class="label">Max G-force {'✓' if g_ok else '⚠'}</div>
    <div class="value">{peak_G:.2f}<span class="unit">g</span></div>
  </div>
  <div class="stat-card {'ok' if life_ok else 'warn'}">
    <div class="label">Safe life (SF=4)</div>
    <div class="value">{life_str}<span class="unit">yr</span></div>
  </div>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  HOW TO USE  (shown once, collapsible)
# ══════════════════════════════════════════════════════════════════════════════

with st.expander("📖  How to use this simulator", expanded=False):
    st.markdown("""
    <div class="how-grid">
      <div class="how-card">
        <div class="num">01 — Pick a track</div>
        <div class="htitle">Choose a preset</div>
        <div class="hdesc">Select Classic, Tight Twister, or Big Air from the sidebar dropdown.
        Each preset has a different lift hill height, drop profile, and camelback layout.
        Or choose Custom to edit individual waypoint heights.</div>
      </div>
      <div class="how-card">
        <div class="num">02 — Tune physics</div>
        <div class="htitle">Adjust the sliders</div>
        <div class="hdesc">Change friction (μ), initial speed (v₀), and total mass.
        All plots update instantly. Higher friction = more energy loss = lower final speed.
        Lower mass = lower G-forces but same speed profile.</div>
      </div>
      <div class="how-card">
        <div class="num">03 — Read the plots</div>
        <div class="htitle">Interpret results</div>
        <div class="hdesc">Track profile: colored by speed (blue=slow, red=fast).
        G-force: red zone = danger, blue zone = airtime (negative G, riders float out of seat).
        Stat cards turn green (safe) or red (exceeds limit).</div>
      </div>
      <div class="how-card">
        <div class="num">04 — Fatigue analysis</div>
        <div class="htitle">Explore structural life</div>
        <div class="hdesc">Drag the axle diameter slider down from 80mm.
        Watch the S-N diagram — red dots appear above the endurance limit.
        The sensitivity chart shows exactly what diameter gives 20+ years of safe life.</div>
      </div>
      <div class="how-card">
        <div class="num">05 — Maintenance map</div>
        <div class="htitle">Find critical zones</div>
        <div class="hdesc">The hot-colored maintenance map shows which track sections
        accumulate fatigue damage fastest. Hotter = inspect more frequently.
        Bottom of drops and loop entries are always the hottest zones.</div>
      </div>
      <div class="how-card">
        <div class="num">06 — Design iteration</div>
        <div class="htitle">Engineer a safer ride</div>
        <div class="hdesc">If max G exceeds your safety limit (stat card turns red),
        try increasing the lift hill height gradually, or reducing the drop steepness
        by raising the valley waypoints. Find the design that maximises thrill within limits.</div>
      </div>
    </div>
    """, unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 1: TRACK PROFILE
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-label">Section 1 — Track profile</div>',
            unsafe_allow_html=True)

st.markdown("""
<div class="info-box">
  <div class="title">What you're looking at</div>
  <p>The track shape in 2D (horizontal distance vs height), with each point
  colored by the car's speed at that location. Blue = slow (near the lift hill crest),
  yellow/red = fast (bottom of drops). The cubic spline ensures smooth transitions
  between your waypoints — the same mathematical approach used in CAD tools for track design.</p>
</div>
""", unsafe_allow_html=True)

fig1 = dfig()
fig1.add_shape(type='rect', x0=float(x.min())-5, x1=float(x.max())+5,
               y0=-2, y1=0.55, fillcolor='#161a14', line=dict(width=0))
fig1.add_trace(go.Scatter(x=x, y=z, mode='markers',
    marker=dict(color=vf*3.6, colorscale='Turbo', size=3,
                colorbar=dict(title='Speed (km/h)', thickness=12,
                              tickfont=dict(family='DM Mono', size=10))),
    name='Track',
    hovertemplate='x: %{x:.0f}m  |  z: %{y:.1f}m  |  speed: %{marker.color:.0f} km/h<extra></extra>'))
fig1.add_trace(go.Scatter(x=[x[0]], y=[z[0]], mode='markers',
    marker=dict(color='#4ade80', size=12, symbol='circle'), name='Start (lift hill crest)'))
fig1.add_trace(go.Scatter(x=[x[-1]], y=[z[-1]], mode='markers',
    marker=dict(color='#ff6b4a', size=12, symbol='square'), name='End (brake run)'))
fig1.update_layout(height=300,
    xaxis=dict(**AX, title='Horizontal position (m)'),
    yaxis=dict(**AX, title='Height above ground (m)', range=[-1.5, float(z.max())*1.12]))
st.plotly_chart(fig1, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 2: SPEED + G-FORCE
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-label">Section 2 — Speed &amp; G-force profiles</div>',
            unsafe_allow_html=True)

c1, c2 = st.columns(2)

with c1:
    st.markdown("""
    <div class="info-box">
      <div class="title">Speed profile</div>
      <p>Speed at every point along the track arc length. The dashed gray line is the
      frictionless ideal (pure energy conservation). The solid blue line includes rolling
      friction — the gap between them is energy lost to heat. Speed peaks at the lowest
      point on the track (maximum potential energy converted to kinetic).</p>
    </div>
    """, unsafe_allow_html=True)
    fig2 = dfig()
    fig2.add_trace(go.Scatter(x=s, y=v_ideal*3.6, mode='lines',
        line=dict(color='#2a3545', width=1.5, dash='dot'), name='Frictionless (ideal)'))
    fig2.add_trace(go.Scatter(x=s, y=vf*3.6, mode='lines',
        line=dict(color='#60a5fa', width=2.5),
        fill='tozeroy', fillcolor='rgba(96,165,250,0.07)', name='With friction (realistic)',
        hovertemplate='s: %{x:.0f}m  |  v: %{y:.0f} km/h<extra></extra>'))
    fig2.update_layout(height=270,
        xaxis=dict(**AX, title='Arc length s (m)'),
        yaxis=dict(**AX, title='Speed (km/h)'))
    st.plotly_chart(fig2, use_container_width=True)

with c2:
    st.markdown("""
    <div class="info-box">
      <div class="title">G-force profile</div>
      <p>Vertical G-force experienced by the rider at every point. 1g = normal gravity (standing still).
      The red band above the limit is the danger zone (structural / physiological limit).
      The blue band below −1g is the airtime zone — riders feel weightless and float out of their seats.
      G = v²κ/g + cos(θ), where κ is track curvature and θ is slope angle.</p>
    </div>
    """, unsafe_allow_html=True)
    fig3 = dfig()
    fig3.add_hrect(y0=G_limit, y1=float(G.max())+0.5,
        fillcolor='rgba(255,107,74,0.07)', line_width=0)
    fig3.add_hrect(y0=float(G.min())-0.5, y1=-1.0,
        fillcolor='rgba(96,165,250,0.07)', line_width=0)
    fig3.add_trace(go.Scatter(x=s, y=G, mode='lines',
        line=dict(color='#e8e6e0', width=2.5), name='G-force',
        hovertemplate='s: %{x:.0f}m  |  G: %{y:.2f}g<extra></extra>'))
    fig3.add_hline(y=1.0, line=dict(color='#2a3545', dash='dot', width=1),
        annotation_text='1g (normal gravity)',
        annotation_font=dict(family='DM Mono', size=9, color='#4a5060'),
        annotation_position='top right')
    fig3.add_hline(y=G_limit, line=dict(color='#ff6b4a', dash='dash', width=1),
        annotation_text=f'{G_limit:.0f}g safety limit',
        annotation_font=dict(family='DM Mono', size=10, color='#ff6b4a'),
        annotation_position='top left')
    fig3.add_hline(y=-1.0, line=dict(color='#60a5fa', dash='dash', width=1),
        annotation_text='airtime threshold',
        annotation_font=dict(family='DM Mono', size=10, color='#60a5fa'),
        annotation_position='bottom left')
    fig3.update_layout(height=270,
        xaxis=dict(**AX, title='Arc length s (m)'),
        yaxis=dict(**AX, title='G-force (g)'))
    st.plotly_chart(fig3, use_container_width=True)


# ── key equations ──────────────────────────────────────────────────────────────
with st.expander("🔢  Key equations used in the physics model", expanded=False):
    col_eq1, col_eq2 = st.columns(2)
    with col_eq1:
        st.markdown("**Speed from energy conservation (frictionless)**")
        st.markdown('<div class="formula-block">v(s) = √[ v₀² + 2g(z₀ − z(s)) ]</div>',
                    unsafe_allow_html=True)
        st.markdown("**Speed with friction (Euler integration along arc length)**")
        st.markdown('<div class="formula-block">dv/ds = [−g·sin(θ) − μg·|cos(θ)|] / v</div>',
                    unsafe_allow_html=True)
        st.markdown("where θ is the slope angle at each point and μ is the friction coefficient.")
    with col_eq2:
        st.markdown("**Vertical G-force**")
        st.markdown('<div class="formula-block">G(s) = v²·κ(s)/g + cos(θ(s))</div>',
                    unsafe_allow_html=True)
        st.markdown("where κ = curvature = 1/R (radius of curvature).")
        st.markdown("**Curvature from the parametric track curve**")
        st.markdown('<div class="formula-block">κ = |x\'z\" − z\'x\"| / (x\'² + z\'²)^(3/2)</div>',
                    unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 3: FATIGUE ANALYSIS
# ══════════════════════════════════════════════════════════════════════════════

if fat:
    st.markdown('<div class="section-label">Section 3 — Structural fatigue analysis</div>',
                unsafe_allow_html=True)

    st.markdown("""
    <div class="info-box">
      <div class="title">What this section models</div>
      <p>Every time the coaster runs, the wheel axle experiences a cyclic bending load
      driven by the G-force profile. Over thousands of rides, this causes fatigue damage
      even at stresses well below the material's yield strength.
      This section extracts stress cycles from the G-force signal using peak-valley counting,
      applies the Goodman correction for mean stress, and uses Miner's cumulative damage rule
      (D = Σ nᵢ/Nᵢ) to predict safe operating life. The S-N curve is Basquin's law for
      AISI 4340 steel — the same data you'd find in a Shigley's or Juvinall textbook.</p>
    </div>
    """, unsafe_allow_html=True)

    ca, cb, cc = st.columns(3)
    with ca:
        above_end = fat['sigma_MPa'].max() > fat['se_MPa']
        st.metric("Max axle bending stress",
                  f"{fat['sigma_MPa'].max():.0f} MPa",
                  delta=f"{'ABOVE' if above_end else 'below'} endurance ({fat['se_MPa']:.0f} MPa)",
                  delta_color="inverse" if above_end else "off")
    with cb:
        d_label = f"{fat['D']:.2e}" if fat['D'] > 0 else "< 1×10⁻¹⁵"
        st.metric("Miner damage per ride", d_label,
                  help="D = Σ(nᵢ/Nᵢ). Failure predicted when cumulative D ≥ 1.")
    with cc:
        rs = fat['rides_safe']
        rs_str = f"{rs:.2e}" if rs < 999e6 else "∞"
        st.metric("Safe rides (safety factor 4)",
                  rs_str,
                  delta=f"{fat['rpd']:.0f} rides/day estimated",
                  delta_color="off")

    c3, c4 = st.columns(2)

    with c3:
        st.markdown("""
        <div class="info-box">
          <div class="title">S-N (Wöhler) diagram</div>
          <p>The blue line is the S-N curve for AISI 4340 steel (Basquin's law:
          σₐ = σ_f′ · (2Nf)^b, where σ_f′ = 1655 MPa, b = −0.076).
          Each dot is a stress cycle extracted from one ride.
          Red dots above the endurance limit (650 MPa) cause fatigue damage.
          Green dots below it cause no damage — infinite life at that amplitude.</p>
        </div>
        """, unsafe_allow_html=True)
        N_plot = np.logspace(3, 10, 400)
        with np.errstate(divide='ignore', invalid='ignore'):
            sn = np.clip(fat['sf']*(2*N_plot)**fat['b']/1e6, fat['se_MPa'], None)
        fig5 = dfig()
        fig5.add_trace(go.Scatter(x=N_plot, y=sn, mode='lines',
            line=dict(color='#60a5fa', width=2), name='S-N curve (AISI 4340)'))
        fig5.add_hline(y=fat['se_MPa'],
            line=dict(color='#4ade80', dash='dash', width=1),
            annotation_text='Endurance limit (650 MPa)',
            annotation_font=dict(family='DM Mono', size=10, color='#4ade80'),
            annotation_position='bottom right')
        Nf_p = np.where(fat['N_f'] == np.inf, 2e10, fat['N_f'])
        ab = fat['above']
        if ab.any():
            fig5.add_trace(go.Scatter(x=Nf_p[ab], y=fat['sa_eff_MPa'][ab],
                mode='markers', marker=dict(color='#ff6b4a', size=9, symbol='circle'),
                name='Damaging cycles',
                hovertemplate='Nf: %{x:.2e}<br>σ_a: %{y:.0f} MPa<extra></extra>'))
        if (~ab).any():
            fig5.add_trace(go.Scatter(x=Nf_p[~ab], y=fat['sa_eff_MPa'][~ab],
                mode='markers', marker=dict(color='#4ade80', size=7, symbol='circle-open'),
                name='Safe cycles (below endurance)'))
        fig5.update_layout(height=300,
            xaxis=dict(**AX, type='log', title='Cycles to failure Nf'),
            yaxis=dict(**AX, title='Stress amplitude σ_a (MPa)'))
        st.plotly_chart(fig5, use_container_width=True)

    with c4:
        st.markdown("""
        <div class="info-box">
          <div class="title">Axle diameter sensitivity</div>
          <p>Bending stress scales as 1/r³ — so small changes in axle diameter
          have a huge effect on fatigue life. This chart shows the safe life
          across the full range of practical axle sizes. Drag the axle diameter
          slider in the sidebar and watch the red marker move along the curve.
          The green line marks the 20-year design target.</p>
        </div>
        """, unsafe_allow_html=True)
        fig7 = dfig()
        fig7.add_hrect(y0=20, y1=float(max(fat['life_arr']))*1.05,
            fillcolor='rgba(74,222,128,0.04)', line_width=0)
        fig7.add_trace(go.Scatter(
            x=fat['d_arr'], y=fat['life_arr'], mode='lines',
            line=dict(color='#a78bfa', width=2.5),
            fill='tozeroy', fillcolor='rgba(167,139,250,0.06)',
            name='Safe life',
            hovertemplate='Ø %{x:.0f}mm → %{y:.1f} yr safe life<extra></extra>'))
        fig7.add_vline(x=axle_d*1000,
            line=dict(color='#ff6b4a', dash='dash', width=1.5),
            annotation_text=f'Current: {axle_d*1000:.0f}mm',
            annotation_font=dict(family='DM Mono', size=10, color='#ff6b4a'),
            annotation_position='top right')
        fig7.add_hline(y=20,
            line=dict(color='#4ade80', dash='dot', width=1),
            annotation_text='20-year target',
            annotation_font=dict(family='DM Mono', size=10, color='#4ade80'),
            annotation_position='top left')
        fig7.update_layout(height=300,
            xaxis=dict(**AX, title='Axle diameter (mm)'),
            yaxis=dict(**AX, type='log', title='Safe operating life (years)'))
        st.plotly_chart(fig7, use_container_width=True)

    # fatigue equations
    with st.expander("🔢  Key equations used in the fatigue model", expanded=False):
        col_fe1, col_fe2 = st.columns(2)
        with col_fe1:
            st.markdown("**Bending stress on axle outer fibre**")
            st.markdown('<div class="formula-block">σ = M·c / I = F_N·(L/4)·r / (π·r⁴/4)</div>',
                        unsafe_allow_html=True)
            st.markdown("where F_N = m·g·G(s), r = axle radius, L = axle span.")
            st.markdown("**Basquin's law (S-N curve)**")
            st.markdown('<div class="formula-block">σₐ = σ_f′ · (2Nf)^b  →  Nf = ½·(σₐ/σ_f′)^(1/b)</div>',
                        unsafe_allow_html=True)
            st.markdown("σ_f′ = 1655 MPa, b = −0.076 (AISI 4340 steel)")
        with col_fe2:
            st.markdown("**Goodman mean stress correction**")
            st.markdown('<div class="formula-block">σₐ_eff = σₐ / (1 − σ_m / σ_u)</div>',
                        unsafe_allow_html=True)
            st.markdown("Accounts for tensile mean stress accelerating fatigue. σ_u = 1379 MPa.")
            st.markdown("**Miner's rule (cumulative damage)**")
            st.markdown('<div class="formula-block">D = Σ (nᵢ / Nf_i)  →  failure when D ≥ 1</div>',
                        unsafe_allow_html=True)
            st.markdown("Safety factor of 4 applied: safe life = (1/D) / SF rides.")

    # maintenance map
    st.markdown('<div class="section-label">Maintenance priority map — hotter = inspect more frequently</div>',
                unsafe_allow_html=True)
    st.markdown("""
    <div class="info-box">
      <div class="title">How to read this map</div>
      <p>Each point on the track is colored by its local damage rate — how quickly
      fatigue damage accumulates at that section. Because the S-N curve is steep
      (stress exponent ~13 for steel), even a small increase in local stress
      causes a disproportionate increase in damage rate. The hottest zones are
      always the bottom of drops and loop entries — exactly where G-force peaks.
      In real coaster maintenance programs, these zones receive the highest
      inspection frequency and are the first candidates for component replacement.</p>
    </div>
    """, unsafe_allow_html=True)
    fig8 = dfig()
    fig8.add_shape(type='rect', x0=float(x.min())-5, x1=float(x.max())+5,
                   y0=-2, y1=0.55, fillcolor='#161a14', line=dict(width=0))
    fig8.add_trace(go.Scatter(x=x, y=z, mode='markers',
        marker=dict(color=fat['dmg_norm'], colorscale='Hot', size=4,
                    colorbar=dict(title='Damage rate\n(normalized)', thickness=12,
                                  tickfont=dict(family='DM Mono', size=10))),
        hovertemplate='x: %{x:.0f}m  |  z: %{y:.1f}m<extra></extra>',
        name='Damage rate'))
    fig8.update_layout(height=260,
        xaxis=dict(**AX, title='Horizontal position (m)'),
        yaxis=dict(**AX, title='Height (m)'))
    st.plotly_chart(fig8, use_container_width=True)


# ══════════════════════════════════════════════════════════════════════════════
#  SECTION 4: SUMMARY TABLE
# ══════════════════════════════════════════════════════════════════════════════

st.markdown('<div class="section-label">Section 4 — Full ride summary</div>',
            unsafe_allow_html=True)

cs1, cs2 = st.columns(2)
energy_loss = (1 - (vf[-1]/max(float(v_ideal[-1]), 0.01))**2) * 100
with cs1:
    st.markdown("**Dynamics**")
    st.markdown(f"""
| Parameter | Value |
|---|---|
| Track length | {L:.0f} m |
| Lift hill height | {z[0]:.1f} m ({z[0]*3.281:.0f} ft) |
| Ride time | {ride_time:.1f} s |
| Peak speed | {peak_kmh:.0f} km/h ({peak_kmh/1.609:.0f} mph) |
| Max G-force | {peak_G:.2f} g |
| Min G-force | {min_G:.2f} g |
| Airtime zones | {'Yes — riders float out of seat' if min_G < -1 else 'None (min G > −1g)'} |
| Friction energy loss | {energy_loss:.1f}% |
""")

with cs2:
    if fat:
        st.markdown("**Structural fatigue (wheel axle)**")
        r = axle_d/2; I = np.pi*r**4/4
        st.markdown(f"""
| Parameter | Value |
|---|---|
| Axle diameter | {axle_d*1000:.0f} mm |
| Axle span | {axle_span*1000:.0f} mm |
| Second moment I | {I*1e8:.3f} × 10⁻⁸ m⁴ |
| Max bending stress | {fat['sigma_MPa'].max():.0f} MPa |
| Endurance limit | {fat['se_MPa']:.0f} MPa |
| Stress vs endurance | {'⚠ ABOVE — fatigue damage accumulates' if fat['sigma_MPa'].max() > fat['se_MPa'] else '✓ Below — infinite life at this amplitude'} |
| Miner damage / ride | {fat['D']:.2e} |
| Safe rides (SF=4) | {fat['rides_safe']:.2e} |
| Rides per day | {fat['rpd']:.0f} |
| Safe operating life | {life_str} yr |
""")
    else:
        st.info("Enable 'Show fatigue analysis' in the sidebar to see structural results.")


# ── footer ─────────────────────────────────────────────────────────────────────
st.markdown("""
<div style="margin-top:3rem;padding-top:1rem;border-top:1px solid #1e2128;
     font-family:'DM Mono',monospace;font-size:0.62rem;color:#2a3040;
     display:flex;justify-content:space-between;flex-wrap:wrap;gap:8px;">
  <span>CoasterSim — Roller Coaster Dynamics &amp; Fatigue Simulator</span>
  <span>Cubic spline track · Euler friction integration · Miner's rule · Goodman · AISI 4340 Basquin S-N</span>
</div>
""", unsafe_allow_html=True)
