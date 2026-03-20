"""
app.py — EcoNudge Pro
=============================================================
 Combined: ML-Based EcoPersona Analysis  +  Behavioral Daily
 Tracker  +  Real-Time Eco Nudges  +  Streak & Gamification
=============================================================
Run:  streamlit run app.py
"""

# ── Path fix (ensures local modules are always found) ──────────────────────
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import streamlit as st
import pandas as pd
import numpy as np
import plotly.graph_objects as go
from datetime import datetime, timedelta

from model import load_and_train, predict_impact, get_feature_importance
from utils import (estimate_co2, calculate_score, score_breakdown,
                   assign_persona, generate_nudges, future_projection)
from game import (calculate_points, get_level, evaluate_badges,
                  render_streak, render_badges)

# ══════════════════════════════════════════════════════════════════════════
# PAGE CONFIG
# ══════════════════════════════════════════════════════════════════════════
st.set_page_config(page_title="EcoNudge Pro", page_icon="🌍",
                   layout="wide", initial_sidebar_state="expanded")

# ══════════════════════════════════════════════════════════════════════════
# GLOBAL CSS  — dark "startup" aesthetic
# ══════════════════════════════════════════════════════════════════════════
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@400;600;700&family=Syne:wght@700;800&display=swap');

html,body,[class*="css"]       { font-family:'Space Grotesk',sans-serif; }
.stApp                          { background:#0a0f0a; color:#f0fdf0; }
section[data-testid="stSidebar"]{ background:#0d130d; border-right:1px solid rgba(74,222,128,0.15); }

/* ── Metric cards ── */
[data-testid="metric-container"]{background:#0f1a0f;border:1px solid rgba(74,222,128,0.15);border-radius:14px;padding:1rem}
[data-testid="metric-container"] label{color:#4ade80!important;font-size:0.7rem!important;letter-spacing:2px;text-transform:uppercase}
[data-testid="metric-container"] [data-testid="stMetricValue"]{color:#f0fdf0!important;font-family:'Syne',sans-serif;font-size:2rem!important}
[data-testid="metric-container"] [data-testid="stMetricDelta"]{font-size:0.75rem!important}

/* ── Buttons ── */
.stButton>button{background:#4ade80!important;color:#0a0f0a!important;font-family:'Syne',sans-serif!important;font-weight:800!important;border:none!important;border-radius:10px!important;padding:0.7rem 2rem!important;font-size:0.95rem!important;transition:all 0.2s!important}
.stButton>button:hover{background:#22c55e!important;transform:translateY(-2px)}

/* ── Progress bar ── */
.stProgress>div>div{background:#4ade80!important}
.stProgress{border-radius:8px;overflow:hidden}

/* ── Inputs ── */
.stSelectbox>div>div{background:#111811!important;border:1px solid rgba(74,222,128,0.2)!important;color:#f0fdf0!important}
.stSlider>div>div>div{color:#4ade80!important}
hr{border-color:rgba(74,222,128,0.15)!important}
.streamlit-expanderHeader{background:#0f1a0f!important;color:#4ade80!important}

/* ── Section labels ── */
.sec-title{font-family:'Syne',sans-serif;font-size:1.25rem;font-weight:800;color:#f0fdf0;margin-bottom:0.2rem}
.sec-pill{display:inline-block;background:rgba(74,222,128,0.1);color:#4ade80;font-size:0.62rem;letter-spacing:2px;text-transform:uppercase;padding:3px 10px;border-radius:4px;font-weight:600;margin-bottom:0.9rem}

/* ── Cards ── */
.eco-card{background:#0f1a0f;border:1px solid rgba(74,222,128,0.15);border-radius:14px;padding:1.25rem;margin-bottom:0.75rem}
.eco-card:hover{border-color:rgba(74,222,128,0.35)}

/* ── Nudge card ── */
.nudge-card{background:#0f1a0f;border:1px solid rgba(74,222,128,0.15);border-radius:14px;padding:1.25rem;margin-bottom:0.75rem;transition:border-color 0.2s}
.nudge-card:hover{border-color:rgba(74,222,128,0.45)}
.nudge-num{display:inline-flex;align-items:center;justify-content:center;width:26px;height:26px;background:#4ade80;color:#0a0f0a;border-radius:50%;font-size:0.75rem;font-weight:800;margin-bottom:0.5rem}
.nudge-title{font-size:0.95rem;font-weight:700;color:#f0fdf0}
.nudge-detail{font-size:0.8rem;color:#86efac;line-height:1.6;margin-top:0.35rem}
.nudge-saving{font-size:0.72rem;color:#4ade80;font-weight:600;margin-top:0.5rem}

/* ── Persona card ── */
.persona-card{background:#0f1a0f;border:1px solid rgba(74,222,128,0.2);border-radius:16px;padding:1.5rem;text-align:center}
.persona-name{font-family:'Syne',sans-serif;font-size:1.5rem;font-weight:800;margin-top:0.5rem}
.persona-desc{font-size:0.82rem;color:#86efac;line-height:1.7;margin-top:0.5rem}
.persona-badge{display:inline-block;margin-top:0.75rem;padding:4px 14px;border-radius:50px;font-size:0.75rem;font-weight:700;background:rgba(74,222,128,0.1);color:#4ade80}

/* ── Live nudge alert ── */
.live-nudge{background:linear-gradient(135deg,#1a2a0a,#0f1a0f);border:2px solid #4ade80;border-radius:14px;padding:1.25rem;margin-bottom:0.75rem;animation:glowPulse 2s infinite}
@keyframes glowPulse{0%{box-shadow:0 0 0 0 rgba(74,222,128,0.4)}50%{box-shadow:0 0 0 10px rgba(74,222,128,0)}100%{box-shadow:0 0 0 0 rgba(74,222,128,0)}}

/* ── Sim events ── */
.sim-done{display:flex;align-items:center;gap:10px;padding:9px 14px;border-radius:10px;background:rgba(74,222,128,0.08);border:1px solid rgba(74,222,128,0.2);margin-bottom:6px;font-size:0.87rem;color:#4ade80}
.sim-active{display:flex;align-items:center;gap:10px;padding:9px 14px;border-radius:10px;background:rgba(74,222,128,0.15);border:2px solid #4ade80;margin-bottom:6px;font-size:0.87rem;font-weight:700;color:#f0fdf0}
.sim-pending{display:flex;align-items:center;gap:10px;padding:9px 14px;border-radius:10px;background:rgba(255,255,255,0.02);border:1px solid rgba(255,255,255,0.06);margin-bottom:6px;font-size:0.87rem;color:#4b5563}

/* ── Scale strip ── */
.scale-strip{background:linear-gradient(90deg,rgba(74,222,128,0.05),rgba(74,222,128,0.12),rgba(74,222,128,0.05));border:1px solid rgba(74,222,128,0.2);border-radius:10px;padding:10px 18px;text-align:center;font-size:0.9rem;font-weight:600;color:#4ade80;margin:10px 0}

/* ── Tabs ── */
.stTabs [data-baseweb="tab-list"]{background:#0f1a0f;border-radius:10px;padding:4px}
.stTabs [data-baseweb="tab"]{color:#86efac!important;font-weight:600}
.stTabs [aria-selected="true"]{background:rgba(74,222,128,0.15)!important;border-radius:8px;color:#4ade80!important}
</style>
""", unsafe_allow_html=True)

# ══════════════════════════════════════════════════════════════════════════
# BEHAVIORAL DATA  (action types + CO₂ for daily tracker)
# ══════════════════════════════════════════════════════════════════════════
ACTION_CO2 = {
    "car": 120, "bus": 50, "walking": 0, "cycling": 0,
    "food_delivery": 300, "home_cooking": 50, "train": 30,
    "rideshare": 110, "electric_car": 40, "meal_kit": 150,
}
ACTION_LABELS = {
    "car": "🚗 Drove Car", "bus": "🚌 Took Bus", "walking": "🚶 Walked",
    "cycling": "🚲 Cycled", "food_delivery": "🍕 Food Delivery",
    "home_cooking": "🍳 Cooked at Home", "train": "🚆 Took Train",
    "rideshare": "🚖 Rideshare", "electric_car": "⚡ Electric Car",
    "meal_kit": "📦 Meal Kit",
}
BEHAVIOR_NUDGES = {
    "food_delivery": {"msg": "You usually order food now → why not cook tonight? 🍳", "saving": 250, "tip": "Cooking at home saves ~250g CO₂ per meal!"},
    "car":           {"msg": "You usually drive → the bus covers the same route! 🚌",  "saving": 70,  "tip": "Taking the bus saves ~70g CO₂ per trip."},
    "rideshare":     {"msg": "Rideshare again? Bus or cycling would be far greener 🚲","saving": 60,  "tip": "Switching to bus saves ~60g CO₂ every ride."},
    "meal_kit":      {"msg": "Meal kit incoming? Try a simple home recipe instead 🥗", "saving": 100, "tip": "Home ingredients cut packaging CO₂ by ~100g."},
    "walking":       {"msg": "Great habit — you're walking again! Keep it up 🚶",      "saving": 0,   "tip": "Walking = zero emissions. You're already winning!"},
    "cycling":       {"msg": "Cycling again — you're on a streak! 🚲🔥",              "saving": 0,   "tip": "Cycling saves ~110g CO₂ vs. driving."},
    "bus":           {"msg": "Bus today — could you cycle part of the way? 🚲",        "saving": 50,  "tip": "Cycling instead of bus saves ~50g CO₂."},
    "home_cooking":  {"msg": "Cooking at home again — your footprint thanks you! 🌱",  "saving": 0,   "tip": "Home cooking is 6× greener than delivery."},
}

# ══════════════════════════════════════════════════════════════════════════
# CACHE  ML MODEL
# ══════════════════════════════════════════════════════════════════════════
@st.cache_resource
def get_model():
    return load_and_train("data.csv")

# ══════════════════════════════════════════════════════════════════════════
# BEHAVIORAL HELPERS
# ══════════════════════════════════════════════════════════════════════════
def detect_patterns(df, window=30):
    if df.empty: return []
    patterns = []
    for action in df["action"].unique():
        sub   = df[df["action"] == action].copy()
        if len(sub) < 2: continue
        times   = (sub["hour"] * 60 + sub["minute"]).values
        visited = [False] * len(times)
        for i, t in enumerate(times):
            if visited[i]: continue
            cluster = [j for j, tt in enumerate(times) if abs(tt - t) <= window and not visited[j]]
            for j in cluster: visited[j] = True
            if len(cluster) >= 2:
                avg  = int(sum(times[j] for j in cluster) / len(cluster))
                h, m = avg // 60, avg % 60
                ampm = "AM" if h < 12 else "PM"
                dh   = (h % 12) or 12
                desc_map = {
                    "food_delivery": "Late-night food ordering pattern",
                    "car":           "Daily car commute pattern",
                    "bus":           "Regular bus usage",
                    "walking":       "Morning walk routine",
                    "cycling":       "Cycling commute routine",
                    "home_cooking":  "Home cooking habit",
                    "rideshare":     "Frequent rideshare usage",
                }
                patterns.append({
                    "action":      action,
                    "label":       ACTION_LABELS[action],
                    "avg_min":     avg,
                    "time_str":    f"{dh}:{m:02d} {ampm}",
                    "occurrences": len(cluster),
                    "confidence":  min(0.95, 0.5 + len(cluster) * 0.1),
                    "description": f"{desc_map.get(action, action + ' habit')} ({len(cluster)} days)",
                })
    patterns.sort(key=lambda x: -x["confidence"])
    return patterns

def no_del_streak(df):
    if df.empty: return 0
    streak = 0
    for d in sorted(df["date"].unique(), reverse=True):
        acts = df[df["date"] == d]["action"].tolist()
        if "food_delivery" not in acts and "meal_kit" not in acts: streak += 1
        else: break
    return streak

def make_sim_timeline(patterns):
    tl = []
    for p in patterns:
        n = BEHAVIOR_NUDGES.get(p["action"], {"msg": "Eco choice ahead!", "saving": 0, "tip": ""})
        tl.append({"time_min": p["avg_min"], "time_str": p["time_str"],
                   "action": p["action"], "label": p["label"],
                   "nudge": n["msg"], "saving": n["saving"], "status": "pending"})
    return sorted(tl, key=lambda x: x["time_min"])

def gen_sample_behavior(transport_key, food_key, days=7):
    """Auto-generate 7-day behavior log from lifestyle inputs."""
    transport_action = {
        "bicycle": "cycling", "electric": "electric_car", "public": "bus",
        "car": "car", "flight": "car",
    }.get(transport_key, "car")
    food_action = {
        "vegan": "home_cooking", "vegetarian": "home_cooking",
        "pescatarian": "home_cooking", "omnivore": "food_delivery",
        "meat_heavy": "food_delivery",
    }.get(food_key, "food_delivery")

    rows = []
    base = datetime.now() - timedelta(days=days)
    habits = [
        (8, 0,  transport_action, 5),
        (12, 30, food_action,     4),
        (18, 0,  transport_action, 5),
        (20, 0,  food_action,     5),
    ]
    for day_i in range(days):
        cur = base + timedelta(days=day_i)
        for (h, m, action, freq) in habits:
            if np.random.random() < freq / 7.0:
                j   = np.random.randint(-15, 16)
                tot = max(0, min(1439, h * 60 + m + j))
                at  = cur.replace(hour=tot // 60, minute=tot % 60, second=0, microsecond=0)
                co2 = ACTION_CO2[action]
                rows.append({"timestamp": at, "date": at.date(), "hour": at.hour,
                             "minute": at.minute, "action": action,
                             "label": ACTION_LABELS[action], "co2_grams": co2,
                             "is_eco": co2 < 60})
    return pd.DataFrame(rows).sort_values("timestamp").reset_index(drop=True)

# ══════════════════════════════════════════════════════════════════════════
# SESSION STATE
# ══════════════════════════════════════════════════════════════════════════
for k, v in {
    "analyzed": False, "transport": "car", "food": "omnivore",
    "shopping": "moderate", "electricity": 300, "distance": 200,
    "accepted_nudges": 0, "ignored_nudges": 0, "saved_g": 0.0,
    "nudge_result": None, "sim_step": 0, "sim_events": [],
    "sim_done": False, "beh_df": None, "beh_patterns": None,
    "last_inputs": None,
}.items():
    if k not in st.session_state:
        st.session_state[k] = v

# ══════════════════════════════════════════════════════════════════════════
# HEADER
# ══════════════════════════════════════════════════════════════════════════
hc1, hc2 = st.columns([3, 1])
with hc1:
    st.markdown(
        "<h1 style='font-family:Syne,sans-serif;font-size:2rem;margin:0;color:#f0fdf0'>"
        "<span style='color:#4ade80'>EcoNudge</span> Pro</h1>"
        "<p style='color:#86efac;font-size:0.82rem;margin:0'>"
        "ML-Powered Climate Analysis · Behavioral Tracking · Real-Time Nudges</p>",
        unsafe_allow_html=True,
    )
with hc2:
    if st.session_state["analyzed"]:
        from utils import calculate_score as cs
        sc = cs(st.session_state["transport"], st.session_state["food"],
                st.session_state["shopping"], st.session_state["electricity"],
                st.session_state["distance"])
        col = "#4ade80" if sc >= 72 else "#f59e0b" if sc >= 45 else "#ef4444"
        st.markdown(f"""
        <div style="background:#0f1a0f;border:2px solid {col}40;border-radius:14px;
                    padding:12px 16px;text-align:center;margin-top:4px">
          <div style="font-size:2rem;font-weight:800;color:{col};font-family:'Syne',sans-serif">{sc}</div>
          <div style="font-size:0.62rem;text-transform:uppercase;letter-spacing:2px;color:#4ade80">Eco Score</div>
        </div>""", unsafe_allow_html=True)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════
# SIDEBAR  — lifestyle inputs
# ══════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.markdown("<div style='font-family:Syne,sans-serif;font-size:1.2rem;color:#4ade80;font-weight:800;margin-bottom:0.25rem'>Configure Lifestyle</div>", unsafe_allow_html=True)
    st.caption("Adjust your daily habits, then click Analyze.")
    st.markdown("---")

    st.markdown("**🚗 Transport**")
    transport = st.selectbox("Primary transport mode",
        ["bicycle","electric","public","car","flight"], index=3,
        format_func=lambda x: {"bicycle":"🚲 Bicycle / Walking","electric":"⚡ Electric Vehicle",
            "public":"🚌 Public Transit","car":"🚗 Petrol/Diesel Car","flight":"✈️ Frequent Flights"}[x],
        key="sb_transport")
    distance = st.slider("Weekly travel distance (km)", 10, 1000, 200, step=10, key="sb_dist")

    st.markdown("---")
    st.markdown("**🍽️ Diet & Food Habits**")
    food = st.selectbox("Food habits",
        ["vegan","vegetarian","pescatarian","omnivore","meat_heavy"], index=3,
        format_func=lambda x: {"vegan":"🥦 Vegan","vegetarian":"🥗 Vegetarian",
            "pescatarian":"🐟 Pescatarian","omnivore":"🍽️ Omnivore","meat_heavy":"🥩 Meat-heavy"}[x],
        key="sb_food")

    st.markdown("---")
    st.markdown("**🛍️ Shopping**")
    shopping = st.selectbox("Shopping frequency",
        ["minimal","moderate","frequent","heavy"], index=1,
        format_func=lambda x: {"minimal":"📦 Minimal","moderate":"🛒 Moderate",
            "frequent":"🛍️ Frequent","heavy":"💳 Heavy consumer"}[x],
        key="sb_shop")

    st.markdown("---")
    st.markdown("**⚡ Home Energy**")
    electricity = st.slider("Monthly electricity (kWh)", 50, 1000, 300, step=10, key="sb_elec")

    st.markdown("---")
    if st.button("🔍 Analyze My EcoProfile", use_container_width=True):
        # Save inputs to state
        st.session_state.update({
            "analyzed": True,
            "transport": transport, "food": food,
            "shopping": shopping, "electricity": electricity,
            "distance": distance,
        })
        # Regenerate behavioral data on new analysis
        new_df = gen_sample_behavior(transport, food, days=7)
        new_pt = detect_patterns(new_df)
        st.session_state.update({
            "beh_df": new_df, "beh_patterns": new_pt,
            "sim_events": make_sim_timeline(new_pt),
            "sim_step": 0, "sim_done": False,
            "nudge_result": None,
            "accepted_nudges": 0, "ignored_nudges": 0, "saved_g": 0.0,
        })
        st.rerun()

    st.markdown("---")
    if st.session_state["analyzed"]:
        st.markdown(f"**Last analyzed:** {datetime.now().strftime('%H:%M, %d %b')}")
    st.caption("EcoNudge Pro · v2.0")

# ══════════════════════════════════════════════════════════════════════════
# PRE-ANALYSIS LANDING
# ══════════════════════════════════════════════════════════════════════════
if not st.session_state["analyzed"]:
    st.markdown("""
    <div style="text-align:center;padding:3rem 1rem">
      <div style="font-size:4rem;margin-bottom:1rem">🌍</div>
      <div style="font-family:'Syne',sans-serif;font-size:1.8rem;font-weight:800;color:#f0fdf0;margin-bottom:0.5rem">
        Welcome to EcoNudge Pro
      </div>
      <div style="font-size:1rem;color:#86efac;max-width:560px;margin:0 auto 2rem">
        Configure your lifestyle habits in the sidebar, then click
        <strong style="color:#4ade80">Analyze My EcoProfile</strong> to unlock your
        personalized climate intelligence dashboard.
      </div>
      <div style="display:flex;justify-content:center;gap:2rem;flex-wrap:wrap">
        <div style="background:#0f1a0f;border:1px solid rgba(74,222,128,0.2);border-radius:12px;padding:1.25rem 1.5rem;min-width:160px">
          <div style="font-size:2rem">🤖</div><div style="font-size:0.85rem;color:#4ade80;font-weight:700;margin-top:6px">ML Classification</div>
          <div style="font-size:0.72rem;color:#86efac;margin-top:4px">Decision Tree · Trained on real data</div>
        </div>
        <div style="background:#0f1a0f;border:1px solid rgba(74,222,128,0.2);border-radius:12px;padding:1.25rem 1.5rem;min-width:160px">
          <div style="font-size:2rem">📅</div><div style="font-size:0.85rem;color:#4ade80;font-weight:700;margin-top:6px">Behavior Tracking</div>
          <div style="font-size:0.72rem;color:#86efac;margin-top:4px">7-day pattern detection</div>
        </div>
        <div style="background:#0f1a0f;border:1px solid rgba(74,222,128,0.2);border-radius:12px;padding:1.25rem 1.5rem;min-width:160px">
          <div style="font-size:2rem">⚡</div><div style="font-size:0.85rem;color:#4ade80;font-weight:700;margin-top:6px">Live Nudges</div>
          <div style="font-size:0.72rem;color:#86efac;margin-top:4px">Real-time eco suggestions</div>
        </div>
        <div style="background:#0f1a0f;border:1px solid rgba(74,222,128,0.2);border-radius:12px;padding:1.25rem 1.5rem;min-width:160px">
          <div style="font-size:2rem">🏆</div><div style="font-size:0.85rem;color:#4ade80;font-weight:700;margin-top:6px">Gamification</div>
          <div style="font-size:0.72rem;color:#86efac;margin-top:4px">Streaks, badges & levels</div>
        </div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.stop()

# ══════════════════════════════════════════════════════════════════════════
# COMPUTE ALL VALUES  (after analysis)
# ══════════════════════════════════════════════════════════════════════════
model, accuracy = get_model()

t  = st.session_state["transport"]
f  = st.session_state["food"]
s  = st.session_state["shopping"]
el = st.session_state["electricity"]
di = st.session_state["distance"]

impact_level, proba = predict_impact(model, t, f, s, el, di)
co2                 = estimate_co2(t, f, s, el, di)
score               = calculate_score(t, f, s, el, di)
breakdown           = score_breakdown(t, f, s, el, di)
persona             = assign_persona(score)
nudges              = generate_nudges(t, f, s, el, di)
projection          = future_projection(co2, score)
points              = calculate_points(t, f, s, el, di, score)
level_info          = get_level(points)
feature_imp         = get_feature_importance(model)
badges              = evaluate_badges(t, f, s, score, co2,
                                      st.session_state["accepted_nudges"])
streak_days         = min(no_del_streak(st.session_state["beh_df"])
                          if st.session_state["beh_df"] is not None else 0, 7) or 3

# Impact saved scalability
saved_total = st.session_state["saved_g"]
scale_tons  = (saved_total * 1000) / 1_000_000
saved_year  = round(co2 - projection["improved"][-1], 2)

# ══════════════════════════════════════════════════════════════════════════
# TOP METRICS ROW
# ══════════════════════════════════════════════════════════════════════════
c1, c2, c3, c4 = st.columns(4)
col_sc = "#22c55e" if score >= 72 else "#f59e0b" if score >= 45 else "#ef4444"
c1.metric("🌿 Eco Score",    f"{score}/100",  delta=f"{persona['name'].split()[1]} tier")
c2.metric("🤖 ML Impact",    impact_level,
          delta="Low carbon" if impact_level=="Low" else ("Moderate" if impact_level=="Medium" else "High carbon"),
          delta_color="normal" if impact_level=="Low" else ("off" if impact_level=="Medium" else "inverse"))
c3.metric("⚡ EcoPoints",    f"{points:,}",   delta=f"+{round(points*0.08)} this session")
c4.metric("🏭 CO₂ / Year",  f"{co2} t",
          delta=f"{'−' if co2<4.8 else '+'}{abs(round(co2-4.8,1))} vs global avg",
          delta_color="normal" if co2<4.8 else "inverse")

# Scalability strip
st.markdown(
    f'<div class="scale-strip">🌍 If 1,000 people followed these nudges → '
    f'<strong>{scale_tons:.2f} tons CO₂ saved per week</strong></div>',
    unsafe_allow_html=True,
)

st.markdown("---")

# ══════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "🎯  EcoProfile", "📅  Daily Tracker",
    "⚡  Live Nudges", "📊  Dashboard", "🏆  Achievements",
])

# ════════════════════════════════════════════
# TAB 1 — ECOPROFILE  (ML analysis)
# ════════════════════════════════════════════
with tab1:
    st.markdown("<div class='sec-title'>Score &amp; Persona</div><div class='sec-pill'>ML Identity Analysis</div>", unsafe_allow_html=True)

    col_score, col_persona = st.columns(2)

    with col_score:
        # Eco Score donut
        fig_donut = go.Figure(go.Pie(
            values=[score, 100 - score], hole=0.72,
            marker_colors=[col_sc, "#1e271e"], textinfo="none", hoverinfo="skip",
        ))
        fig_donut.add_annotation(text=f"<b>{score}</b>", x=0.5, y=0.55,
                                  font_size=44, font_color="#f0fdf0",
                                  font_family="Syne", showarrow=False)
        fig_donut.add_annotation(text="SCORE", x=0.5, y=0.38,
                                  font_size=12, font_color="#4ade80", showarrow=False)
        fig_donut.update_layout(showlegend=False, margin=dict(t=10,b=10,l=10,r=10),
                                 paper_bgcolor="rgba(0,0,0,0)", height=240)
        st.plotly_chart(fig_donut, use_container_width=True, config={"displayModeBar": False})

        st.markdown("**Category Breakdown**")
        for cat, val in breakdown.items():
            ca, cb = st.columns([1, 3])
            ca.caption(cat)
            cb.progress(val // 100 if val > 100 else val / 100)

        st.markdown("---")
        st.markdown(f"**Level: {level_info['current']}**")
        if level_info["next"]:
            st.progress(level_info["progress"] / 100)
            st.caption(f"{level_info['progress']}% toward {level_info['next']}")
        else:
            st.success("🎉 Maximum level reached — Planet Protector!")

    with col_persona:
        st.markdown(
            f"<div class='persona-card'>"
            f"<div style='font-size:3rem'>{persona['name'].split()[0]}</div>"
            f"<div class='persona-name' style='color:{persona['color']}'>{' '.join(persona['name'].split()[1:])}</div>"
            f"<div class='persona-desc'>{persona['description']}</div>"
            f"<div class='persona-badge'>{persona['badge']}</div>"
            f"<hr style='border-color:rgba(74,222,128,0.1);margin:1rem 0'>"
            f"<div style='font-size:0.78rem;color:#4ade80;font-style:italic'>💡 {persona['tip']}</div>"
            f"<hr style='border-color:rgba(74,222,128,0.1);margin:1rem 0'>"
            f"<div style='font-size:0.7rem;color:#86efac;letter-spacing:2px;text-transform:uppercase;margin-bottom:0.5rem'>ML Confidence (Decision Tree)</div>"
            f"<div style='display:flex;justify-content:center;gap:1.5rem'>"
            f"<span style='font-size:0.82rem;color:#22c55e'>Low: {proba[0]*100:.0f}%</span>"
            f"<span style='font-size:0.82rem;color:#f59e0b'>Med: {proba[1]*100:.0f}%</span>"
            f"<span style='font-size:0.82rem;color:#ef4444'>High: {proba[2]*100:.0f}%</span>"
            f"</div></div>",
            unsafe_allow_html=True,
        )
        st.markdown("")
        st.markdown("**🔥 Weekly Streak**")
        render_streak(streak_days=streak_days)

    st.markdown("---")
    st.markdown("<div class='sec-title'>CO₂ Breakdown</div><div class='sec-pill'>Annual Estimate</div>", unsafe_allow_html=True)
    # Category CO2 bar chart
    cats = ["Transport", "Food", "Shopping", "Distance", "Energy"]
    from utils import TRANSPORT_CO2, FOOD_CO2, SHOPPING_CO2
    vals = [
        TRANSPORT_CO2.get(t, 3.8),
        FOOD_CO2.get(f, 2.8),
        SHOPPING_CO2.get(s, 0.8),
        round(di * 52 * 0.00021, 2),
        round(el * 12 * 0.00042, 2),
    ]
    bar_colors = ["#ef4444" if v > 2 else "#f59e0b" if v > 0.8 else "#4ade80" for v in vals]
    fig_bar = go.Figure(go.Bar(
        x=cats, y=vals, marker_color=bar_colors,
        text=[f"{v}t" for v in vals], textposition="outside",
        textfont=dict(color="#86efac", size=11),
    ))
    fig_bar.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#86efac", family="Space Grotesk"),
        yaxis=dict(gridcolor="rgba(74,222,128,0.08)", title="tonnes CO₂/year", color="#4ade80"),
        xaxis=dict(gridcolor="rgba(0,0,0,0)", color="#4ade80"),
        margin=dict(t=30, b=10, l=10, r=10), height=280,
    )
    st.plotly_chart(fig_bar, use_container_width=True, config={"displayModeBar": False})

    with st.expander("🔍 Model Insights — Feature Importance"):
        st.caption(f"Decision Tree · Accuracy: **{accuracy*100:.1f}%**")
        fig2 = go.Figure(go.Bar(
            x=list(feature_imp.values()), y=list(feature_imp.keys()),
            orientation="h",
            marker_color=["#4ade80","#22c55e","#16a34a","#15803d","#166534"],
        ))
        fig2.update_layout(
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#86efac", family="Space Grotesk"),
            xaxis=dict(gridcolor="rgba(74,222,128,0.1)", title="Importance"),
            yaxis=dict(gridcolor="rgba(0,0,0,0)"),
            margin=dict(t=10,b=10,l=10,r=10), height=240,
        )
        st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})

# ════════════════════════════════════════════
# TAB 2 — DAILY TRACKER
# ════════════════════════════════════════════
with tab2:
    st.markdown("<div class='sec-title'>Daily Behavior Tracker</div><div class='sec-pill'>Pattern Detection · 7 Days</div>", unsafe_allow_html=True)

    beh_df   = st.session_state["beh_df"]
    patterns = st.session_state["beh_patterns"] or []

    # Log new action
    st.markdown("**➕ Log a New Action**")
    la1, la2, la3 = st.columns([2, 2, 1])
    with la1:
        new_action = st.selectbox("Action type", list(ACTION_LABELS.keys()),
                                  format_func=lambda x: ACTION_LABELS[x], key="new_action")
    with la2:
        new_time   = st.time_input("Time of action", value=datetime.now().time(), key="new_time")
    with la3:
        st.markdown("<div style='margin-top:28px'></div>", unsafe_allow_html=True)
        if st.button("Log It ➜", use_container_width=True, type="primary"):
            co2_g = ACTION_CO2[new_action]
            now   = datetime.now()
            new_row = pd.DataFrame([{
                "timestamp": now, "date": now.date(),
                "hour": new_time.hour, "minute": new_time.minute,
                "action": new_action, "label": ACTION_LABELS[new_action],
                "co2_grams": co2_g, "is_eco": co2_g < 60,
            }])
            beh_df = pd.concat([beh_df, new_row], ignore_index=True) if beh_df is not None else new_row
            patterns = detect_patterns(beh_df)
            st.session_state.update({
                "beh_df": beh_df, "beh_patterns": patterns,
                "sim_events": make_sim_timeline(patterns),
                "sim_step": 0, "sim_done": False,
            })
            st.success(f"Logged: {ACTION_LABELS[new_action]} — {co2_g}g CO₂")
            st.rerun()

    st.markdown("---")

    if beh_df is not None and not beh_df.empty:
        # Weekly behavior summary
        bc1, bc2 = st.columns(2)
        with bc1:
            st.markdown("**📋 Recent Actions**")
            display = beh_df.tail(10)[["date","label","co2_grams"]].rename(
                columns={"date":"Date","label":"Action","co2_grams":"CO₂ (g)"})
            st.dataframe(display, use_container_width=True, hide_index=True, height=260)

        with bc2:
            st.markdown("**🔍 Detected Patterns**")
            if patterns:
                for p in patterns[:5]:
                    cc = "#4ade80" if p["confidence"] >= 0.7 else "#f59e0b"
                    st.markdown(f"""
                    <div class="eco-card" style="padding:10px 14px;margin-bottom:6px">
                      <div style="display:flex;justify-content:space-between;align-items:center">
                        <div>
                          <div style="font-weight:700;font-size:0.88rem;color:#f0fdf0">{p['label']}</div>
                          <div style="font-size:0.75rem;color:#86efac">{p['description']}</div>
                        </div>
                        <div style="text-align:right">
                          <div style="font-size:0.82rem;font-weight:700;color:{cc}">{int(p['confidence']*100)}%</div>
                          <div style="font-size:0.7rem;color:#4b5563">{p['time_str']}</div>
                        </div>
                      </div>
                    </div>""", unsafe_allow_html=True)
            else:
                st.info("Log more actions to detect patterns!")

        # Daily CO₂ bar chart
        st.markdown("**📈 Daily CO₂ from Behavior**")
        daily_bad  = beh_df[~beh_df["is_eco"]].groupby("date")["co2_grams"].sum().reset_index()
        daily_good = beh_df[beh_df["is_eco"]].groupby("date")["co2_grams"].sum().reset_index()
        all_dates  = sorted(beh_df["date"].unique())
        ds = [d.strftime("%a %d") for d in all_dates]
        bad_v  = [daily_bad[daily_bad["date"]==d]["co2_grams"].sum() for d in all_dates]
        good_v = [daily_good[daily_good["date"]==d]["co2_grams"].sum() for d in all_dates]

        fig_beh = go.Figure()
        fig_beh.add_trace(go.Bar(name="High Impact", x=ds, y=bad_v,
                                  marker_color="#ef4444",
                                  text=[f"{int(v)}g" for v in bad_v],
                                  textposition="inside", textfont=dict(color="white", size=10)))
        fig_beh.add_trace(go.Bar(name="Low Impact",  x=ds, y=good_v,
                                  marker_color="#4ade80",
                                  text=[f"{int(v)}g" for v in good_v],
                                  textposition="inside", textfont=dict(color="#0a0f0a", size=10)))
        fig_beh.update_layout(
            barmode="stack", height=260,
            paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
            font=dict(color="#86efac", family="Space Grotesk"),
            yaxis=dict(gridcolor="rgba(74,222,128,0.08)", color="#4ade80"),
            xaxis=dict(gridcolor="rgba(0,0,0,0)", color="#4ade80"),
            legend=dict(orientation="h", y=1.1),
            margin=dict(t=30,b=10,l=10,r=10),
        )
        st.plotly_chart(fig_beh, use_container_width=True, config={"displayModeBar": False})

# ════════════════════════════════════════════
# TAB 3 — LIVE NUDGES
# ════════════════════════════════════════════
with tab3:
    st.markdown("<div class='sec-title'>Live Eco Nudges</div><div class='sec-pill'>AI-Powered Suggestions</div>", unsafe_allow_html=True)

    nc1, nc2 = st.columns(2)

    # ── AI Insights (pattern-based) ─────────────────────────────────────
    with nc1:
        patterns = st.session_state["beh_patterns"] or []
        if patterns:
            p0   = patterns[0]
            conf = int(p0["confidence"] * 100)
            bc   = "#4ade80" if conf >= 70 else "#f59e0b"
            st.markdown(f"""
            <div class="eco-card" style="background:rgba(74,222,128,0.04)">
              <div style="font-size:.95rem;font-weight:700;color:#4ade80;margin-bottom:14px">🧠 AI Behavior Insights</div>
              <div style="margin-bottom:10px">
                <div style="font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:2px;color:#4b5563">Prediction</div>
                <div style="font-size:.92rem;font-weight:600;color:#f0fdf0;margin-top:4px">
                  You are likely to {p0['label']} at {p0['time_str']}
                </div>
              </div>
              <div style="margin-bottom:10px">
                <div style="font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:2px;color:#4b5563">Detected Habit</div>
                <div style="font-size:.85rem;color:#86efac;margin-top:4px">{p0['description']}</div>
              </div>
              <div>
                <div style="font-size:.68rem;font-weight:700;text-transform:uppercase;letter-spacing:2px;color:#4b5563;margin-bottom:6px">Confidence — {conf}%</div>
                <div style="background:rgba(74,222,128,0.08);border-radius:10px;height:8px;overflow:hidden">
                  <div style="width:{conf}%;height:100%;background:{bc};border-radius:10px"></div>
                </div>
              </div>
            </div>""", unsafe_allow_html=True)
        else:
            st.markdown('<div class="eco-card"><b style="color:#4ade80">🧠 AI Behavior Insights</b><br><br><span style="color:#86efac">Log daily actions in the Daily Tracker to reveal behavior patterns!</span></div>', unsafe_allow_html=True)

        # ML-based smart nudges (from utils)
        st.markdown("**📋 ML-Based Smart Nudges**")
        for i, nudge in enumerate(nudges, 1):
            st.markdown(
                f"<div class='nudge-card'>"
                f"<div class='nudge-num'>{i}</div>"
                f"<div class='nudge-title'>{nudge['icon']} {nudge['title']}</div>"
                f"<div class='nudge-detail'>{nudge['detail']}</div>"
                f"<div class='nudge-saving'>↓ {nudge['saving']}</div>"
                f"</div>",
                unsafe_allow_html=True,
            )

    # ── Live behavioral nudge (accept/ignore) ───────────────────────────
    with nc2:
        patterns = st.session_state["beh_patterns"] or []
        top_n = None
        if patterns:
            n = BEHAVIOR_NUDGES.get(patterns[0]["action"],
                                    {"msg": "Choose eco! 🌱", "saving": 0, "tip": ""})
            top_n = {**patterns[0], **n}

        if top_n and st.session_state["nudge_result"] is None:
            st.markdown(f"""
            <div class="live-nudge">
              <div style="font-size:.95rem;font-weight:700;color:#4ade80;margin-bottom:12px">⚡ Live Eco Nudge</div>
              <div style="font-size:1rem;font-weight:600;color:#f0fdf0;margin-bottom:8px">"{top_n['msg']}"</div>
              <div style="font-size:.82rem;color:#86efac;background:rgba(74,222,128,0.08);border-radius:8px;padding:8px 12px">
                💡 {top_n['tip']}
              </div>
            </div>""", unsafe_allow_html=True)
            nb1, nb2 = st.columns(2)
            with nb1:
                if st.button("✅ Accept Suggestion", use_container_width=True, type="primary", key="accept_live"):
                    st.session_state["accepted_nudges"] += 1
                    st.session_state["saved_g"]         += top_n["saving"]
                    st.session_state["nudge_result"]     = "accepted"
                    st.rerun()
            with nb2:
                if st.button("❌ Ignore", use_container_width=True, key="ignore_live"):
                    st.session_state["ignored_nudges"] += 1
                    st.session_state["nudge_result"]    = "ignored"
                    st.rerun()

        elif st.session_state["nudge_result"] == "accepted":
            saving = int(top_n["saving"]) if top_n else 0
            st.success(f"✅ Great choice! You saved **{saving}g CO₂** today 🌱  Score updated!")
            st.markdown(f"<div style='color:#4ade80;font-size:0.85rem'>Total saved this session: <b>{int(st.session_state['saved_g'])}g CO₂</b></div>", unsafe_allow_html=True)
            if st.button("🔔 Next Nudge", type="primary", key="next_nudge"):
                st.session_state["nudge_result"] = None
                st.rerun()

        elif st.session_state["nudge_result"] == "ignored":
            st.warning("❌ Nudge skipped — no worries, try next time!")
            if st.button("🔔 Try Another Nudge", key="retry_nudge"):
                st.session_state["nudge_result"] = None
                st.rerun()
        else:
            st.markdown('<div class="eco-card" style="text-align:center;padding:2rem"><div style="font-size:2.5rem">🌟</div><div style="font-weight:700;color:#4ade80;font-size:1rem;margin-top:10px">No nudge needed right now!</div><div style="font-size:.82rem;color:#86efac;margin-top:6px">You\'re making great eco choices today.</div></div>', unsafe_allow_html=True)

        # Simulation panel
        st.markdown("---")
        st.markdown("**⏱️ Simulate Your Day**")
        sim_events = st.session_state["sim_events"]
        sim_step   = st.session_state["sim_step"]
        cur_time   = sim_events[sim_step-1]["time_str"] if sim_step > 0 else "—"
        st.progress(sim_step / max(len(sim_events), 1))
        st.markdown(f'<div style="text-align:center;font-size:0.85rem;color:#4ade80;margin-bottom:8px">⏰ Simulation time: <b>{cur_time}</b></div>', unsafe_allow_html=True)

        if not st.session_state["sim_done"]:
            if st.button("▶️ Advance Simulation", use_container_width=True, key="sim_adv"):
                if sim_step < len(sim_events):
                    sim_events[sim_step]["status"] = "triggered"
                    st.session_state["sim_step"]   = sim_step + 1
                    st.session_state["sim_events"] = sim_events
                    if sim_step + 1 >= len(sim_events):
                        st.session_state["sim_done"] = True
                    st.rerun()
        else:
            st.success("✅ Simulation complete!")

        col_sim_r, col_sim_rs = st.columns(2)
        with col_sim_rs:
            if st.button("🔄 Reset", use_container_width=True, key="sim_reset"):
                patterns = st.session_state["beh_patterns"] or []
                st.session_state.update({"sim_events": make_sim_timeline(patterns),
                                          "sim_step": 0, "sim_done": False})
                st.rerun()

        if sim_events:
            html = ""
            for i, ev in enumerate(sim_events):
                if ev["status"] == "triggered" and i < sim_step - 1:
                    sim_events[i]["status"] = "accepted"
                s_ev = ev["status"]
                if s_ev == "accepted":
                    html += f'<div class="sim-done">✅ &nbsp; {ev["time_str"]} — {ev["label"]} → Nudge Done</div>'
                elif s_ev == "triggered":
                    html += f'<div class="sim-active">⚡ &nbsp; {ev["time_str"]} — {ev["label"]} → Nudge Live!</div>'
                else:
                    html += f'<div class="sim-pending">⏱️ &nbsp; {ev["time_str"]} — {ev["label"]}</div>'
            st.markdown(html, unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 4 — DASHBOARD
# ════════════════════════════════════════════
with tab4:
    st.markdown("<div class='sec-title'>Impact Dashboard</div><div class='sec-pill'>Analytics &amp; Projections</div>", unsafe_allow_html=True)

    # Future projection chart
    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=projection["months"], y=projection["current"],
        name="Current Path", mode="lines+markers",
        line=dict(color="#ef4444", width=2.5), marker=dict(size=6),
        fill="tozeroy", fillcolor="rgba(239,68,68,0.07)",
    ))
    fig.add_trace(go.Scatter(
        x=projection["months"], y=projection["improved"],
        name="With Smart Nudges", mode="lines+markers",
        line=dict(color="#4ade80", width=2.5), marker=dict(size=6),
        fill="tozeroy", fillcolor="rgba(74,222,128,0.07)",
    ))
    fig.add_trace(go.Scatter(
        x=projection["months"], y=projection["global_avg"],
        name="Global Average (4.8t)", mode="lines",
        line=dict(color="rgba(255,255,255,0.25)", width=1.5, dash="dot"),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
        font=dict(color="#86efac", family="Space Grotesk"),
        legend=dict(orientation="h", y=1.12, font=dict(size=11)),
        xaxis=dict(gridcolor="rgba(74,222,128,0.08)", color="#4ade80"),
        yaxis=dict(gridcolor="rgba(74,222,128,0.08)", color="#4ade80", title="CO₂ (tonnes)"),
        margin=dict(t=40,b=20,l=10,r=10), height=340,
    )
    st.plotly_chart(fig, use_container_width=True, config={"displayModeBar": False})

    if saved_year > 0:
        st.success(
            f"✅ Following smart nudges could reduce your annual CO₂ by **{saved_year} tonnes** "
            f"— equivalent to planting **{round(saved_year/0.022)} trees**! 🌳"
        )

    st.markdown("---")

    # Two-column stats
    dc1, dc2 = st.columns(2)
    with dc1:
        st.markdown("<div class='sec-title' style='font-size:1rem'>📊 Weekly CO₂ Trend</div>", unsafe_allow_html=True)
        beh_df = st.session_state["beh_df"]
        if beh_df is not None and not beh_df.empty:
            daily = beh_df.groupby("date")["co2_grams"].sum().reset_index()
            daily["cum"] = daily["co2_grams"].cumsum()
            daily["ds"]  = daily["date"].apply(lambda d: d.strftime("%a %d"))
            bl = daily["co2_grams"].max() * 1.3
            fig2 = go.Figure()
            fig2.add_trace(go.Scatter(x=daily["ds"], y=[bl]*len(daily), name="Baseline",
                                      line=dict(color="rgba(255,255,255,0.2)", width=1.5, dash="dot")))
            fig2.add_trace(go.Scatter(x=daily["ds"], y=daily["cum"], name="Your footprint",
                                      line=dict(color="#4ade80", width=3),
                                      fill="tonexty", fillcolor="rgba(74,222,128,0.06)",
                                      mode="lines+markers", marker=dict(size=6, color="#4ade80")))
            fig2.update_layout(paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                               font=dict(color="#86efac"), height=230,
                               xaxis=dict(gridcolor="rgba(74,222,128,0.08)", color="#4ade80"),
                               yaxis=dict(gridcolor="rgba(74,222,128,0.08)", color="#4ade80"),
                               margin=dict(t=20,b=10,l=10,r=10),
                               legend=dict(orientation="h", y=1.1))
            st.plotly_chart(fig2, use_container_width=True, config={"displayModeBar": False})
        else:
            st.info("Log daily actions to see the trend chart.")

    with dc2:
        st.markdown("<div class='sec-title' style='font-size:1rem'>⚖️ Session Impact</div>", unsafe_allow_html=True)
        sv = st.session_state["saved_g"]
        an = st.session_state["accepted_nudges"]
        ig = st.session_state["ignored_nudges"]

        st.markdown(f"""
        <div class="eco-card">
          <div style="display:flex;flex-direction:column;gap:12px">
            <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:rgba(74,222,128,0.06);border-radius:8px">
              <span style="color:#86efac;font-size:.88rem">CO₂ Saved (nudges)</span>
              <span style="font-weight:800;color:#4ade80;font-size:1.1rem">{int(sv)}g</span>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:rgba(74,222,128,0.06);border-radius:8px">
              <span style="color:#86efac;font-size:.88rem">Nudges Accepted</span>
              <span style="font-weight:800;color:#4ade80">{an}</span>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:rgba(239,68,68,0.06);border-radius:8px">
              <span style="color:#86efac;font-size:.88rem">Nudges Ignored</span>
              <span style="font-weight:800;color:#ef4444">{ig}</span>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:rgba(74,222,128,0.06);border-radius:8px">
              <span style="color:#86efac;font-size:.88rem">Patterns Detected</span>
              <span style="font-weight:800;color:#4ade80">{len(st.session_state['beh_patterns'] or [])}</span>
            </div>
            <div style="display:flex;justify-content:space-between;align-items:center;padding:8px 12px;background:rgba(74,222,128,0.06);border-radius:8px">
              <span style="color:#86efac;font-size:.88rem">ML Model Accuracy</span>
              <span style="font-weight:800;color:#4ade80">{accuracy*100:.1f}%</span>
            </div>
          </div>
        </div>""", unsafe_allow_html=True)

# ════════════════════════════════════════════
# TAB 5 — ACHIEVEMENTS
# ════════════════════════════════════════════
with tab5:
    st.markdown("<div class='sec-title'>Badges &amp; Rewards</div><div class='sec-pill'>Gamification</div>", unsafe_allow_html=True)

    unlocked = [b for b in badges if b["unlocked"]]
    locked   = [b for b in badges if not b["unlocked"]]
    total_pts_b = sum(b["points"] for b in unlocked)

    ab1, ab2, ab3 = st.columns(3)
    ab1.metric("🏅 Badges Unlocked", f"{len(unlocked)}/{len(badges)}")
    ab2.metric("⚡ Badge Points",    f"{total_pts_b:,}")
    ab3.metric("🔒 Still to Unlock", len(locked))

    st.markdown("")
    render_badges(badges)

    st.markdown("---")
    st.markdown("<div class='sec-title' style='font-size:1rem'>🔥 Streaks</div>", unsafe_allow_html=True)
    sc1, sc2 = st.columns(2)
    with sc1:
        st.markdown("**Weekly Eco Activity**")
        render_streak(streak_days=streak_days)
    with sc2:
        nd = no_del_streak(st.session_state["beh_df"]) if st.session_state["beh_df"] is not None else 0
        st.markdown(f"""
        <div class="eco-card" style="text-align:center;padding:1.5rem">
          <div style="font-size:2.5rem;font-weight:800;color:#4ade80;font-family:'Syne',sans-serif">{nd}</div>
          <div style="font-size:.72rem;color:#86efac;text-transform:uppercase;letter-spacing:1px">No-Delivery Days</div>
          <div style="font-size:1.2rem;margin-top:6px">{'🔥' * min(nd, 5) or '—'}</div>
        </div>""", unsafe_allow_html=True)

    st.markdown("---")
    st.markdown(f"**Level: {level_info['current']}**  ·  {points:,} EcoPoints")
    if level_info["next"]:
        st.progress(level_info["progress"] / 100)
        st.caption(f"{level_info['progress']}% toward {level_info['next']}")
    else:
        st.success("🎉 Maximum level — Planet Protector!")

# ══════════════════════════════════════════════════════════════════════════
# FOOTER
# ══════════════════════════════════════════════════════════════════════════
st.markdown("---")
st.markdown(
    "<div style='text-align:center;color:#4ade80;font-size:0.75rem;padding:1rem 0'>"
    "EcoNudge Pro · ML + Behavioral AI · Built with Streamlit, scikit-learn &amp; Plotly · 🌍"
    "</div>",
    unsafe_allow_html=True,
)
