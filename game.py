"""
game.py — EcoNudge Pro
Gamification engine: points, levels, badges, streaks.
"""

import streamlit as st

# ── Points Mapping ──────────────────────────────────────────────────────────
TRANSPORT_PTS = {"bicycle": 50, "electric": 35, "public": 25, "car": 5, "flight": 0}
FOOD_PTS      = {"vegan": 50, "vegetarian": 40, "pescatarian": 30, "omnivore": 15, "meat_heavy": 5}
SHOPPING_PTS  = {"minimal": 50, "moderate": 35, "frequent": 15, "heavy": 5}


def calculate_points(transport, food, shopping, electricity, distance, score):
    """Compute total gamification points."""
    pts  = TRANSPORT_PTS.get(transport, 5)
    pts += FOOD_PTS.get(food, 15)
    pts += SHOPPING_PTS.get(shopping, 35)
    pts += max(0, round((500 - electricity) / 10))
    pts += max(0, round((300 - distance)   / 10))
    pts += round(score * 0.5)
    return max(0, pts)


# ── Level System ─────────────────────────────────────────────────────────────
LEVELS = [
    (0,   "🌱 Seedling"),
    (80,  "🌿 Sprout"),
    (160, "🍃 Leaf"),
    (250, "🌳 Tree"),
    (350, "🌲 Forest"),
    (500, "🌍 Planet Protector"),
]


def get_level(points):
    current_name, next_name, next_threshold = LEVELS[0][1], LEVELS[1][1], LEVELS[1][0]
    for i, (threshold, name) in enumerate(LEVELS):
        if points >= threshold:
            current_name = name
            if i + 1 < len(LEVELS):
                next_name      = LEVELS[i + 1][1]
                next_threshold = LEVELS[i + 1][0]
                prev_threshold = threshold
            else:
                next_name = None
                break
    if next_name:
        span     = next_threshold - prev_threshold
        progress = min(100, round((points - prev_threshold) / span * 100))
    else:
        progress = 100
    return {"current": current_name, "next": next_name, "progress": progress}


# ── Badge Definitions ─────────────────────────────────────────────────────────
ALL_BADGES = [
    {"id": "green_commuter",  "icon": "🚲", "name": "Green Commuter",      "desc": "Use bicycle or EV as primary transport",     "points": 100,
     "check": lambda t, f, s, sc, co2, acc: t in ("bicycle", "electric")},
    {"id": "plant_powered",   "icon": "🥦", "name": "Plant Powered",       "desc": "Adopt a vegan or vegetarian diet",           "points": 120,
     "check": lambda t, f, s, sc, co2, acc: f in ("vegan", "vegetarian")},
    {"id": "eco_hero",        "icon": "🌱", "name": "Eco Hero",            "desc": "Achieve Eco Score ≥ 72",                     "points": 200,
     "check": lambda t, f, s, sc, co2, acc: sc >= 72},
    {"id": "minimalist",      "icon": "📦", "name": "Minimalist",          "desc": "Keep shopping to minimal",                   "points": 80,
     "check": lambda t, f, s, sc, co2, acc: s == "minimal"},
    {"id": "carbon_crusher",  "icon": "💚", "name": "Carbon Crusher",      "desc": "Annual CO₂ below 3 tonnes",                  "points": 150,
     "check": lambda t, f, s, sc, co2, acc: co2 < 3.0},
    {"id": "nudge_champ",     "icon": "✅", "name": "Nudge Champion",      "desc": "Accept 3+ eco nudges",                       "points": 90,
     "check": lambda t, f, s, sc, co2, acc: acc >= 3},
    {"id": "streak_5",        "icon": "🔥", "name": "5-Day Streak",        "desc": "Log your habits for 5 consecutive days",     "points": 75,
     "check": lambda t, f, s, sc, co2, acc: acc >= 1},  # unlocked with engagement
    {"id": "global_avg",      "icon": "⭐", "name": "Below Global Average","desc": "CO₂ footprint below 4.8 t global average",   "points": 110,
     "check": lambda t, f, s, sc, co2, acc: co2 < 4.8},
    {"id": "triple_eco",      "icon": "🏆", "name": "Triple Eco Action",   "desc": "Score 70+ in Transport, Food, and Shopping", "points": 180,
     "check": lambda t, f, s, sc, co2, acc: t in ("bicycle","electric") and f in ("vegan","vegetarian") and s in ("minimal","moderate")},
]


def evaluate_badges(transport, food, shopping, score, co2, accepted_nudges=0):
    """Return all badges with unlocked status."""
    return [{**b, "unlocked": b["check"](transport, food, shopping, score, co2, accepted_nudges)}
            for b in ALL_BADGES]


# ── Streak Renderer ───────────────────────────────────────────────────────────
def render_streak(streak_days=5):
    total = 7
    days  = ["M","T","W","T","F","S","S"]
    boxes = ""
    for i in range(total):
        if i < streak_days:
            boxes += f'<span style="display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:8px;background:#4ade80;color:#0a0f0a;font-size:0.75rem;font-weight:700;margin:2px;">{days[i]}</span>'
        else:
            boxes += f'<span style="display:inline-flex;align-items:center;justify-content:center;width:30px;height:30px;border-radius:8px;background:rgba(74,222,128,0.1);color:#4ade80;font-size:0.75rem;margin:2px;">{days[i]}</span>'
    st.markdown(
        f'<div style="display:flex;align-items:center;gap:4px;padding:8px 0;">'
        f'{boxes}'
        f'<span style="margin-left:8px;font-size:0.85rem;color:#4ade80;font-weight:700;">🔥 {streak_days}/7</span>'
        f'</div>',
        unsafe_allow_html=True,
    )


# ── Badge Renderer ────────────────────────────────────────────────────────────
def render_badges(badges):
    html = '<div style="display:flex;flex-wrap:wrap;gap:10px;padding:8px 0;">'
    for b in badges:
        if b["unlocked"]:
            html += (
                f'<div title="{b["desc"]}" style="display:inline-flex;align-items:center;gap:8px;'
                f'background:rgba(74,222,128,0.12);border:1.5px solid rgba(74,222,128,0.4);'
                f'border-radius:50px;padding:8px 16px;">'
                f'<span style="font-size:1.1rem">{b["icon"]}</span>'
                f'<div><div style="font-size:0.82rem;font-weight:700;color:#4ade80">{b["name"]}</div>'
                f'<div style="font-size:0.68rem;color:#86efac">+{b["points"]} pts</div></div></div>'
            )
        else:
            html += (
                f'<div title="{b["desc"]}" style="display:inline-flex;align-items:center;gap:8px;'
                f'background:rgba(255,255,255,0.03);border:1.5px solid rgba(255,255,255,0.08);'
                f'border-radius:50px;padding:8px 16px;opacity:0.5;">'
                f'<span style="font-size:1.1rem">🔒</span>'
                f'<div><div style="font-size:0.82rem;font-weight:600;color:#6b7280">{b["name"]}</div>'
                f'<div style="font-size:0.68rem;color:#4b5563">{b["desc"]}</div></div></div>'
            )
    html += "</div>"
    st.markdown(html, unsafe_allow_html=True)
