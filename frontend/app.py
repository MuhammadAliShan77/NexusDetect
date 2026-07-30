"""
frontend/app.py
===============
Zero-Touch Fraud Detection — Elite Cybersecurity Dashboard UI

Design language: "Threat Operations Console"
  - Abyss dark backgrounds (#080B14, #0D1321)
  - Cyan/electric accent system (#00D4FF)
  - Tricolor threat palette: #00FF87 safe · #FFB800 suspicious · #FF2D55 fraud
  - Space Grotesk display + JetBrains Mono for all data numerics
  - Signature: CSS radar pulse ring on header + animated threat arc gauge
  - Glassmorphic panels with glowing cyan borders on hover
  - Scanline texture overlay for terminal authenticity

Fixes carried forward:
  - API_BASE_URL from env (no hardcoded IPs)
  - Structured logging via config.get_logger
  - Explicit ConnectionError / Timeout handling
  - 15s request timeout

FIX (2026-07-28): config.py exposes a single `settings` object (with
settings.API_BASE_URL) and a `get_logger()` factory — it does NOT export
top-level `API_BASE_URL` or `setup_logging` names. Importing those directly
caused `ImportError: cannot import name 'API_BASE_URL' from 'config'`.
Switched to importing `settings` + `get_logger` and reading
`settings.API_BASE_URL`, matching how train.py / api/main.py already do it.
"""

import os
import sys
import json

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")

import requests
import gradio as gr

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from config import settings, get_logger

logger = get_logger(__name__)

API_BASE_URL = settings.API_BASE_URL
API_URL    = f"{API_BASE_URL.rstrip('/')}/predict"
HEALTH_URL = f"{API_BASE_URL.rstrip('/')}/health"
logger.info("Frontend targeting API: %s", API_BASE_URL)


# ─────────────────────────────────────────────────────────────────────────────
# CSS — Elite Cybersecurity Console
# ─────────────────────────────────────────────────────────────────────────────

ELITE_CSS = """
/* ── Fonts ── */
@import url('https://fonts.googleapis.com/css2?family=Space+Grotesk:wght@300;400;500;600;700&family=JetBrains+Mono:wght@400;500;700&display=swap');

/* ── Design tokens ── */
:root {
    --abyss:       #080B14;
    --panel:       #0D1321;
    --panel-light: #111827;
    --border:      rgba(0, 212, 255, 0.12);
    --border-hot:  rgba(0, 212, 255, 0.45);
    --cyan:        #00D4FF;
    --cyan-dim:    rgba(0, 212, 255, 0.08);
    --safe:        #00FF87;
    --safe-dim:    rgba(0, 255, 135, 0.10);
    --warn:        #FFB800;
    --warn-dim:    rgba(255, 184, 0, 0.10);
    --danger:      #FF2D55;
    --danger-dim:  rgba(255, 45, 85, 0.10);
    --text-primary:   #F0F4FF;
    --text-secondary: #7B90B8;
    --text-mono:      #00D4FF;
    --radius-card:    14px;
    --radius-btn:     10px;
    --glow-cyan:   0 0 24px rgba(0, 212, 255, 0.25);
    --glow-safe:   0 0 24px rgba(0, 255, 135, 0.30);
    --glow-warn:   0 0 24px rgba(255, 184, 0, 0.30);
    --glow-danger: 0 0 32px rgba(255, 45, 85, 0.40);
}

/* ── Reset & base ── */
*, *::before, *::after { box-sizing: border-box; }

html, body, .gradio-container, #root {
    background: var(--abyss) !important;
    font-family: 'Space Grotesk', -apple-system, sans-serif !important;
    color: var(--text-primary) !important;
    min-height: 100vh;
}

/* Subtle scanline texture overlay */
body::before {
    content: '';
    position: fixed;
    inset: 0;
    background: repeating-linear-gradient(
        0deg,
        transparent,
        transparent 2px,
        rgba(0, 212, 255, 0.012) 2px,
        rgba(0, 212, 255, 0.012) 4px
    );
    pointer-events: none;
    z-index: 0;
}

.gradio-container { max-width: 1400px !important; margin: 0 auto !important; padding: 24px !important; position: relative; z-index: 1; }

/* ── Header ── */
.zt-header {
    position: relative;
    text-align: center;
    padding: 48px 32px 40px;
    background: linear-gradient(135deg, rgba(0, 212, 255, 0.05) 0%, rgba(8, 11, 20, 0) 60%);
    border: 1px solid var(--border-hot);
    border-radius: 20px;
    margin-bottom: 28px;
    overflow: hidden;
}

/* Radar ring animation — the signature element */
.zt-header::before {
    content: '';
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 600px;
    height: 600px;
    border-radius: 50%;
    background: radial-gradient(circle, rgba(0, 212, 255, 0.06) 0%, transparent 65%);
    animation: radar-pulse 3.5s ease-out infinite;
    pointer-events: none;
}
.zt-header::after {
    content: '';
    position: absolute;
    top: 50%;
    left: 50%;
    transform: translate(-50%, -50%);
    width: 400px;
    height: 400px;
    border-radius: 50%;
    border: 1px solid rgba(0, 212, 255, 0.08);
    animation: radar-ring 3.5s ease-out infinite 0.8s;
    pointer-events: none;
}

@keyframes radar-pulse {
    0%   { opacity: 0; transform: translate(-50%, -50%) scale(0.3); }
    40%  { opacity: 1; }
    100% { opacity: 0; transform: translate(-50%, -50%) scale(1.2); }
}
@keyframes radar-ring {
    0%   { opacity: 0; transform: translate(-50%, -50%) scale(0.2); }
    30%  { opacity: 0.6; }
    100% { opacity: 0; transform: translate(-50%, -50%) scale(1.1); }
}

.zt-header-eyebrow {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.72rem;
    font-weight: 500;
    letter-spacing: 0.22em;
    color: var(--cyan);
    text-transform: uppercase;
    margin-bottom: 14px;
    position: relative;
    z-index: 1;
}
.zt-header-title {
    font-size: 2.6rem;
    font-weight: 700;
    line-height: 1.1;
    letter-spacing: -0.03em;
    color: var(--text-primary);
    margin-bottom: 10px;
    position: relative;
    z-index: 1;
}
.zt-header-title span {
    background: linear-gradient(90deg, var(--cyan), #A78BFA);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
    background-clip: text;
}
.zt-header-sub {
    font-size: 0.93rem;
    color: var(--text-secondary);
    font-weight: 400;
    letter-spacing: 0.01em;
    position: relative;
    z-index: 1;
}

/* ── Status bar ── */
.zt-status-bar {
    display: flex;
    align-items: center;
    gap: 10px;
    padding: 11px 18px;
    background: var(--panel);
    border: 1px solid var(--border);
    border-radius: var(--radius-card);
    margin-bottom: 24px;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.8rem;
    color: var(--text-secondary);
}

/* ── Glass panels ── */
.zt-panel {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: var(--radius-card) !important;
    padding: 28px !important;
    transition: border-color 0.3s ease, box-shadow 0.3s ease;
    position: relative;
}
.zt-panel:hover {
    border-color: var(--border-hot) !important;
    box-shadow: var(--glow-cyan) !important;
}

/* Panel label / section title */
.zt-panel-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.7rem;
    font-weight: 500;
    letter-spacing: 0.18em;
    text-transform: uppercase;
    color: var(--cyan);
    margin-bottom: 20px;
    padding-bottom: 12px;
    border-bottom: 1px solid var(--border);
}

/* ── Gradio overrides — inputs ── */
.gradio-container label,
.gradio-container .block label span {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.83rem !important;
    font-weight: 500 !important;
    color: var(--text-secondary) !important;
    letter-spacing: 0.02em !important;
}

/* Number inputs */
.gradio-container input[type="number"] {
    background: rgba(0, 212, 255, 0.04) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-primary) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 1rem !important;
    padding: 10px 14px !important;
    transition: border-color 0.2s, box-shadow 0.2s;
}
.gradio-container input[type="number"]:focus {
    border-color: var(--cyan) !important;
    box-shadow: 0 0 0 3px rgba(0, 212, 255, 0.12) !important;
    outline: none !important;
}

/* Sliders */
.gradio-container input[type="range"] {
    accent-color: var(--cyan) !important;
    height: 4px;
}
.gradio-container .wrap.svelte-i3tvor { background: transparent !important; }

/* ── Buttons ── */
.btn-analyze {
    background: linear-gradient(135deg, #0066CC 0%, #004499 100%) !important;
    border: 1px solid rgba(0, 212, 255, 0.4) !important;
    color: #FFFFFF !important;
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 0.95rem !important;
    font-weight: 600 !important;
    letter-spacing: 0.04em !important;
    border-radius: var(--radius-btn) !important;
    padding: 14px 28px !important;
    width: 100% !important;
    cursor: pointer !important;
    transition: all 0.25s ease !important;
    box-shadow: 0 4px 20px rgba(0, 102, 204, 0.35) !important;
    text-transform: uppercase !important;
}
.btn-analyze:hover {
    transform: translateY(-2px) !important;
    box-shadow: 0 6px 28px rgba(0, 212, 255, 0.4) !important;
    border-color: var(--cyan) !important;
}
.btn-analyze:active { transform: translateY(0) !important; }

.btn-preset {
    background: var(--panel-light) !important;
    border: 1px solid var(--border) !important;
    color: var(--text-secondary) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem !important;
    font-weight: 500 !important;
    border-radius: 8px !important;
    padding: 8px 14px !important;
    cursor: pointer !important;
    transition: all 0.2s ease !important;
    letter-spacing: 0.04em !important;
}
.btn-preset:hover {
    border-color: var(--cyan) !important;
    color: var(--cyan) !important;
    background: var(--cyan-dim) !important;
}

/* ── Threat badges ── */
.threat-safe {
    background: var(--safe-dim);
    border: 1.5px solid var(--safe);
    color: var(--safe);
    border-radius: 12px;
    padding: 28px 24px;
    text-align: center;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    box-shadow: var(--glow-safe);
    animation: badge-breathe-safe 3s ease-in-out infinite;
}
.threat-warn {
    background: var(--warn-dim);
    border: 1.5px solid var(--warn);
    color: var(--warn);
    border-radius: 12px;
    padding: 28px 24px;
    text-align: center;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    box-shadow: var(--glow-warn);
    animation: badge-breathe-warn 2s ease-in-out infinite;
}
.threat-danger {
    background: var(--danger-dim);
    border: 1.5px solid var(--danger);
    color: var(--danger);
    border-radius: 12px;
    padding: 28px 24px;
    text-align: center;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.35rem;
    font-weight: 700;
    letter-spacing: 0.03em;
    box-shadow: var(--glow-danger);
    animation: badge-breathe-danger 1.4s ease-in-out infinite;
}
.threat-idle {
    background: rgba(123, 144, 184, 0.06);
    border: 1.5px solid rgba(123, 144, 184, 0.2);
    color: var(--text-secondary);
    border-radius: 12px;
    padding: 28px 24px;
    text-align: center;
    font-family: 'Space Grotesk', sans-serif;
    font-size: 1.1rem;
    font-weight: 500;
}
.threat-error {
    background: rgba(123, 144, 184, 0.06);
    border: 1.5px solid rgba(255, 45, 85, 0.3);
    color: #FF6B8A;
    border-radius: 12px;
    padding: 20px 24px;
    text-align: center;
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.85rem;
    font-weight: 500;
}

/* Badge breath animations */
@keyframes badge-breathe-safe {
    0%, 100% { box-shadow: 0 0 18px rgba(0, 255, 135, 0.25); }
    50%       { box-shadow: 0 0 36px rgba(0, 255, 135, 0.50); }
}
@keyframes badge-breathe-warn {
    0%, 100% { box-shadow: 0 0 18px rgba(255, 184, 0, 0.25); }
    50%       { box-shadow: 0 0 36px rgba(255, 184, 0, 0.55); }
}
@keyframes badge-breathe-danger {
    0%, 100% { box-shadow: 0 0 24px rgba(255, 45, 85, 0.35); }
    50%       { box-shadow: 0 0 48px rgba(255, 45, 85, 0.70); }
}

/* ── Metric tiles ── */
.metric-row {
    display: grid;
    grid-template-columns: 1fr 1fr;
    gap: 10px;
    margin-top: 18px;
}
.metric-tile {
    background: var(--panel-light);
    border: 1px solid var(--border);
    border-radius: 10px;
    padding: 14px 16px;
    transition: border-color 0.2s;
}
.metric-tile:hover { border-color: var(--border-hot); }
.metric-tile-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.65rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--text-secondary);
    margin-bottom: 4px;
}
.metric-tile-value {
    font-family: 'JetBrains Mono', monospace;
    font-size: 1.05rem;
    font-weight: 700;
    color: var(--text-primary);
}

/* ── Probability arc ── */
.prob-arc-wrap {
    display: flex;
    flex-direction: column;
    align-items: center;
    margin: 10px 0 18px;
}
.prob-arc-svg { width: 180px; height: 100px; }
.prob-arc-number {
    font-family: 'JetBrains Mono', monospace;
    font-size: 2.2rem;
    font-weight: 700;
    color: var(--text-primary);
    text-align: center;
    margin-top: -8px;
    letter-spacing: -0.02em;
}
.prob-arc-label {
    font-family: 'JetBrains Mono', monospace;
    font-size: 0.68rem;
    letter-spacing: 0.16em;
    text-transform: uppercase;
    color: var(--text-secondary);
    text-align: center;
    margin-top: 2px;
}

/* ── Accordion / JSON viewer ── */
.gradio-container .accordion {
    background: var(--panel-light) !important;
    border: 1px solid var(--border) !important;
    border-radius: 10px !important;
    margin-top: 14px;
}
.gradio-container .accordion .label-wrap {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.75rem !important;
    color: var(--text-secondary) !important;
    letter-spacing: 0.1em;
}
.gradio-container code, .gradio-container pre {
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.8rem !important;
    background: var(--abyss) !important;
    color: #7EEAFC !important;
    border-radius: 8px !important;
}

/* ── Textbox (status bar) ── */
.gradio-container textarea,
.gradio-container .scroll-hide {
    background: var(--panel) !important;
    border: 1px solid var(--border) !important;
    border-radius: 8px !important;
    color: var(--text-secondary) !important;
    font-family: 'JetBrains Mono', monospace !important;
    font-size: 0.78rem !important;
}

/* ── Slider output number ── */
.gradio-container .wrap .wrap { background: transparent !important; }
.gradio-container span.value-text {
    font-family: 'JetBrains Mono', monospace !important;
    color: var(--cyan) !important;
    font-weight: 700 !important;
}

/* Markdown inside outputs */
.gradio-container .prose h3 {
    font-family: 'Space Grotesk', sans-serif !important;
    font-size: 1rem !important;
    font-weight: 600 !important;
    color: var(--text-primary) !important;
    margin-top: 16px !important;
    border: none !important;
}
.gradio-container .prose p,
.gradio-container .prose li {
    font-size: 0.85rem !important;
    color: var(--text-secondary) !important;
    line-height: 1.65 !important;
}
.gradio-container .prose code {
    background: rgba(0, 212, 255, 0.08) !important;
    color: var(--cyan) !important;
    padding: 2px 6px !important;
    border-radius: 4px !important;
    font-size: 0.82rem !important;
}

/* ── Divider ── */
.zt-divider {
    height: 1px;
    background: var(--border);
    margin: 20px 0;
}

/* ── Responsive ── */
@media (max-width: 768px) {
    .zt-header-title { font-size: 1.7rem; }
    .metric-row { grid-template-columns: 1fr; }
}

/* ── Reduced motion ── */
@media (prefers-reduced-motion: reduce) {
    *, ::before, ::after { animation: none !important; transition: none !important; }
}
"""


# ─────────────────────────────────────────────────────────────────────────────
# HTML builders
# ─────────────────────────────────────────────────────────────────────────────

HEADER_HTML = """
<div class="zt-header">
  <div class="zt-header-eyebrow">◈ Threat Intelligence Platform &nbsp;·&nbsp; v2.0 &nbsp;·&nbsp; Real-time</div>
  <div class="zt-header-title">Zero-Touch <span>Fraud Detection</span></div>
  <div class="zt-header-sub">
    MLOps pipeline &nbsp;·&nbsp; LightGBM / CatBoost &nbsp;·&nbsp;
    SMOTE balancing &nbsp;·&nbsp; MLflow registry &nbsp;·&nbsp; FastAPI inference
  </div>
</div>
"""

IDLE_BADGE = '<div class="threat-idle">◎ &nbsp; Awaiting transaction data</div>'


def _threat_badge(proba: float, status_text: str) -> str:
    if proba > 0.70:
        return f'<div class="threat-danger">⬡ &nbsp; {status_text}</div>'
    if proba > 0.35:
        return f'<div class="threat-warn">◈ &nbsp; {status_text}</div>'
    return f'<div class="threat-safe">◉ &nbsp; {status_text}</div>'


def _error_badge(msg: str) -> str:
    return f'<div class="threat-error">⚠ &nbsp; {msg}</div>'


def _arc_color(proba: float) -> str:
    if proba > 0.70:
        return "#FF2D55"
    if proba > 0.35:
        return "#FFB800"
    return "#00FF87"


def _prob_arc_html(proba: float) -> str:
    """Renders an SVG semicircle arc gauge for fraud probability."""
    pct     = max(0.0, min(1.0, proba))
    color   = _arc_color(pct)
    # Arc math: semicircle r=80, cx=90, cy=90; circumference of half = π*r ≈ 251.3
    r       = 80
    circum  = 3.14159 * r          # half-circle circumference
    dash    = pct * circum
    gap     = circum - dash
    pct_str = f"{pct * 100:.1f}%"

    return f"""
<div class="prob-arc-wrap">
  <svg class="prob-arc-svg" viewBox="0 0 180 100" xmlns="http://www.w3.org/2000/svg">
    <!-- Track -->
    <path d="M 10 90 A 80 80 0 0 1 170 90"
          fill="none" stroke="rgba(255,255,255,0.07)" stroke-width="10"
          stroke-linecap="round"/>
    <!-- Value arc -->
    <path d="M 10 90 A 80 80 0 0 1 170 90"
          fill="none" stroke="{color}" stroke-width="10"
          stroke-linecap="round"
          stroke-dasharray="{dash:.1f} {gap:.1f}"
          style="filter: drop-shadow(0 0 6px {color}); transition: stroke-dasharray 0.6s ease, stroke 0.4s ease;"/>
    <!-- Glow dot at tip -->
    <circle r="5" fill="{color}"
            style="filter: drop-shadow(0 0 5px {color});">
      <animateMotion dur="0s" fill="freeze">
        <mpath href="#arc-path-{int(pct*100)}"/>
      </animateMotion>
    </circle>
  </svg>
  <div class="prob-arc-number" style="color:{color};">{pct_str}</div>
  <div class="prob-arc-label">Fraud Probability</div>
</div>
"""


def _metric_tiles(res: dict) -> str:
    risk    = res.get("risk_level", "—")
    status  = res.get("status", "—")
    source  = res.get("model_source", "—")
    fraud_l = res.get("is_fraud", "—")

    risk_color = {"HIGH": "#FF2D55", "MEDIUM": "#FFB800", "LOW": "#00FF87"}.get(risk, "#7B90B8")
    label_color = "#FF2D55" if fraud_l == 1 else "#00FF87"
    label_text  = "FRAUD" if fraud_l == 1 else "LEGITIMATE"

    short_source = source.split("/")[-1] if "/" in source else source

    return f"""
<div class="metric-row">
  <div class="metric-tile">
    <div class="metric-tile-label">Risk Level</div>
    <div class="metric-tile-value" style="color:{risk_color};">{risk}</div>
  </div>
  <div class="metric-tile">
    <div class="metric-tile-label">Classification</div>
    <div class="metric-tile-value" style="color:{label_color};">{label_text}</div>
  </div>
  <div class="metric-tile">
    <div class="metric-tile-label">Decision</div>
    <div class="metric-tile-value" style="font-size:0.78rem;">{status}</div>
  </div>
  <div class="metric-tile">
    <div class="metric-tile-label">Model</div>
    <div class="metric-tile-value" style="font-size:0.72rem; color:#7B90B8;">{short_source}</div>
  </div>
</div>
"""


# ─────────────────────────────────────────────────────────────────────────────
# Backend communication
# ─────────────────────────────────────────────────────────────────────────────

def check_api_status() -> str:
    try:
        r = requests.get(HEALTH_URL, timeout=3)
        if r.status_code == 200:
            d = r.json()
            return (
                f"● ONLINE  |  model={d.get('model_status','?')}"
                f"  |  uri={d.get('model_uri','?')}"
            )
        return f"◑ API responded HTTP {r.status_code}"
    except requests.exceptions.ConnectionError:
        return f"● OFFLINE  —  start server: python api/main.py"
    except requests.exceptions.Timeout:
        return "◑ TIMEOUT  —  server may be starting"
    except Exception as exc:
        return f"⚠ ERROR: {exc}"


def send_prediction_request(
    amount: float,
    distance: float,
    time_of_day: float,
    user_age: int,
    trust_score: float,
    velocity: int,
) -> tuple[str, str, str, str]:
    """
    Returns (badge_html, arc_html, metrics_html, raw_json).
    Four outputs mapped to four Gradio components.
    """
    payload = {
        "amount":               float(amount),
        "location_distance":    float(distance),
        "time_of_day":          float(time_of_day),
        "user_age":             int(user_age),
        "device_trust_score":   float(trust_score),
        "transaction_velocity": int(velocity),
    }
    logger.info("Predict request | %s", payload)

    try:
        resp = requests.post(API_URL, json=payload, timeout=15)
    except requests.exceptions.ConnectionError:
        msg = f"Cannot reach API at {API_URL}. Is the server running?"
        logger.error(msg)
        return _error_badge(msg), _prob_arc_html(0.0), "", "{}"
    except requests.exceptions.Timeout:
        msg = "Request timed out (>15 s). Model may be cold-starting — retry."
        logger.warning(msg)
        return _error_badge(msg), _prob_arc_html(0.0), "", "{}"
    except Exception as exc:
        logger.error("Unexpected error: %s", exc)
        return _error_badge(str(exc)), _prob_arc_html(0.0), "", "{}"

    if resp.status_code != 200:
        try:
            detail = resp.json().get("detail", resp.text)
        except Exception:
            detail = resp.text
        msg = f"API Error {resp.status_code}: {detail}"
        logger.warning(msg)
        return _error_badge(msg), _prob_arc_html(0.0), "", "{}"

    res   = resp.json()
    proba = res.get("fraud_probability", 0.0)
    stxt  = res.get("status", "UNKNOWN")

    logger.info("Result | proba=%.4f | risk=%s", proba, res.get("risk_level"))

    badge   = _threat_badge(proba, stxt)
    arc     = _prob_arc_html(proba)
    metrics = _metric_tiles(res)
    raw     = json.dumps(res, indent=2)

    return badge, arc, metrics, raw


# ─────────────────────────────────────────────────────────────────────────────
# Presets
# ─────────────────────────────────────────────────────────────────────────────

def load_safe_preset():
    return 28.50, 1.2, 14.5, 42, 0.95, 2

def load_fraud_preset():
    return 1850.00, 480.5, 3.2, 29, 0.08, 9


# ─────────────────────────────────────────────────────────────────────────────
# UI
# ─────────────────────────────────────────────────────────────────────────────

def build_ui() -> gr.Blocks:
    with gr.Blocks(css=ELITE_CSS, title="Zero-Touch Fraud Intelligence") as demo:

        # ── Header ────────────────────────────────────────────────────────────
        gr.HTML(HEADER_HTML)

        # ── Status bar ────────────────────────────────────────────────────────
        with gr.Row():
            with gr.Column(scale=9):
                status_box = gr.Textbox(
                    value=check_api_status,
                    label="System Status",
                    interactive=False,
                    max_lines=1,
                )
            with gr.Column(scale=1, min_width=90):
                refresh_btn = gr.Button("⟳ Refresh", elem_classes=["btn-preset"])
        refresh_btn.click(fn=check_api_status, outputs=[status_box])

        # ── Main two-column layout ────────────────────────────────────────────
        with gr.Row(equal_height=False):

            # ── LEFT: Transaction input form ──────────────────────────────────
            with gr.Column(scale=5):
                gr.HTML('<div class="zt-panel-label">◈ &nbsp; Transaction Parameters</div>')

                with gr.Row():
                    preset_safe  = gr.Button("◉ &nbsp;Load Safe Sample",  elem_classes=["btn-preset"])
                    preset_fraud = gr.Button("⬡ &nbsp;Load Fraud Sample", elem_classes=["btn-preset"])

                gr.HTML('<div class="zt-divider"></div>')

                amount_in   = gr.Number(
                    label="Transaction Amount (USD)",
                    value=45.00, precision=2,
                )
                distance_in = gr.Slider(
                    label="Distance from Home Address (km)",
                    minimum=0.0, maximum=1000.0, value=5.5, step=0.5,
                )
                time_in     = gr.Slider(
                    label="Hour of Transaction (0 – 24)",
                    minimum=0.0, maximum=24.0, value=13.5, step=0.1,
                )
                age_in      = gr.Slider(
                    label="Customer Age (years)",
                    minimum=18, maximum=120, value=35, step=1,
                )
                trust_in    = gr.Slider(
                    label="Device Trust Score (0 = untrusted · 1 = trusted)",
                    minimum=0.0, maximum=1.0, value=0.88, step=0.01,
                )
                velocity_in = gr.Slider(
                    label="Transaction Velocity — past 24 h count",
                    minimum=1, maximum=500, value=2, step=1,
                )

                gr.HTML('<div class="zt-divider"></div>')

                analyze_btn = gr.Button(
                    "◈ &nbsp; Run Threat Analysis",
                    elem_classes=["btn-analyze"],
                )

            # ── RIGHT: Threat assessment output ──────────────────────────────
            with gr.Column(scale=5):
                gr.HTML('<div class="zt-panel-label">⬡ &nbsp; Live Threat Assessment</div>')

                # Threat badge
                badge_out = gr.HTML(value=IDLE_BADGE)

                # Semicircle arc gauge
                arc_out = gr.HTML(value=_prob_arc_html(0.0))

                # 2×2 metric tiles
                metrics_out = gr.HTML(value="")

                # Collapsible raw JSON
                with gr.Accordion("◎  Raw API Response (JSON)", open=False):
                    json_out = gr.Code(language="json", label="")

        # ── Wire presets ──────────────────────────────────────────────────────
        field_outputs = [
            amount_in, distance_in, time_in,
            age_in, trust_in, velocity_in,
        ]
        preset_safe.click(fn=load_safe_preset,   outputs=field_outputs)
        preset_fraud.click(fn=load_fraud_preset, outputs=field_outputs)

        # ── Wire analyze ──────────────────────────────────────────────────────
        analyze_btn.click(
            fn=send_prediction_request,
            inputs=field_outputs,
            outputs=[badge_out, arc_out, metrics_out, json_out],
        )

    return demo


# ─────────────────────────────────────────────────────────────────────────────
# Dev entrypoint
# ─────────────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    ui = build_ui()
    ui.launch(
        server_name=os.getenv("GRADIO_HOST", "127.0.0.1"),
        server_port=int(os.getenv("GRADIO_PORT", "7860")),
        share=False,
    )