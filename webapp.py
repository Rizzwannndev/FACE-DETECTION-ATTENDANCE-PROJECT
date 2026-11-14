import streamlit as st
import pandas as pd
import os
from datetime import datetime

BASE_DIR = os.path.dirname(__file__)
ATTENDANCE_DIR = os.path.join(BASE_DIR, "Attendance")

st.set_page_config(
    page_title="Attendance Dashboard",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    html, body, [class*="css"], .stApp {
        font-family: 'Inter', sans-serif !important;
    }

    .stApp {
        background: #0d1117 !important;
    }

    .block-container {
        padding: 3rem 3rem 4rem 3rem !important;
        max-width: 1280px !important;
    }

    #MainMenu, footer, header { visibility: hidden; }

    /* ── Top bar ── */
    .topbar-eyebrow {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1.4px;
        text-transform: uppercase;
        color: #6366f1;
        margin-bottom: 6px;
        animation: fadeDown 0.4s cubic-bezier(.22,1,.36,1) both;
    }

    .topbar-title {
        font-size: 30px;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: -0.8px;
        line-height: 1;
        margin: 0;
        animation: fadeDown 0.45s cubic-bezier(.22,1,.36,1) 0.04s both;
    }

    .topbar-date {
        margin-top: 9px;
        font-size: 13px;
        color: #475569;
        display: flex;
        align-items: center;
        gap: 8px;
        animation: fadeDown 0.45s cubic-bezier(.22,1,.36,1) 0.08s both;
    }

    .live-badge {
        display: inline-flex;
        align-items: center;
        gap: 5px;
        background: rgba(34,197,94,0.1);
        border: 1px solid rgba(34,197,94,0.22);
        border-radius: 20px;
        padding: 3px 9px;
        font-size: 11px;
        font-weight: 600;
        color: #22c55e;
    }

    .live-dot {
        width: 6px;
        height: 6px;
        border-radius: 50%;
        background: #22c55e;
        animation: pulse 2.2s ease infinite;
    }

    /* ── Metric cards ── */
    .metric-card {
        position: relative;
        background: #161b27;
        border: 1px solid #1e2738;
        border-radius: 16px;
        padding: 24px 26px;
        overflow: hidden;
        transition: border-color 0.25s ease, transform 0.25s ease, box-shadow 0.25s ease;
        animation: fadeUp 0.5s cubic-bezier(.22,1,.36,1) both;
    }

    .metric-card::after {
        content: '';
        position: absolute;
        top: 0; left: 0; right: 0;
        height: 2px;
        border-radius: 16px 16px 0 0;
        opacity: 0;
        transition: opacity 0.25s ease;
    }

    .metric-card:hover {
        border-color: #2e3d5c;
        transform: translateY(-3px);
        box-shadow: 0 12px 32px rgba(0,0,0,0.3);
    }

    .metric-card:hover::after { opacity: 1; }

    .card-entries::after  { background: linear-gradient(90deg, #6366f1, #818cf8); }
    .card-students::after { background: linear-gradient(90deg, #0ea5e9, #38bdf8); }
    .card-last::after     { background: linear-gradient(90deg, #10b981, #34d399); }

    .card-entries  { animation-delay: 0.14s; }
    .card-students { animation-delay: 0.20s; }
    .card-last     { animation-delay: 0.26s; }

    .metric-icon-wrap {
        width: 38px;
        height: 38px;
        border-radius: 10px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 16px;
        margin-bottom: 18px;
    }

    .icon-indigo  { background: rgba(99,102,241,0.15); }
    .icon-sky     { background: rgba(14,165,233,0.15); }
    .icon-emerald { background: rgba(16,185,129,0.15); }

    .metric-label {
        font-size: 11px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #475569;
        margin-bottom: 8px;
    }

    .metric-value {
        font-size: 38px;
        font-weight: 700;
        color: #f1f5f9;
        letter-spacing: -1.5px;
        line-height: 1;
    }

    .metric-value-sm {
        font-size: 20px;
        font-weight: 600;
        color: #e2e8f0;
        letter-spacing: -0.3px;
        line-height: 1.35;
        padding-top: 4px;
    }

    /* ── Divider ── */
    .divider {
        height: 1px;
        background: #1a2130;
        margin: 2rem 0 1.6rem;
        animation: fadeUp 0.5s ease 0.28s both;
    }

    /* ── Section header ── */
    .section-header {
        display: flex;
        align-items: center;
        justify-content: space-between;
        margin-bottom: 12px;
        animation: fadeUp 0.5s cubic-bezier(.22,1,.36,1) 0.3s both;
    }

    .section-title {
        font-size: 12px;
        font-weight: 600;
        letter-spacing: 1px;
        text-transform: uppercase;
        color: #475569;
    }

    .record-pill {
        font-size: 12px;
        color: #6366f1;
        background: rgba(99,102,241,0.1);
        border: 1px solid rgba(99,102,241,0.2);
        border-radius: 20px;
        padding: 3px 11px;
        font-weight: 500;
    }

    /* ── Search ── */
    div[data-testid="stTextInput"] {
        animation: fadeUp 0.5s cubic-bezier(.22,1,.36,1) 0.33s both;
    }

    div[data-testid="stTextInput"] > div > input {
        background: #161b27 !important;
        border: 1px solid #1e2738 !important;
        border-radius: 12px !important;
        color: #e2e8f0 !important;
        padding: 11px 16px !important;
        font-size: 14px !important;
        font-family: 'Inter', sans-serif !important;
        transition: border-color 0.2s ease, box-shadow 0.2s ease !important;
    }

    div[data-testid="stTextInput"] > div > input::placeholder { color: #2e3d5c !important; }

    div[data-testid="stTextInput"] > div > input:focus {
        border-color: #6366f1 !important;
        box-shadow: 0 0 0 3px rgba(99,102,241,0.14) !important;
        outline: none !important;
    }

    /* ── Dataframe ── */
    div[data-testid="stDataFrame"] {
        border-radius: 14px !important;
        overflow: hidden !important;
        border: 1px solid #1e2738 !important;
        animation: fadeUp 0.5s cubic-bezier(.22,1,.36,1) 0.37s both;
    }

    /* ── Refresh button ── */
    div[data-testid="stButton"] > button {
        background: #6366f1 !important;
        color: #fff !important;
        border: none !important;
        border-radius: 10px !important;
        padding: 10px 22px !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        font-family: 'Inter', sans-serif !important;
        letter-spacing: 0.2px;
        transition: background 0.2s ease, transform 0.15s ease, box-shadow 0.2s ease !important;
        animation: fadeDown 0.45s cubic-bezier(.22,1,.36,1) 0.12s both;
    }

    div[data-testid="stButton"] > button:hover {
        background: #4f46e5 !important;
        transform: translateY(-1px) !important;
        box-shadow: 0 4px 18px rgba(99,102,241,0.4) !important;
    }

    div[data-testid="stButton"] > button:active {
        transform: scale(0.97) !important;
        box-shadow: none !important;
    }

    /* ── Empty state ── */
    .empty-state {
        background: #161b27;
        border: 1px dashed #1e2738;
        border-radius: 16px;
        padding: 72px 24px;
        text-align: center;
        animation: fadeUp 0.5s ease both;
    }

    .empty-emoji { font-size: 46px; margin-bottom: 18px; }
    .empty-title { font-size: 16px; font-weight: 600; color: #64748b; margin-bottom: 8px; }
    .empty-sub   { font-size: 13px; color: #334155; }

    /* ── Footer ── */
    .footer {
        text-align: center;
        font-size: 12px;
        color: #1e2738;
        margin-top: 2.5rem;
        animation: fadeUp 0.5s ease 0.45s both;
    }

    /* ── Keyframes ── */
    @keyframes fadeDown {
        from { opacity: 0; transform: translateY(-12px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes fadeUp {
        from { opacity: 0; transform: translateY(10px); }
        to   { opacity: 1; transform: translateY(0); }
    }

    @keyframes pulse {
        0%, 100% { opacity: 1;   transform: scale(1); }
        50%       { opacity: 0.3; transform: scale(0.75); }
    }
</style>
""", unsafe_allow_html=True)

today = datetime.now().strftime("%d-%m-%Y")
today_display = datetime.now().strftime("%A, %d %B %Y")
file_path = os.path.join(ATTENDANCE_DIR, f"Attendance_{today}.csv")

# ── Header row ──
col_left, col_right = st.columns([5, 1])
with col_left:
    st.markdown(f"""
    <div class="topbar-eyebrow">Academic Management</div>
    <div class="topbar-date">
        {today_display}
        &nbsp;<span class="live-badge"><span class="live-dot"></span>Live</span>
    </div>
    """, unsafe_allow_html=True)

    st.title("📋 Attendance Monitoring")
with col_right:
    st.markdown("<div style='padding-top:22px'>", unsafe_allow_html=True)
    st.button("↻  Refresh")
    st.markdown("</div>", unsafe_allow_html=True)

st.markdown("<div style='height:28px'></div>", unsafe_allow_html=True)

# ── Content ──
if os.path.exists(file_path):
    df = pd.read_csv(file_path)
    total_entries   = len(df)
    unique_students = df["Name of Student"].nunique() if "Name of Student" in df.columns else "—"
    last_entry      = df.iloc[-1]["Name of Student"] if total_entries > 0 and "Name of Student" in df.columns else "—"

    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown(f"""
        <div class="metric-card card-entries">
            <div class="metric-icon-wrap icon-indigo">📋</div>
            <div class="metric-label">Total Entries</div>
            <div class="metric-value">{total_entries}</div>
        </div>
        """, unsafe_allow_html=True)
    with c2:
        st.markdown(f"""
        <div class="metric-card card-students">
            <div class="metric-icon-wrap icon-sky">👤</div>
            <div class="metric-label">Unique Students</div>
            <div class="metric-value">{unique_students}</div>
        </div>
        """, unsafe_allow_html=True)
    with c3:
        st.markdown(f"""
        <div class="metric-card card-last">
            <div class="metric-icon-wrap icon-emerald">🕒</div>
            <div class="metric-label">Last Marked</div>
            <div class="metric-value-sm">{last_entry}</div>
        </div>
        """, unsafe_allow_html=True)

    st.markdown('<div class="divider"></div>', unsafe_allow_html=True)

    st.markdown(f"""
    <div class="section-header">
        <span class="section-title">Records</span>
        <span class="record-pill">{total_entries} entries today</span>
    </div>
    """, unsafe_allow_html=True)

    search = st.text_input("", placeholder="Search by student name…", label_visibility="collapsed")
    filtered = df[df["Name of Student"].str.contains(search, case=False, na=False)] if search and "Name of Student" in df.columns else df

    st.markdown("<div style='height:6px'></div>", unsafe_allow_html=True)
    st.dataframe(filtered, use_container_width=True, height=400, hide_index=True)

else:
    st.markdown("""
    <div class="empty-state">
        <div class="empty-emoji">📭</div>
        <div class="empty-title">No attendance recorded for today</div>
        <div class="empty-sub">Records will appear here once students are marked present.</div>
    </div>
    """, unsafe_allow_html=True)

st.markdown('<div class="footer">◦ &nbsp; Auto-updates on refresh &nbsp; ◦ &nbsp; Data stored locally &nbsp; ◦</div>', unsafe_allow_html=True)