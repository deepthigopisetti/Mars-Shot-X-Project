import os
import json
from datetime import datetime
import torch
import timm
import pandas as pd
from PIL import Image
import streamlit as st
from torchvision import transforms
from src.summarizer import generate_summary

st.set_page_config(
    page_title="NeuroScan AI | Brain MRI Helper",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# Clean Single-Page Scroll Web App Theme + Split-Card Auth + Elegant Dashboard
# Primary Blue: #2F7CF6 | Sky Banner: #E8F3FF | Dark Footer/Text: #0B1120
st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html {
        scroll-behavior: smooth;
    }
    html, body, [class*="css"] {
        font-family: 'Inter', sans-serif;
        color: #0B1120;
        font-size: 16px;
    }
    .stApp {
        background-color: #FFFFFF;
    }
    #MainMenu, footer, header, section[data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
        visibility: hidden !important;
    }
    .block-container {
        padding-top: 0.85rem;
        padding-bottom: 2.2rem;
        padding-left: 3rem;
        padding-right: 3rem;
        max-width: 100%;
    }

    /* Sticky Top Navbar */
    .top-navbar {
        display: flex;
        justify-content: space-between;
        align-items: center;
        padding: 12px 4px;
        border-bottom: 1px solid #E2E8F0;
        margin-bottom: 16px;
        background-color: #FFFFFF;
    }
    .brand-wrap {
        display: flex;
        align-items: center;
        gap: 10px;
    }
    .brand-text {
        font-size: 24px;
        font-weight: 800;
        color: #0B1120;
        letter-spacing: -0.4px;
    }
    .brand-dot {
        color: #2F7CF6;
    }
    .nav-links {
        display: flex;
        align-items: center;
        gap: 28px;
    }
    .nav-link {
        text-decoration: none !important;
        color: #334155 !important;
        font-size: 15px;
        font-weight: 600;
        transition: color 0.15s ease;
    }
    .nav-link:hover {
        color: #2F7CF6 !important;
    }

    /* Compact, Balanced Pill Buttons (Primary & Secondary) */
    div.stButton > button {
        border-radius: 999px !important;
        min-height: 36px !important;
        height: auto !important;
        padding: 0.38rem 1.25rem !important;
        font-family: 'Inter', sans-serif !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        letter-spacing: 0.1px !important;
        transition: all 0.18s ease-in-out !important;
        display: inline-flex !important;
        align-items: center !important;
        justify-content: center !important;
    }
    div.stButton > button[kind="primary"] {
        background-color: #2F7CF6 !important;
        color: #FFFFFF !important;
        border: 1.5px solid #2F7CF6 !important;
        box-shadow: 0 3px 10px rgba(47, 124, 246, 0.24) !important;
    }
    div.stButton > button[kind="primary"]:hover {
        background-color: #1D68DF !important;
        border-color: #1D68DF !important;
        box-shadow: 0 5px 14px rgba(29, 104, 223, 0.30) !important;
        transform: translateY(-1px) !important;
    }
    div.stButton > button[kind="secondary"] {
        background-color: #F8FBFF !important;
        color: #1E293B !important;
        border: 1.5px solid #DBEAFE !important;
        font-weight: 600 !important;
        box-shadow: 0 1px 4px rgba(15, 23, 42, 0.04) !important;
    }
    div.stButton > button[kind="secondary"]:hover {
        background-color: #E8F3FF !important;
        color: #2F7CF6 !important;
        border-color: #2F7CF6 !important;
        transform: translateY(-1px) !important;
    }
    div.stDownloadButton > button {
        border-radius: 999px !important;
        min-height: 36px !important;
        height: auto !important;
        padding: 0.38rem 1.25rem !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        transition: all 0.18s ease-in-out !important;
    }

    /* Force Blue Theme on Log In / Create Account Buttons */
    div.stFormSubmitButton > button,
    div[data-testid="stFormSubmitButton"] > button,
    div[data-testid="stBaseButton-primaryFormSubmit"] {
        background-color: #2F7CF6 !important;
        color: #FFFFFF !important;
        border: 1.5px solid #2F7CF6 !important;
        border-radius: 999px !important;
        min-height: 40px !important;
        padding: 0.45rem 1.4rem !important;
        font-size: 14px !important;
        font-weight: 600 !important;
        box-shadow: 0 4px 12px rgba(47, 124, 246, 0.25) !important;
        transition: all 0.18s ease-in-out !important;
    }
    div.stFormSubmitButton > button:hover,
    div[data-testid="stFormSubmitButton"] > button:hover,
    div[data-testid="stBaseButton-primaryFormSubmit"]:hover {
        background-color: #1D68DF !important;
        border-color: #1D68DF !important;
    }

    /* Clean Rounded Form Inputs */
    div[data-testid="stTextInput"] input {
        border-radius: 10px !important;
        border: 1.5px solid #CBD5E1 !important;
        background-color: #F8FBFF !important;
        padding: 0.5rem 0.85rem !important;
        font-size: 14px !important;
        color: #0B1120 !important;
    }
    div[data-testid="stTextInput"] input:focus {
        border-color: #2F7CF6 !important;
        background-color: #FFFFFF !important;
        box-shadow: 0 0 0 3px rgba(47, 124, 246, 0.15) !important;
    }

    /* Force Blue Checkbox */
    div[data-testid="stCheckbox"] {
        padding: 6px 2px 4px 2px !important;
    }
    div[data-testid="stCheckbox"] label span {
        font-size: 14px !important;
        color: #334155 !important;
        font-weight: 500 !important;
    }
    div[data-testid="stCheckbox"] label span[data-baseweb="checkbox"] > span,
    div[data-testid="stCheckbox"] input:checked + div {
        background-color: #2F7CF6 !important;
        border-color: #2F7CF6 !important;
    }
    div[data-testid="stCheckbox"] input[type="checkbox"] {
        accent-color: #2F7CF6 !important;
        width: 17px !important;
        height: 17px !important;
        cursor: pointer !important;
    }

    /* Force Blue Active Tab & Underline */
    div[data-testid="stTabs"] button[role="tab"] {
        font-size: 15px !important;
        font-weight: 600 !important;
        color: #64748B !important;
        padding: 8px 20px !important;
    }
    div[data-testid="stTabs"] button[aria-selected="true"],
    div[data-testid="stTabs"] button[aria-selected="true"] p {
        color: #2F7CF6 !important;
        border-bottom-color: #2F7CF6 !important;
    }
    div[data-baseweb="tab-highlight"] {
        background-color: #2F7CF6 !important;
    }

    /* Split-Card Auth Layout */
    .auth-left-panel {
        background: linear-gradient(145deg, #2F7CF6 0%, #1D68DF 55%, #1E40AF 100%);
        border-radius: 20px;
        padding: 44px 36px;
        color: #FFFFFF;
        min-height: 490px;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
        box-shadow: 0 12px 32px rgba(47, 124, 246, 0.22);
    }
    .auth-left-kicker {
        font-size: 16px;
        font-weight: 500;
        opacity: 0.9;
        margin-bottom: 4px;
    }
    .auth-left-title {
        font-size: 32px;
        font-weight: 800;
        line-height: 1.15;
        margin: 0 0 24px 0;
        color: #FFFFFF;
    }
    .auth-preview-card {
        background: rgba(255, 255, 255, 0.14);
        border: 1px solid rgba(255, 255, 255, 0.28);
        border-radius: 16px;
        padding: 20px;
        backdrop-filter: blur(8px);
        margin: 8px 0 24px 0;
    }
    .auth-preview-row {
        display: flex;
        align-items: center;
        gap: 12px;
        margin-bottom: 12px;
    }
    .auth-preview-row:last-child {
        margin-bottom: 0;
    }
    .auth-dot-icon {
        width: 34px;
        height: 34px;
        border-radius: 10px;
        background: rgba(255, 255, 255, 0.22);
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 15px;
        font-weight: 700;
        color: #FFFFFF;
        flex-shrink: 0;
    }
    .auth-preview-text {
        font-size: 14px;
        font-weight: 500;
        color: #F8FAFC;
        line-height: 1.35;
    }
    .auth-left-foot {
        font-size: 13px;
        color: rgba(255, 255, 255, 0.85);
        line-height: 1.5;
    }
    .auth-right-logo {
        display: flex;
        align-items: center;
        justify-content: center;
        gap: 10px;
        margin: 6px 0 18px 0;
    }
    .auth-pill-input div[data-testid="stTextInput"] input {
        border-radius: 999px !important;
        padding: 0.55rem 1.1rem !important;
        border: 1.5px solid #93C5FD !important;
        background-color: #FFFFFF !important;
    }
    .auth-pill-input div[data-testid="stTextInput"] input:focus {
        border-color: #2F7CF6 !important;
        box-shadow: 0 0 0 3px rgba(47, 124, 246, 0.16) !important;
    }
    .auth-pill-input div[data-testid="stForm"] {
        border: none !important;
        box-shadow: none !important;
        padding: 6px 4px 0 4px !important;
        background: transparent !important;
    }

    /* Hero Section */
    .hero-box {
        background: linear-gradient(135deg, #E8F3FF 0%, #F4F9FF 60%, #DCEEFF 100%);
        border-radius: 18px;
        padding: 64px 52px;
        margin: 8px 0 32px 0;
        border: 1px solid #D6E8FF;
    }
    .eyebrow {
        font-size: 13px;
        font-weight: 700;
        color: #2F7CF6;
        letter-spacing: 1.5px;
        text-transform: uppercase;
        margin-bottom: 14px;
    }
    .hero-title {
        font-size: 52px;
        font-weight: 800;
        line-height: 1.1;
        color: #0B1120;
        margin-bottom: 18px;
        letter-spacing: -1.2px;
    }
    .hero-title span {
        color: #2F7CF6;
    }
    .hero-sub {
        font-size: 18px;
        color: #475569;
        line-height: 1.65;
        max-width: 720px;
        margin-bottom: 8px;
    }

    /* Section Headings */
    .section-anchor {
        padding-top: 48px;
        padding-bottom: 20px;
    }
    .section-heading {
        font-size: 32px;
        font-weight: 800;
        color: #0B1120;
        margin: 0 0 10px 0;
        letter-spacing: -0.5px;
    }

    /* Page Banner */
    .page-banner {
        background: linear-gradient(135deg, #E8F3FF 0%, #F0F7FF 100%);
        border-radius: 14px;
        padding: 36px 32px;
        text-align: center;
        margin: 20px 0 26px 0;
        border: 1px solid #D6E8FF;
    }
    .page-banner h2 {
        font-size: 34px;
        font-weight: 800;
        color: #0B1120;
        margin: 0 0 8px 0;
    }
    .page-banner p {
        font-size: 16px;
        color: #475569;
        margin: 0;
    }

    /* Elegant Cards & KPIs */
    .web-card {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 24px;
        margin-bottom: 16px;
        box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04);
    }
    .web-card h3 {
        font-size: 19px;
        font-weight: 700;
        color: #0B1120;
        margin: 0 0 10px 0;
    }
    .web-card p {
        font-size: 15px;
        color: #475569;
        line-height: 1.65;
        margin: 0;
    }

    /* Elegant Dashboard KPI Cards */
    .kpi-card {
        background: linear-gradient(180deg, #FFFFFF 0%, #F8FBFF 100%);
        border: 1px solid #E2E8F0;
        border-left: 4px solid #2F7CF6;
        border-radius: 14px;
        padding: 20px 22px;
        margin-bottom: 16px;
        box-shadow: 0 4px 14px rgba(47, 124, 246, 0.05);
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .kpi-card:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 18px rgba(47, 124, 246, 0.09);
    }
    .kpi-card-alert {
        border-left: 4px solid #DC2626 !important;
        background: linear-gradient(180deg, #FFFFFF 0%, #FEF2F2 100%) !important;
    }
    .kpi-label {
        font-size: 13px;
        color: #64748B;
        font-weight: 600;
        text-transform: uppercase;
        letter-spacing: 0.4px;
        margin-bottom: 6px;
    }
    .kpi-value {
        font-size: 30px;
        font-weight: 800;
        color: #0B1120;
        line-height: 1.1;
    }
    .kpi-sub {
        font-size: 13px;
        font-weight: 600;
        color: #2F7CF6;
        margin-left: 6px;
    }

    /* Elegant Empty State Card */
    .empty-state-card {
        background: linear-gradient(180deg, #F8FBFF 0%, #FFFFFF 100%);
        border: 1.5px dashed #BFDBFE;
        border-radius: 16px;
        padding: 64px 28px;
        text-align: center;
        margin-top: 8px;
    }
    .empty-icon-circle {
        width: 56px;
        height: 56px;
        border-radius: 50%;
        background-color: #E8F3FF;
        color: #2F7CF6;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 24px;
        font-weight: 700;
        margin-bottom: 14px;
        box-shadow: 0 4px 12px rgba(47, 124, 246, 0.12);
    }
    .empty-title {
        font-size: 19px;
        font-weight: 700;
        color: #0B1120;
        margin-bottom: 6px;
    }
    .empty-desc {
        font-size: 15px;
        color: #64748B;
        max-width: 480px;
        margin: 0 auto;
        line-height: 1.6;
    }

    /* Workspace Header Bar & Badges */
    .topbar {
        background: linear-gradient(90deg, #E8F3FF 0%, #F4F9FF 100%);
        border: 1px solid #D6E8FF;
        border-radius: 14px;
        padding: 14px 20px;
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin: 8px 0 18px 0;
        font-size: 15px;
        box-shadow: 0 2px 10px rgba(47, 124, 246, 0.05);
    }
    .sec-header {
        font-size: 13px;
        font-weight: 700;
        color: #2F7CF6;
        letter-spacing: 0.6px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .pill-ok {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1D4ED8;
        border: 1px solid #93C5FD;
        border-radius: 999px;
        padding: 4px 14px;
        font-size: 13px;
        font-weight: 600;
    }
    .pill-alert {
        display: inline-block;
        background-color: #FEE2E2;
        color: #B91C1C;
        border: 1px solid #FCA5A5;
        border-radius: 999px;
        padding: 4px 14px;
        font-size: 13px;
        font-weight: 600;
    }
    .badge-ok {
        display: inline-block;
        background-color: #DBEAFE;
        color: #1D4ED8;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 13px;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-alert {
        display: inline-block;
        background-color: #FEE2E2;
        color: #B91C1C;
        border-radius: 6px;
        padding: 4px 10px;
        font-size: 13px;
        font-weight: 600;
        margin-right: 6px;
    }
    .badge-info {
        display: inline-block;
        background-color: #F1F5F9;
        color: #334155;
        border-radius: 5px;
        padding: 4px 10px;
        font-size: 13px;
        font-weight: 500;
    }
    .amber-banner {
        background-color: #FEF3C7;
        border: 1px solid #F59E0B;
        color: #92400E;
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .blue-banner {
        background-color: #E8F3FF;
        border: 1px solid #93C5FD;
        color: #1D4ED8;
        border-radius: 10px;
        padding: 10px 14px;
        font-size: 13px;
        font-weight: 600;
        margin-bottom: 10px;
    }
    .notice-box {
        background-color: #FFFBEB;
        border: 1px solid #FCD34D;
        border-radius: 10px;
        padding: 11px 14px;
        font-size: 13px;
        color: #78350F;
        margin: 10px 0 14px 0;
    }

    /* Elegant File Uploader */
    [data-testid="stFileUploader"] section {
        background-color: #F8FBFF !important;
        border: 1.5px dashed #93C5FD !important;
        border-radius: 14px !important;
        padding: 16px 20px !important;
        transition: border-color 0.15s ease, background-color 0.15s ease !important;
    }
    [data-testid="stFileUploader"] section:hover {
        border-color: #2F7CF6 !important;
        background-color: #EFF6FF !important;
    }
    [data-testid="stFileUploader"] button {
        background-color: #2F7CF6 !important;
        color: #FFFFFF !important;
        border: none !important;
        border-radius: 999px !important;
        padding: 0.4rem 1.25rem !important;
        font-size: 13px !important;
        font-weight: 600 !important;
        box-shadow: 0 2px 8px rgba(47, 124, 246, 0.22) !important;
    }

    /* Dark Footer (Landing Page Only) */
    .dark-footer {
        background-color: #0B1120;
        color: #CBD5E1;
        border-radius: 16px 16px 0 0;
        padding: 40px 48px 26px 48px;
        margin-top: 56px;
    }
    .footer-title {
        font-size: 14px;
        font-weight: 700;
        color: #FFFFFF;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        margin-bottom: 10px;
    }
    .footer-text {
        font-size: 14px;
        color: #94A3B8;
        line-height: 1.7;
    }
    .footer-bottom {
        border-top: 1px solid #1E293B;
        margin-top: 24px;
        padding-top: 16px;
        font-size: 13px;
        color: #94A3B8;
        text-align: center;
    }
    .section-divider {
        border-bottom: 1px solid #E2E8F0;
        margin: 18px 0 20px 0;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

MODEL_PATH = os.path.join("models", "mri_mobilenetv3.pth")
SPLIT_PATH = os.path.join("models", "split_info.json")
HISTORY_PATH = os.path.join("models", "report_history.json")
USERS_PATH = os.path.join("models", "users.json")

DEFAULT_USERS = {
    "radiologist": {"password": "mri2026", "name": "Dr. Radiologist"},
    "admin": {"password": "admin123", "name": "Admin Reviewer"},
}


# -------------------- HELPERS --------------------
def load_users():
    if os.path.exists(USERS_PATH):
        try:
            with open(USERS_PATH, "r", encoding="utf-8") as f:
                data = json.load(f)
                merged = dict(DEFAULT_USERS)
                merged.update(data)
                return merged
        except Exception:
            pass
    return dict(DEFAULT_USERS)


def save_user(username: str, password: str, full_name: str):
    os.makedirs("models", exist_ok=True)
    users = load_users()
    users[username] = {"password": password, "name": full_name}
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


def load_all_history():
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def load_user_history(username: str):
    """Return ONLY the reports belonging to the currently logged-in user."""
    all_hist = load_all_history()
    if not username:
        return []
    return [h for h in all_hist if h.get("owner") == username]


def save_report_entry(entry: dict):
    os.makedirs("models", exist_ok=True)
    all_hist = load_all_history()
    all_hist.insert(0, entry)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(all_hist, f, indent=2)


def clear_user_history(username: str):
    """Delete ONLY the logged-in user's reports; keep other users' data intact."""
    if os.path.exists(HISTORY_PATH):
        all_hist = load_all_history()
        remaining = [h for h in all_hist if h.get("owner") != username]
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(remaining, f, indent=2)


def reset_workspace_state():
    """Clear previous user's active scan, draft summary, and selection."""
    for key in ["active_idx", "case_sig", "summary_text"]:
        st.session_state.pop(key, None)


@st.cache_resource
def load_model():
    classes = ["glioma", "meningioma", "notumor", "pituitary"]
    if os.path.exists(SPLIT_PATH):
        with open(SPLIT_PATH) as f:
            classes = json.load(f).get("classes", classes)
    model = timm.create_model("mobilenetv3_small_100", pretrained=False, num_classes=len(classes))
    ready = os.path.exists(MODEL_PATH)
    if ready:
        model.load_state_dict(torch.load(MODEL_PATH, map_location="cpu"))
    model.eval()
    tf = transforms.Compose([
        transforms.Resize((128, 128)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
    ])
    return model, classes, tf, ready


def predict_slice(img: Image.Image, model, classes, tf):
    x = tf(img.convert("RGB")).unsqueeze(0)
    with torch.no_grad():
        probs = torch.softmax(model(x), dim=1)[0].tolist()
    best_idx = int(max(range(len(probs)), key=lambda i: probs[i]))
    prob_map = {classes[i]: round(probs[i], 4) for i in range(len(classes))}
    return classes[best_idx], float(probs[best_idx]), prob_map


# -------------------- SESSION STATE --------------------
if "logged_in" not in st.session_state:
    st.session_state["logged_in"] = False
if "username" not in st.session_state:
    st.session_state["username"] = ""
if "reviewer_name" not in st.session_state:
    st.session_state["reviewer_name"] = ""
if "view" not in st.session_state:
    st.session_state["view"] = "Landing"  # Landing | Auth | Dashboard | History


def go(target: str):
    st.session_state["view"] = target
    st.rerun()


# -------------------- TOP HORIZONTAL NAVBAR --------------------
view = st.session_state["view"]

if view == "Landing":
    nav_left, nav_right = st.columns([5.6, 1.2], gap="small")
    with nav_left:
        st.markdown(
            """
            <div class="top-navbar" style="border-bottom:none; margin-bottom:0;">
                <div class="brand-wrap">
                    <svg width="34" height="34" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                        <circle cx="20" cy="20" r="18" fill="#E8F3FF" stroke="#2F7CF6" stroke-width="2"/>
                        <rect x="17" y="10" width="6" height="20" rx="2" fill="#2F7CF6"/>
                        <rect x="10" y="17" width="20" height="6" rx="2" fill="#2F7CF6"/>
                    </svg>
                    <span class="brand-text">NeuroScan AI<span class="brand-dot">.</span></span>
                </div>
                <div class="nav-links">
                    <a class="nav-link" href="#home">Home</a>
                    <a class="nav-link" href="#about">About</a>
                    <a class="nav-link" href="#limitations">Limits</a>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with nav_right:
        st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
        if st.session_state["logged_in"]:
            if st.button("Open Dashboard", type="primary", use_container_width=True):
                go("Dashboard")
        else:
            if st.button("Login / Sign Up", type="primary", use_container_width=True):
                go("Auth")
    st.markdown('<div class="section-divider" style="margin-top:4px;"></div>', unsafe_allow_html=True)
else:
    n_logo, n_home, n_dash, n_hist, n_cta = st.columns([3.4, 0.9, 1.1, 1.0, 1.2], gap="small")
    with n_logo:
        st.markdown(
            """
            <div class="brand-wrap">
                <svg width="32" height="32" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <circle cx="20" cy="20" r="18" fill="#E8F3FF" stroke="#2F7CF6" stroke-width="2"/>
                    <rect x="17" y="10" width="6" height="20" rx="2" fill="#2F7CF6"/>
                    <rect x="10" y="17" width="20" height="6" rx="2" fill="#2F7CF6"/>
                </svg>
                <span class="brand-text">NeuroScan AI<span class="brand-dot">.</span></span>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with n_home:
        if st.button("Home", key="nav_back_home", use_container_width=True):
            go("Landing")
    with n_dash:
        if st.session_state["logged_in"]:
            if st.button("Dashboard", type="primary" if view == "Dashboard" else "secondary", use_container_width=True):
                go("Dashboard")
    with n_hist:
        if st.session_state["logged_in"]:
            if st.button("History", type="primary" if view == "History" else "secondary", use_container_width=True):
                go("History")
    with n_cta:
        if st.session_state["logged_in"]:
            if st.button("Sign Out", use_container_width=True):
                st.session_state["logged_in"] = False
                st.session_state["username"] = ""
                st.session_state["reviewer_name"] = ""
                reset_workspace_state()
                go("Landing")
        elif view != "Auth":
            if st.button("Login / Sign Up", type="primary", use_container_width=True):
                go("Auth")
    st.markdown('<div class="section-divider" style="margin-top:8px;"></div>', unsafe_allow_html=True)

api_key = os.environ.get("GEMINI_API_KEY")
current_username = st.session_state.get("username", "")
history = load_user_history(current_username)


# ==================== SINGLE-PAGE SCROLL: HOME -> ABOUT -> LIMITS ====================
if view == "Landing":
    st.markdown('<div id="home"></div>', unsafe_allow_html=True)
    st.markdown(
        """
        <div class="hero-box">
            <div class="eyebrow">— SIMPLE & SAFE BRAIN SCAN HELPER</div>
            <div class="hero-title">EASY BRAIN<br><span>SCAN CHECK</span></div>
            <div class="hero-sub">
                This app helps doctors check Brain MRI scan photos quickly.
                Just upload the scan photos to see which ones need a closer look,
                get a short ready-made note, and save every patient report in one place.
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    c1, _ = st.columns([1.4, 5.2])
    with c1:
        if st.button("Start Checking Scans →", type="primary", use_container_width=True):
            go("Dashboard" if st.session_state["logged_in"] else "Auth")

    st.markdown('<div class="section-anchor">', unsafe_allow_html=True)
    st.markdown('<div class="eyebrow">— HOW IT WORKS</div>', unsafe_allow_html=True)
    st.markdown('<div class="section-heading">3 Simple Steps to Check a Scan</div>', unsafe_allow_html=True)
    st.markdown('</div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown(
            """
            <div class="web-card">
                <h3>1. Upload Scan Photos</h3>
                <p>Add one or more Brain MRI photos of a patient. You can see all of them
                clearly side by side on one screen.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f2:
        st.markdown(
            """
            <div class="web-card">
                <h3>2. Spot Problems Fast</h3>
                <p>The app quickly points out photos that look unusual and writes a simple
                first note so doctors save time.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with f3:
        st.markdown(
            """
            <div class="web-card">
                <h3>3. Save & Download Report</h3>
                <p>Doctors can change the note if needed, save the report, and download it
                later anytime from the History page.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div id="about" class="page-banner">
            <h2>About This App</h2>
            <p>Why we built this simple helper for Brain MRI checks</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    a1, a2 = st.columns(2, gap="medium")
    with a1:
        st.markdown(
            """
            <div class="web-card">
                <h3>Why This App Helps</h3>
                <p>Checking many brain scan photos takes a lot of time. This app puts all
                photos, warning signs, and simple notes together so doctors can work faster
                and focus more on helping patients.</p>
            </div>
            <div class="web-card">
                <h3>Who Can Use It</h3>
                <p>Made for doctors and hospital staff who want a quick, easy first look at
                brain scan photos before writing the final report.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with a2:
        st.markdown(
            """
            <div class="web-card">
                <h3>Doctors Decide Everything</h3>
                <p>Every note written by this app is only a <strong>first draft</strong>.
                Doctors always check the photos, edit the note if they want, and give the
                final approval.</p>
            </div>
            <div class="web-card">
                <h3>Easy Saved Records</h3>
                <p>All checked cases are kept neatly in <strong>History</strong> with the Case ID,
                date, doctor name, and scan photos list—ready to download anytime.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)

    st.markdown(
        """
        <div id="limitations" class="page-banner">
            <h2>Things to Remember</h2>
            <p>Important limits so this app is always used safely</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    l1, l2 = st.columns(2, gap="medium")
    with l1:
        st.markdown(
            """
            <div class="web-card">
                <h3>1. Helper Only, Not Final Result</h3>
                <p>This app only helps doctors look at scans faster. It does <strong>not</strong>
                give a final health answer and cannot replace a real doctor.</p>
            </div>
            <div class="web-card">
                <h3>2. Checks Only the Photo</h3>
                <p>The app only sees the uploaded scan photo. It does not know the patient's
                past health, pain, or other test reports.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with l2:
        st.markdown(
            """
            <div class="web-card">
                <h3>3. Does Not Measure Size</h3>
                <p>It only tells what type a scan might look like. It does not measure size
                or mark the exact spot on the brain.</p>
            </div>
            <div class="web-card">
                <h3>4. Always Ask a Doctor</h3>
                <p>A trained doctor must always check every flagged photo and note before
                starting any treatment.</p>
            </div>
            """,
            unsafe_allow_html=True,
        )


# ==================== LOGIN / SIGN UP VIEW (SPLIT-CARD THEME, NO FOOTER) ====================
elif view == "Auth":
    st.markdown("<div style='height:18px;'></div>", unsafe_allow_html=True)
    _, card_left, card_right, _ = st.columns([0.5, 1.15, 1.15, 0.5], gap="large")

    with card_left:
        st.markdown(
            """
            <div class="auth-left-panel">
                <div>
                    <div class="auth-left-kicker">Welcome to</div>
                    <div class="auth-left-title">NeuroScan AI<br>Dashboard</div>
                    <div class="auth-preview-card">
                        <div class="auth-preview-row">
                            <div class="auth-dot-icon">1</div>
                            <div class="auth-preview-text">Upload Brain MRI scan photos side by side</div>
                        </div>
                        <div class="auth-preview-row">
                            <div class="auth-dot-icon">2</div>
                            <div class="auth-preview-text">Spot flagged scans fast with clear match scores</div>
                        </div>
                        <div class="auth-preview-row">
                            <div class="auth-dot-icon">3</div>
                            <div class="auth-preview-text">Edit first draft notes & save reports to History</div>
                        </div>
                    </div>
                </div>
                <div class="auth-left-foot">
                    A simple helper tool for doctors and hospital staff to review Brain MRI scans safely in one place.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    with card_right:
        st.markdown(
            """
            <div class="auth-right-logo">
                <svg width="34" height="34" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">
                    <circle cx="20" cy="20" r="18" fill="#E8F3FF" stroke="#2F7CF6" stroke-width="2"/>
                    <rect x="17" y="10" width="6" height="20" rx="2" fill="#2F7CF6"/>
                    <rect x="10" y="17" width="20" height="6" rx="2" fill="#2F7CF6"/>
                </svg>
                <span class="brand-text" style="font-size:24px;">NeuroScan AI<span class="brand-dot">.</span></span>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown('<div class="auth-pill-input">', unsafe_allow_html=True)
        tab_login, tab_signup = st.tabs(["Login", "Sign Up"])

        with tab_login:
            with st.form("login_form"):
                u = st.text_input("Username", placeholder="Enter your username", label_visibility="collapsed")
                p = st.text_input("Password", type="password", placeholder="Password", label_visibility="collapsed")
                remember = st.checkbox("Remember me", value=True)
                st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
                submit_login = st.form_submit_button("Login", type="primary", use_container_width=True)
                if submit_login:
                    users = load_users()
                    u_clean = u.strip()
                    if u_clean in users and users[u_clean]["password"] == p:
                        reset_workspace_state()
                        st.session_state["logged_in"] = True
                        st.session_state["username"] = u_clean
                        st.session_state["reviewer_name"] = users[u_clean]["name"]
                        go("Dashboard")
                    else:
                        st.error("Wrong username or password.")

        with tab_signup:
            with st.form("signup_form"):
                new_name = st.text_input("Full Name", placeholder="Full Name (e.g., Dr. Priya Sharma)", label_visibility="collapsed")
                new_user = st.text_input("Choose Username", placeholder="Choose Username", label_visibility="collapsed")
                new_pass = st.text_input("Create Password", type="password", placeholder="Create Password", label_visibility="collapsed")
                agree = st.checkbox("I understand this app is a helper tool only")
                st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
                submit_signup = st.form_submit_button("Create Account", type="primary", use_container_width=True)
                if submit_signup:
                    users = load_users()
                    u_new = new_user.strip()
                    if not u_new or not new_pass.strip():
                        st.error("Please enter both a username and password.")
                    elif not agree:
                        st.error("Please tick the checkbox to continue.")
                    elif u_new in users:
                        st.error("That username is already taken. Try another one.")
                    else:
                        full = new_name.strip() or f"Dr. {u_new.capitalize()}"
                        save_user(u_new, new_pass.strip(), full)
                        reset_workspace_state()
                        st.session_state["logged_in"] = True
                        st.session_state["username"] = u_new
                        st.session_state["reviewer_name"] = full
                        go("Dashboard")
        st.markdown('</div>', unsafe_allow_html=True)


# ==================== ELEGANT REVIEW DASHBOARD (NO FOOTER) ====================
elif view == "Dashboard":
    if not st.session_state["logged_in"]:
        go("Auth")

    model, classes, tf, model_ready = load_model()
    if not model_ready:
        st.error("Scan checker file is missing. Please contact the team.")
        st.stop()

    uploaded_files = st.file_uploader(
        "Upload Brain MRI Scan Photos (.jpg / .png)",
        type=["jpg", "jpeg", "png"],
        accept_multiple_files=True,
        label_visibility="collapsed",
        key=f"uploader_{current_username}",
    )

    results, images = [], []
    if uploaded_files:
        for i, f in enumerate(uploaded_files, start=1):
            img = Image.open(f)
            images.append((f.name, img))
            pred_cls, conf, prob_map = predict_slice(img, model, classes, tf)
            results.append({
                "slice_id": i,
                "filename": f.name,
                "predicted_class": pred_cls,
                "confidence": conf,
                "probs": prob_map,
                "flagged": pred_cls != "notumor",
            })

    total_slices = len(results)
    flagged_count = sum(1 for r in results if r["flagged"])

    alert_pill = (
        f'<span class="pill-alert">⚠ {flagged_count} Need Check</span>'
        if flagged_count > 0
        else '<span class="pill-ok">✓ All Look Normal</span>'
    )
    st.markdown(
        f"""
        <div class="topbar">
            <div>
                <span class="pill-ok">● Ready</span>
                <span style="margin-left:12px; font-weight:700; color:#0B1120;">
                    Welcome, {st.session_state["reviewer_name"]}
                </span>
            </div>
            <div>{alert_pill}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Photos Added</div>'
            f'<div class="kpi-value">{total_slices}<span class="kpi-sub">This Patient</span></div></div>',
            unsafe_allow_html=True,
        )
    with k2:
        card_cls = "kpi-card kpi-card-alert" if flagged_count else "kpi-card"
        c = "#DC2626" if flagged_count else "#2F7CF6"
        st.markdown(
            f'<div class="{card_cls}"><div class="kpi-label">Need Closer Look</div>'
            f'<div class="kpi-value" style="color:{c};">{flagged_count}<span class="kpi-sub" style="color:{c};">Flagged</span></div></div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card"><div class="kpi-label">Your Saved Reports</div>'
            f'<div class="kpi-value">{len(history)}<span class="kpi-sub">In History</span></div></div>',
            unsafe_allow_html=True,
        )

    if not results:
        st.markdown(
            """
            <div class="empty-state-card">
                <div class="empty-icon-circle">+</div>
                <div class="empty-title">Ready to review a new scan</div>
                <div class="empty-desc">
                    Upload one or more Brain MRI scan photos (JPG or PNG) above to check them
                    side by side and prepare a simple first draft report.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        if "active_idx" not in st.session_state or st.session_state["active_idx"] >= total_slices:
            st.session_state["active_idx"] = 0

        col_left, col_mid, col_right = st.columns([1.0, 1.35, 1.5], gap="medium")

        with col_left:
            st.markdown(f'<div class="sec-header">SCAN PHOTOS ({total_slices})</div>', unsafe_allow_html=True)
            if flagged_count > 0:
                st.markdown(f'<div class="amber-banner">⚠ {flagged_count} Photo(s) Flagged</div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="blue-banner">✓ 0 Photos Flagged</div>', unsafe_allow_html=True)

            for row_start in range(0, total_slices, 2):
                t_cols = st.columns(2, gap="small")
                for offset in range(2):
                    idx = row_start + offset
                    if idx < total_slices:
                        r = results[idx]
                        _, thumb_img = images[idx]
                        with t_cols[offset]:
                            st.image(thumb_img, use_container_width=True)
                            is_active = (idx == st.session_state["active_idx"])
                            label = f"▶ #{r['slice_id']}" if is_active else f"#{r['slice_id']} {'⚠' if r['flagged'] else '✓'}"
                            if st.button(
                                label,
                                key=f"slice_btn_{idx}",
                                use_container_width=True,
                                type="primary" if is_active else "secondary",
                            ):
                                st.session_state["active_idx"] = idx
                                st.rerun()

        active_idx = st.session_state["active_idx"]
        active = results[active_idx]
        _, active_img = images[active_idx]

        with col_mid:
            st.markdown(
                f'<div class="sec-header">SELECTED PHOTO — {active["slice_id"]}/{total_slices}</div>',
                unsafe_allow_html=True,
            )
            st.image(active_img, use_container_width=True)
            badge_html = (
                '<span class="badge-alert">⚠ Needs Check</span>'
                if active["flagged"]
                else '<span class="badge-ok">✓ Looks Normal</span>'
            )
            st.markdown(
                f"""
                <div class="web-card" style="margin-top:8px; padding:18px;">
                    <div style="font-size:16px; font-weight:700; color:#0B1120; margin-bottom:8px;">
                        Match Score: {active["confidence"]:.1%}
                    </div>
                    {badge_html}
                    <span class="badge-info">{active["predicted_class"].capitalize()}</span>
                    <span class="badge-info">{active["filename"]}</span>
                </div>
                """,
                unsafe_allow_html=True,
            )

        with col_right:
            st.markdown('<div class="sec-header">FIRST DRAFT NOTE</div>', unsafe_allow_html=True)
            case_id_input = st.text_input("Patient / Case ID", value=f"CASE-{datetime.now().strftime('%Y%m%d-%H%M')}")

            case_sig = (current_username, tuple((r["slice_id"], r["predicted_class"], round(r["confidence"], 3)) for r in results))
            if st.session_state.get("case_sig") != case_sig:
                with st.spinner("Writing first draft note..."):
                    st.session_state["summary_text"] = generate_summary(
                        case_id_input, results, api_key=api_key
                    )
                    st.session_state["case_sig"] = case_sig

            edited_summary = st.text_area(
                "Edit Note Below",
                value=st.session_state["summary_text"],
                height=260,
            )

            st.markdown(
                '<div class="notice-box">'
                '<strong>Note:</strong> This is only a first draft. '
                'A doctor must check and approve the final report.'
                '</div>',
                unsafe_allow_html=True,
            )

            def _build_entry(status_label: str):
                return {
                    "owner": current_username,
                    "case_id": case_id_input.strip() or f"CASE-{datetime.now().strftime('%Y%m%d-%H%M')}",
                    "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "reviewer": st.session_state["reviewer_name"],
                    "status": status_label,
                    "total_slices": total_slices,
                    "flagged_count": flagged_count,
                    "slices": [
                        {
                            "slice_id": r["slice_id"],
                            "filename": r["filename"],
                            "predicted_class": r["predicted_class"],
                            "confidence": round(r["confidence"], 4),
                            "flagged": r["flagged"],
                        }
                        for r in results
                    ],
                    "summary": edited_summary,
                }

            b1, b2, b3 = st.columns([1, 1.2, 1.3], gap="small")
            with b1:
                if st.button("Rewrite Note", use_container_width=True):
                    st.session_state["summary_text"] = generate_summary(
                        case_id_input, results, api_key=api_key
                    )
                    st.rerun()
            with b2:
                if st.button("Save for Review", use_container_width=True):
                    save_report_entry(_build_entry("Flagged for Senior Review"))
                    st.warning("Saved to your History for a senior doctor to check.")
            with b3:
                if st.button("Approve & Save", type="primary", use_container_width=True):
                    save_report_entry(_build_entry("Approved & Signed Off"))
                    st.success("Report approved and saved to your History.")


# ==================== REPORT HISTORY (NO FOOTER) ====================
elif view == "History":
    if not st.session_state["logged_in"]:
        go("Auth")

    st.markdown(
        f"""
        <div class="page-banner" style="padding:32px; margin-top:8px;">
            <h2>Saved Reports</h2>
            <p>{len(history)} Report(s) Saved for {st.session_state["reviewer_name"]}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if not history:
        st.markdown(
            """
            <div class="empty-state-card">
                <div class="empty-icon-circle">✓</div>
                <div class="empty-title">No saved reports yet</div>
                <div class="empty-desc">
                    Review a scan on the <strong>Dashboard</strong> and click
                    <strong>Approve & Save</strong> or <strong>Save for Review</strong> to keep it here.
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )
    else:
        summary_df = pd.DataFrame([
            {
                "Case ID": h.get("case_id"),
                "Date & Time": h.get("timestamp"),
                "Doctor": h.get("reviewer"),
                "Photos": h.get("total_slices"),
                "Flagged": h.get("flagged_count"),
                "Status": h.get("status"),
            }
            for h in history
        ])
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

        st.write("")
        for idx, h in enumerate(history):
            with st.expander(f"{h.get('case_id')}  ·  {h.get('status')}  ·  {h.get('timestamp')}"):
                st.write(
                    f"**Doctor:** {h.get('reviewer')} | "
                    f"**Photos:** {h.get('total_slices')} | "
                    f"**Flagged:** {h.get('flagged_count')}"
                )
                slices = h.get("slices", [])
                if slices:
                    st.markdown("**Photo Details:**")
                    slices_df = pd.DataFrame([
                        {
                            "Photo #": s.get("slice_id"),
                            "File Name": s.get("filename"),
                            "Result": str(s.get("predicted_class", "")).capitalize(),
                            "Match Score": f"{float(s.get('confidence', 0.0)):.1%}",
                            "Status": "⚠ Needs Check" if s.get("flagged") else "✓ Looks Normal",
                        }
                        for s in slices
                    ])
                    st.dataframe(slices_df, use_container_width=True, hide_index=True)

                st.text_area(
                    "Saved Note",
                    value=h.get("summary", ""),
                    height=180,
                    key=f"hist_txt_{current_username}_{idx}",
                    disabled=True,
                )

                slice_lines = "\n".join(
                    f"- Photo {s.get('slice_id'):02d} | {s.get('filename')} | "
                    f"{str(s.get('predicted_class', '')).capitalize()} | "
                    f"{float(s.get('confidence', 0.0)):.1%} | "
                    f"{'Needs Check' if s.get('flagged') else 'Looks Normal'}"
                    for s in slices
                )
                slice_section = f"\nPHOTO DETAILS\n{slice_lines}\n" if slices else ""

                report_txt = (
                    f"Case ID: {h.get('case_id')}\n"
                    f"Date & Time: {h.get('timestamp')}\n"
                    f"Doctor: {h.get('reviewer')}\n"
                    f"Status: {h.get('status')}\n"
                    f"Photos: {h.get('total_slices')} | Flagged: {h.get('flagged_count')}\n"
                    f"{slice_section}\n"
                    f"{h.get('summary', '')}\n"
                )
                st.download_button(
                    "Download Report (.txt)",
                    data=report_txt,
                    file_name=f"{h.get('case_id')}.txt",
                    mime="text/plain",
                    key=f"dl_{current_username}_{idx}",
                )

        st.write("")
        if st.button("Clear My Saved History"):
            clear_user_history(current_username)
            st.rerun()


# -------------------- DARK FOOTER (Landing Page ONLY) --------------------
if view == "Landing":
    st.markdown(
        """
        <div class="dark-footer">
            <div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:24px;">
                <div style="flex:1.2; min-width:240px;">
                    <div style="font-size:22px; font-weight:800; color:#FFFFFF; margin-bottom:10px;">
                        NeuroScan AI<span style="color:#2F7CF6;">.</span>
                    </div>
                    <div class="footer-text">
                        A simple helper to check Brain MRI scan photos fast and keep
                        every patient report neatly saved in one place.
                    </div>
                </div>
                <div style="flex:1; min-width:200px;">
                    <div class="footer-title">Quick Info</div>
                    <div class="footer-text">
                        Easy scan check tool for doctors and hospital staff.<br>
                        Team AI-TEAM-022 · Mars Shot X Hackathon.
                    </div>
                </div>
                <div style="flex:1; min-width:200px;">
                    <div class="footer-title">Safety Note</div>
                    <div class="footer-text">
                        Helper tool only — not a final health result.<br>
                        Always check with a trained doctor.
                    </div>
                </div>
            </div>
            <div class="footer-bottom">
                Copyright © 2026 NeuroScan AI (Team AI-TEAM-022) &nbsp;|&nbsp; All Rights Reserved
            </div>
        </div>
        """,
        unsafe_allow_html=True,
    )