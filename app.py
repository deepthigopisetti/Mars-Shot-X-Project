import os
import json
import base64
from datetime import datetime
import torch
import timm
import pandas as pd
from PIL import Image
import streamlit as st
from torchvision import transforms
from src.summarizer import generate_summary
from src.storage import (
    load_users,
    save_user,
    save_active_uploads,
    load_active_uploads,
    clear_active_uploads,
    load_user_history,
    save_report_with_images,
    clear_user_history,
)

st.set_page_config(
    page_title="NeuroScan AI | Brain MRI Review Assistant",
    layout="wide",
    initial_sidebar_state="collapsed",
)

MODEL_PATH = os.path.join("models", "mri_mobilenetv3.pth")
SPLIT_PATH = os.path.join("models", "split_info.json")
HERO_IMG_PATH = os.path.join("assets", "hero_brain.png")


def get_base64_image(path: str) -> str:
    if os.path.exists(path):
        with open(path, "rb") as f:
            return base64.b64encode(f.read()).decode()
    return ""


def get_initials(name: str) -> str:
    parts = [p for p in name.replace("Dr.", "").strip().split() if p]
    if not parts:
        return "DU"
    if len(parts) == 1:
        return parts[0][:2].upper()
    return (parts[0][0] + parts[-1][0]).upper()


hero_b64 = get_base64_image(HERO_IMG_PATH)
hero_bg_css = (
    f"""
    background-image:
        linear-gradient(90deg, rgba(244,248,255,0.97) 0%, rgba(240,246,255,0.92) 40%, rgba(240,246,255,0.22) 68%, rgba(240,246,255,0.0) 100%),
        url("data:image/png;base64,{hero_b64}");
    background-size: cover, 58% auto;
    background-position: center, right center;
    background-repeat: no-repeat, no-repeat;
    """
    if hero_b64
    else "background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%);"
)

st.markdown(
    f"""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

    html {{ scroll-behavior: smooth; }}
    html, body, [class*="css"] {{
        font-family: 'Inter', sans-serif;
        color: #0F172A;
        font-size: 15.5px;
    }}
    .stApp {{
        background:
            radial-gradient(circle at 12% 85%, rgba(191, 219, 254, 0.35) 0%, transparent 40%),
            radial-gradient(circle at 88% 15%, rgba(219, 234, 254, 0.45) 0%, transparent 38%),
            linear-gradient(180deg, #F0F6FF 0%, #FFFFFF 45%, #F8FBFF 100%);
    }}
    #MainMenu, footer, header, section[data-testid="stSidebar"], [data-testid="collapsedControl"] {{
        display: none !important;
        visibility: hidden !important;
    }}
    .block-container {{
        padding-top: 0.9rem;
        padding-bottom: 2rem;
        padding-left: 2.6rem;
        padding-right: 2.6rem;
        max-width: 100%;
    }}

    /* Brand Logo */
    .brand-wrap {{ display: flex; align-items: center; gap: 11px; flex-shrink: 0; }}
    .brand-text-col {{ display: flex; flex-direction: column; line-height: 1.15; }}
    .brand-text {{ font-size: 22px; font-weight: 800; color: #0F172A; letter-spacing: -0.4px; white-space: nowrap; }}
    .brand-dot {{ color: #2563EB; }}
    .brand-sub {{ font-size: 12px; font-weight: 500; color: #64748B; margin-top: 2px; white-space: nowrap; }}

    /* Avatar Circle */
    .avatar-circle {{
        width: 38px; height: 38px; border-radius: 50%;
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF; font-size: 13px; font-weight: 700;
        display: inline-flex; align-items: center; justify-content: center;
        box-shadow: 0 4px 10px rgba(37, 99, 235, 0.25);
    }}

    /* Landing Navbar (Desktop + Mobile Responsive) */
    .landing-nav {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 12px;
        padding: 6px 4px 10px 4px;
    }}
    .landing-links {{
        display: flex;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
    }}
    .landing-link {{
        text-decoration: none !important;
        color: #1E293B !important;
        font-size: 14px;
        font-weight: 600;
        padding: 7px 14px;
        border-radius: 999px;
        white-space: nowrap;
        transition: all 0.15s ease;
    }}
    .landing-link:hover {{ color: #2563EB !important; background: #EFF6FF; }}
    .landing-link-active {{
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important;
        color: #FFFFFF !important;
        box-shadow: 0 4px 12px rgba(37, 99, 235, 0.25);
    }}

    /* Auth Header (Desktop + Mobile Responsive) */
    .auth-header {{
        display: flex;
        justify-content: space-between;
        align-items: center;
        flex-wrap: wrap;
        gap: 10px;
        padding: 6px 4px 18px 4px;
    }}

    /* Seamless Full-Bleed Blended Hero Background */
    .hero-section-bg {{
        {hero_bg_css}
        border-radius: 24px; padding: 52px 52px 44px 52px; margin: 4px 0 22px 0;
        min-height: 440px; display: flex; flex-direction: column; justify-content: center;
        border: 1px solid rgba(191, 219, 254, 0.65); box-shadow: 0 10px 32px rgba(37, 99, 235, 0.08);
    }}
    .hero-badge {{ display: inline-flex; align-items: center; gap: 6px; background: rgba(224, 236, 255, 0.92); color: #1D4ED8; font-size: 13px; font-weight: 700; padding: 6px 14px; border-radius: 999px; margin-bottom: 18px; border: 1px solid #BFDBFE; width: fit-content; }}
    .hero-title {{ font-size: 52px; font-weight: 800; line-height: 1.08; color: #0F172A; margin: 0 0 16px 0; letter-spacing: -1.3px; max-width: 560px; }}
    .hero-title span {{ color: #2563EB; }}
    .hero-sub {{ font-size: 17px; color: #475569; line-height: 1.65; max-width: 490px; margin-bottom: 24px; }}
    .trust-row {{ display: flex; flex-wrap: wrap; gap: 24px; padding-top: 16px; border-top: 1px solid rgba(203, 213, 225, 0.8); max-width: 520px; }}
    .trust-item {{ display: flex; align-items: center; gap: 10px; }}
    .trust-title {{ font-size: 13.5px; font-weight: 700; color: #0F172A; line-height: 1.2; }}
    .trust-desc {{ font-size: 12px; color: #64748B; }}

    /* === LOGIN / SIGN UP PAGE (ROUNDED FLOATING CARD, NO DOUBLE BORDER, NO GOOGLE) === */
    .auth-top-badge {{
        display: inline-flex; align-items: center; gap: 7px;
        background: #EFF6FF; color: #1D4ED8;
        border: 1px solid #BFDBFE; border-radius: 999px;
        padding: 6px 14px; font-size: 13px; font-weight: 600;
        white-space: nowrap;
    }}
    .auth-left-box {{
        background: linear-gradient(145deg, #EFF6FF 0%, #FFFFFF 58%, #E0ECFF 100%);
        border: 1px solid #DBEAFE;
        border-radius: 24px;
        padding: 40px 36px;
        box-shadow: 0 14px 36px rgba(37, 99, 235, 0.08);
    }}
    .auth-kicker {{
        display: inline-block;
        background: #DBEAFE; color: #1D4ED8;
        font-size: 12px; font-weight: 700;
        padding: 5px 12px; border-radius: 999px;
        letter-spacing: 0.4px; margin-bottom: 14px;
    }}
    .auth-hero-title {{
        font-size: 46px; font-weight: 800; line-height: 1.08;
        letter-spacing: -1.2px; color: #0F172A; margin: 0 0 12px 0;
    }}
    .auth-hero-title span {{ color: #2563EB; }}
    .auth-hero-sub {{
        font-size: 16px; color: #475569; line-height: 1.6;
        margin: 0 0 24px 0; max-width: 420px;
    }}
    .auth-feature-list {{
        display: flex; flex-direction: column; gap: 12px;
        margin-top: 8px;
    }}
    .auth-feature-item {{
        display: flex; align-items: center; gap: 12px;
        background: rgba(255, 255, 255, 0.85);
        border: 1px solid #DBEAFE; border-radius: 14px;
        padding: 11px 14px;
    }}
    .auth-feature-num {{
        width: 28px; height: 28px; border-radius: 9px;
        background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%);
        color: #FFFFFF; font-size: 13px; font-weight: 700;
        display: flex; align-items: center; justify-content: center; flex-shrink: 0;
    }}
    .auth-feature-text {{ font-size: 14px; font-weight: 600; color: #1E293B; }}

    .auth-card-head {{ text-align: center; margin: 4px 0 14px 0; }}
    .auth-card-title {{ font-size: 22px; font-weight: 800; color: #0F172A; margin: 0; }}
    .auth-card-sub {{ font-size: 13.5px; color: #64748B; margin-top: 3px; }}

    /* Rounded Floating Card (Removes Square Box) */
    div[data-testid="stVerticalBlockBorderWrapper"] {{
        background: #FFFFFF !important;
        border: 1px solid #DBEAFE !important;
        border-radius: 24px !important;
        padding: 28px 30px 26px 30px !important;
        box-shadow: 0 18px 46px rgba(37, 99, 235, 0.10) !important;
        overflow: hidden !important;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"] > div {{ border: none !important; border-radius: 24px !important; }}
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stForm"],
    div[data-testid="stForm"] {{ border: none !important; box-shadow: none !important; padding: 6px 0 0 0 !important; background: transparent !important; }}
    div[data-testid="InputInstructions"] {{ display: none !important; }}
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stTextInput"] input {{
        border-radius: 12px !important; border: 1.5px solid #CBD5E1 !important;
        background-color: #F8FAFC !important; padding: 0.72rem 1rem !important;
        font-size: 14.5px !important; color: #0F172A !important;
    }}
    div[data-testid="stVerticalBlockBorderWrapper"] div[data-testid="stTextInput"] input:focus {{
        border-color: #2563EB !important; background-color: #FFFFFF !important;
        box-shadow: 0 0 0 3px rgba(37, 99, 235, 0.16) !important;
    }}

    /* Pill Buttons */
    div.stButton > button {{ border-radius: 999px !important; min-height: 40px !important; height: auto !important; padding: 0.44rem 1.4rem !important; font-family: 'Inter', sans-serif !important; font-size: 14px !important; font-weight: 600 !important; transition: all 0.18s ease-in-out !important; }}
    div.stButton > button[kind="primary"] {{ background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important; color: #FFFFFF !important; border: none !important; box-shadow: 0 6px 18px rgba(37, 99, 235, 0.30) !important; }}
    div.stButton > button[kind="secondary"] {{ background: #FFFFFF !important; color: #1E293B !important; border: 1.5px solid #E2E8F0 !important; box-shadow: 0 3px 10px rgba(15, 23, 42, 0.05) !important; }}
    div.stDownloadButton > button {{ border-radius: 999px !important; min-height: 38px !important; padding: 0.4rem 1.3rem !important; font-size: 14px !important; font-weight: 600 !important; }}
    div.stFormSubmitButton > button, div[data-testid="stFormSubmitButton"] > button, div[data-testid="stBaseButton-primaryFormSubmit"] {{ background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important; color: #FFFFFF !important; border: none !important; border-radius: 999px !important; min-height: 44px !important; font-size: 15px !important; font-weight: 600 !important; box-shadow: 0 6px 16px rgba(37, 99, 235, 0.28) !important; }}

    /* Force Blue Checkboxes & Tabs */
    div[data-testid="stCheckbox"] label span[data-baseweb="checkbox"] > span,
    div[data-testid="stCheckbox"] label div[data-baseweb="checkbox"] > span,
    div[data-testid="stCheckbox"] input:checked + div,
    div[data-testid="stCheckbox"] input:checked + span {{ background-color: #2563EB !important; border-color: #2563EB !important; }}
    div[data-testid="stCheckbox"] input[type="checkbox"] {{ accent-color: #2563EB !important; }}
    div[data-testid="stTabs"] [data-baseweb="tab-list"] {{ justify-content: center !important; gap: 36px !important; border-bottom: 1px solid #E2E8F0 !important; margin-bottom: 10px !important; }}
    div[data-testid="stTabs"] button[role="tab"] p {{ font-size: 15.5px !important; font-weight: 700 !important; color: #64748B !important; }}
    div[data-testid="stTabs"] button[aria-selected="true"], div[data-testid="stTabs"] button[aria-selected="true"] p {{ color: #2563EB !important; }}
    div[data-baseweb="tab-highlight"] {{ background-color: #2563EB !important; height: 3px !important; border-radius: 4px !important; }}

    /* Hide Gray Upload Dropzone — Keep Only Clean Blue Pill Button */
    div[data-testid="stFileUploader"], div[data-testid="stFileUploader"] > div, div[data-testid="stFileUploader"] section, div[data-testid="stFileUploaderDropzone"] {{ background: transparent !important; border: none !important; box-shadow: none !important; padding: 0 !important; margin: 0 !important; min-height: 0 !important; width: auto !important; }}
    div[data-testid="stFileUploaderDropzone"] > div, div[data-testid="stFileUploaderDropzoneInstructions"], div[data-testid="stFileUploader"] small, div[data-testid="stFileUploader"] span[class*="Dropzone"] {{ display: none !important; }}
    div[data-testid="stFileUploader"] {{ display: flex !important; justify-content: center !important; margin-top: 0 !important; }}
    div[data-testid="stFileUploader"] button {{ background: linear-gradient(135deg, #2563EB 0%, #1D4ED8 100%) !important; color: #FFFFFF !important; border: none !important; border-radius: 999px !important; padding: 0.65rem 2.2rem !important; font-size: 14.5px !important; font-weight: 600 !important; box-shadow: 0 6px 18px rgba(37, 99, 235, 0.30) !important; cursor: pointer !important; }}

    /* Status Bar & KPI Cards */
    .status-bar {{ background: linear-gradient(90deg, #FFFFFF 0%, #F4F8FF 100%); border: 1px solid #DBEAFE; border-radius: 14px; padding: 12px 20px; display: flex; justify-content: space-between; align-items: center; flex-wrap: wrap; gap: 10px; margin: 8px 0 18px 0; box-shadow: 0 3px 12px rgba(15, 23, 42, 0.04); }}
    .status-left {{ display: flex; align-items: center; gap: 14px; flex-wrap: wrap; }}
    .pill-ready {{ display: inline-flex; align-items: center; gap: 6px; background-color: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; border-radius: 999px; padding: 4px 12px; font-size: 13px; font-weight: 600; }}
    .pill-ready-dot {{ width: 7px; height: 7px; border-radius: 50%; background-color: #10B981; display: inline-block; }}
    .welcome-text {{ font-size: 15px; font-weight: 700; color: #0F172A; }}
    .pill-ok {{ display: inline-flex; align-items: center; gap: 6px; background-color: #ECFDF5; color: #047857; border: 1px solid #A7F3D0; border-radius: 999px; padding: 5px 14px; font-size: 13px; font-weight: 600; }}
    .pill-alert {{ display: inline-flex; align-items: center; gap: 6px; background-color: #FEF2F2; color: #B91C1C; border: 1px solid #FECACA; border-radius: 999px; padding: 5px 14px; font-size: 13px; font-weight: 600; }}
    .kpi-card {{ background: linear-gradient(135deg, #FFFFFF 0%, #F8FBFF 100%); border: 1px solid #E2E8F0; border-left: 5px solid #2563EB; border-radius: 16px; padding: 20px 22px; margin-bottom: 18px; display: flex; align-items: center; gap: 18px; box-shadow: 0 6px 18px rgba(37, 99, 235, 0.06); }}
    .kpi-card-alert {{ border-left: 5px solid #DC2626 !important; background: linear-gradient(135deg, #FFFFFF 0%, #FEF2F2 100%) !important; }}
    .kpi-icon-box {{ width: 50px; height: 50px; border-radius: 14px; background: linear-gradient(135deg, #EFF6FF 0%, #DBEAFE 100%); display: flex; align-items: center; justify-content: center; flex-shrink: 0; border: 1px solid #BFDBFE; }}
    .kpi-icon-alert {{ background: linear-gradient(135deg, #FEF2F2 0%, #FEE2E2 100%) !important; border: 1px solid #FECACA !important; }}
    .kpi-content {{ display: flex; flex-direction: column; }}
    .kpi-label {{ font-size: 12px; color: #64748B; font-weight: 700; text-transform: uppercase; letter-spacing: 0.6px; margin-bottom: 4px; }}
    .kpi-value-row {{ display: flex; align-items: baseline; gap: 8px; }}
    .kpi-value {{ font-size: 32px; font-weight: 800; color: #0F172A; line-height: 1.05; }}
    .kpi-sub {{ font-size: 13px; font-weight: 600; color: #2563EB; }}

    /* Clean Empty State Card */
    .empty-state-card {{ position: relative; overflow: hidden; background: radial-gradient(circle at 50% 35%, #FFFFFF 0%, #F2F7FF 100%); border: 1.5px dashed #BFDBFE; border-radius: 20px; padding: 48px 28px 66px 28px; text-align: center; margin-top: 6px; box-shadow: 0 6px 24px rgba(37, 99, 235, 0.05); }}
    .empty-title {{ font-size: 22px; font-weight: 800; color: #0F172A; margin: 12px 0 8px 0; letter-spacing: -0.3px; }}
    .empty-desc {{ font-size: 15px; color: #64748B; max-width: 480px; margin: 0 auto 10px auto; line-height: 1.6; }}
    .corner-plus-left {{ position: absolute; left: 26px; top: 28px; opacity: 0.75; pointer-events: none; }}

    /* Standard Cards & Badges */
    .web-card {{ background-color: #FFFFFF; border: 1px solid #E2E8F0; border-radius: 16px; padding: 24px; margin-bottom: 16px; box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04); }}
    .web-card h3 {{ font-size: 19px; font-weight: 700; color: #0F172A; margin: 0 0 10px 0; }}
    .web-card p {{ font-size: 15px; color: #475569; line-height: 1.65; margin: 0; }}
    .sec-header {{ font-size: 12.5px; font-weight: 700; color: #2563EB; letter-spacing: 0.7px; text-transform: uppercase; margin-bottom: 10px; }}
    .badge-ok {{ display: inline-block; background-color: #DBEAFE; color: #1D4ED8; border-radius: 6px; padding: 4px 10px; font-size: 13px; font-weight: 600; margin-right: 6px; }}
    .badge-alert {{ display: inline-block; background-color: #FEE2E2; color: #B91C1C; border-radius: 6px; padding: 4px 10px; font-size: 13px; font-weight: 600; margin-right: 6px; }}
    .badge-info {{ display: inline-block; background-color: #F1F5F9; color: #334155; border-radius: 5px; padding: 4px 10px; font-size: 13px; font-weight: 500; }}
    .amber-banner {{ background-color: #FEF3C7; border: 1px solid #F59E0B; color: #92400E; border-radius: 10px; padding: 10px 14px; font-size: 13px; font-weight: 600; margin-bottom: 10px; }}
    .blue-banner {{ background-color: #EFF6FF; border: 1px solid #93C5FD; color: #1D4ED8; border-radius: 10px; padding: 10px 14px; font-size: 13px; font-weight: 600; margin-bottom: 10px; }}
    .notice-box {{ background-color: #FFFBEB; border: 1px solid #FCD34D; border-radius: 10px; padding: 11px 14px; font-size: 13px; color: #78350F; margin: 10px 0 14px 0; }}
    .eyebrow {{ font-size: 13px; font-weight: 700; color: #2563EB; letter-spacing: 1.5px; text-transform: uppercase; margin-bottom: 10px; }}
    .section-anchor {{ padding-top: 38px; padding-bottom: 18px; }}
    .section-heading {{ font-size: 32px; font-weight: 800; color: #0F172A; margin: 0 0 10px 0; letter-spacing: -0.5px; }}
    .page-banner {{ background: linear-gradient(135deg, #E8F3FF 0%, #F0F7FF 100%); border-radius: 16px; padding: 34px 32px; text-align: center; margin: 20px 0 24px 0; border: 1px solid #D6E8FF; }}
    .page-banner h2 {{ font-size: 34px; font-weight: 800; color: #0F172A; margin: 0 0 8px 0; }}
    .page-banner p {{ font-size: 16px; color: #475569; margin: 0; }}
    .dark-footer {{ background-color: #0B1120; color: #CBD5E1; border-radius: 16px 16px 0 0; padding: 40px 48px 26px 48px; margin-top: 56px; }}
    .footer-title {{ font-size: 14px; font-weight: 700; color: #FFFFFF; letter-spacing: 0.8px; text-transform: uppercase; margin-bottom: 10px; }}
    .footer-text {{ font-size: 14px; color: #94A3B8; line-height: 1.7; }}
    .footer-bottom {{ border-top: 1px solid #1E293B; margin-top: 24px; padding-top: 16px; font-size: 13px; color: #94A3B8; text-align: center; }}
    .section-divider {{ border-bottom: 1px solid #E2E8F0; margin: 14px 0 18px 0; }}

    /* ==================== MOBILE VIEW RESPONSIVE HEADER & LAYOUT ==================== */
    @media (max-width: 768px) {{
        .block-container {{
            padding-top: 0.7rem !important;
            padding-left: 1rem !important;
            padding-right: 1rem !important;
        }}
        .brand-text {{ font-size: 19px !important; }}
        .brand-sub {{ font-size: 11px !important; }}
        .landing-nav {{
            flex-direction: column;
            align-items: flex-start;
            gap: 10px;
            padding: 4px 0 8px 0;
        }}
        .landing-links {{
            width: 100%;
            justify-content: flex-start;
            gap: 6px;
        }}
        .landing-link {{
            font-size: 12.5px;
            padding: 5px 10px;
        }}
        .auth-header {{
            justify-content: space-between;
            gap: 8px;
            padding: 4px 0 12px 0;
        }}
        .auth-top-badge {{
            font-size: 11.5px;
            padding: 4px 10px;
        }}
        .hero-section-bg {{
            padding: 28px 20px !important;
            min-height: auto !important;
        }}
        .hero-title {{ font-size: 32px !important; }}
        .hero-sub {{ font-size: 14.5px !important; }}
        .auth-left-box {{ padding: 24px 20px !important; }}
        .auth-hero-title {{ font-size: 32px !important; }}
        div.stButton > button {{
            min-height: 36px !important;
            padding: 0.35rem 0.9rem !important;
            font-size: 13px !important;
        }}
        .dark-footer {{ padding: 28px 20px 18px 20px !important; }}
    }}
    </style>
    """,
    unsafe_allow_html=True,
)


def reset_workspace_state():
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
    st.session_state["view"] = "Landing"


def go(target: str):
    st.session_state["view"] = target
    st.rerun()


view = st.session_state["view"]
api_key = os.environ.get("GEMINI_API_KEY")
current_username = st.session_state.get("username", "")
history = load_user_history(current_username)
initials = get_initials(st.session_state.get("reviewer_name", "DU"))

# -------------------- TOP HORIZONTAL NAVBAR (DESKTOP + MOBILE) --------------------
if view == "Landing":
    nav_left, nav_right = st.columns([6.0, 0.95], gap="small")
    with nav_left:
        st.markdown(
            '<div class="landing-nav">'
            '<div class="brand-wrap">'
            '<svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<circle cx="20" cy="20" r="18" fill="#EFF6FF" stroke="#2563EB" stroke-width="2.2"/>'
            '<rect x="17" y="10" width="6" height="20" rx="2" fill="#2563EB"/>'
            '<rect x="10" y="17" width="20" height="6" rx="2" fill="#2563EB"/>'
            '</svg>'
            '<span class="brand-text">NeuroScan AI<span class="brand-dot">.</span></span>'
            '</div>'
            '<div class="landing-links">'
            '<a class="landing-link landing-link-active" href="#home">Home</a>'
            '<a class="landing-link" href="#about">About</a>'
            '<a class="landing-link" href="#features">Features</a>'
            '<a class="landing-link" href="#how-it-works">How It Works</a>'
            '<a class="landing-link" href="#contact">Contact</a>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with nav_right:
        st.markdown("<div style='height:4px;'></div>", unsafe_allow_html=True)
        if st.session_state["logged_in"]:
            if st.button("Dashboard", type="primary", use_container_width=True):
                go("Dashboard")
        else:
            if st.button("Sign In", type="primary", use_container_width=True):
                go("Auth")
    st.markdown('<div class="section-divider" style="margin-top:2px;"></div>', unsafe_allow_html=True)

elif view == "Auth":
    st.markdown(
        '<div class="auth-header">'
        '<div class="brand-wrap">'
        '<svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
        '<circle cx="20" cy="20" r="18" fill="#EFF6FF" stroke="#2563EB" stroke-width="2.2"/>'
        '<rect x="17" y="10" width="6" height="20" rx="2" fill="#2563EB"/>'
        '<rect x="10" y="17" width="20" height="6" rx="2" fill="#2563EB"/>'
        '</svg>'
        '<span class="brand-text">NeuroScan AI<span class="brand-dot">.</span></span>'
        '</div>'
        '<div class="auth-top-badge">'
        '<svg width="14" height="14" viewBox="0 0 24 24" fill="#2563EB" stroke="#2563EB" stroke-width="1">'
        '<path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/>'
        '</svg>'
        '<span>Secure • Private • Trusted</span>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

else:
    n_logo, n_home, n_dash, n_hist, n_cta, n_av = st.columns([3.0, 0.9, 1.15, 0.95, 1.05, 0.45], gap="small")
    with n_logo:
        st.markdown(
            '<div class="brand-wrap">'
            '<svg width="36" height="36" viewBox="0 0 40 40" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<circle cx="20" cy="20" r="18" fill="#EFF6FF" stroke="#2563EB" stroke-width="2.2"/>'
            '<rect x="17" y="10" width="6" height="20" rx="2" fill="#2563EB"/>'
            '<rect x="10" y="17" width="20" height="6" rx="2" fill="#2563EB"/>'
            '</svg>'
            '<div class="brand-text-col">'
            '<span class="brand-text">NeuroScan AI<span class="brand-dot">.</span></span>'
            '<span class="brand-sub">Brain MRI Review Assistant</span>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )
    with n_home:
        if st.button("⌂ Home", key="nav_back_home", use_container_width=True):
            go("Landing")
    with n_dash:
        if st.session_state["logged_in"]:
            if st.button("⊞ Dashboard", type="primary" if view == "Dashboard" else "secondary", use_container_width=True):
                go("Dashboard")
    with n_hist:
        if st.session_state["logged_in"]:
            if st.button("◷ History", type="primary" if view == "History" else "secondary", use_container_width=True):
                go("History")
    with n_cta:
        if st.session_state["logged_in"]:
            if st.button("↪ Sign Out", use_container_width=True):
                st.session_state["logged_in"] = False
                st.session_state["username"] = ""
                st.session_state["reviewer_name"] = ""
                reset_workspace_state()
                go("Landing")
        else:
            if st.button("Sign In", type="primary", use_container_width=True):
                go("Auth")
    with n_av:
        if st.session_state["logged_in"]:
            st.markdown(f'<div style="text-align:right; padding-top:2px;"><span class="avatar-circle">{initials}</span></div>', unsafe_allow_html=True)
    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)


# ==================== LANDING PAGE ====================
if view == "Landing":
    st.markdown(
        '<div id="home" class="hero-section-bg">'
        '<div class="hero-badge">✦ &nbsp;AI-Powered Brain Scan Analysis</div>'
        '<div class="hero-title">Smarter Brain<br>Scan Analysis<br>with <span>NeuroScan AI</span></div>'
        '<div class="hero-sub">Upload your Brain MRI scans and get an intelligent first draft report with ease. Fast. Secure. Reliable.</div>'
        '<div class="trust-row">'
        '<div class="trust-item"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M12 22s8-4 8-10V5l-8-3-8 3v7c0 6 8 10 8 10z"/></svg><div><div class="trust-title">Secure & Private</div><div class="trust-desc">Your data is safe</div></div></div>'
        '<div class="trust-item"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><polygon points="13 2 3 14 12 14 11 22 21 10 12 10 13 2"/></svg><div><div class="trust-title">Fast Analysis</div><div class="trust-desc">Get results quickly</div></div></div>'
        '<div class="trust-item"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><circle cx="12" cy="12" r="9"/><path d="M12 8v8M8 12h8"/></svg><div><div class="trust-title">AI-Powered</div><div class="trust-desc">Smart insights</div></div></div>'
        '</div>'
        '</div>',
        unsafe_allow_html=True,
    )

    hb1, _ = st.columns([1.4, 5.2], gap="small")
    with hb1:
        if st.button("Get Started Free →", type="primary", use_container_width=True):
            go("Dashboard" if st.session_state["logged_in"] else "Auth")

    st.markdown('<div id="how-it-works" class="section-anchor"><div class="eyebrow">— HOW IT WORKS</div><div class="section-heading">3 Simple Steps to Check a Scan</div></div>', unsafe_allow_html=True)

    f1, f2, f3 = st.columns(3, gap="medium")
    with f1:
        st.markdown('<div class="web-card"><h3>1. Upload Scan Photos</h3><p>Add one or more Brain MRI photos of a patient. You can see all of them clearly side by side on one screen.</p></div>', unsafe_allow_html=True)
    with f2:
        st.markdown('<div class="web-card"><h3>2. Spot Problems Fast</h3><p>The app quickly points out photos that look unusual and writes a simple first note so doctors save time.</p></div>', unsafe_allow_html=True)
    with f3:
        st.markdown('<div class="web-card"><h3>3. Save & Download Report</h3><p>Doctors can change the note if needed, save the report, and download it later anytime from the History page.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div id="about" class="page-banner"><h2>About This App</h2><p>Why we built this simple helper for Brain MRI checks</p></div>', unsafe_allow_html=True)
    a1, a2 = st.columns(2, gap="medium")
    with a1:
        st.markdown('<div class="web-card"><h3>Why This App Helps</h3><p>Checking many brain scan photos takes a lot of time. This app puts all photos, warning signs, and simple notes together so doctors can work faster and focus more on helping patients.</p></div><div class="web-card"><h3>Who Can Use It</h3><p>Made for doctors and hospital staff who want a quick, easy first look at brain scan photos before writing the final report.</p></div>', unsafe_allow_html=True)
    with a2:
        st.markdown('<div class="web-card"><h3>Doctors Decide Everything</h3><p>Every note written by this app is only a <strong>first draft</strong>. Doctors always check the photos, edit the note if they want, and give the final approval.</p></div><div class="web-card"><h3>Easy Saved Records</h3><p>All checked cases are kept neatly in <strong>History</strong> with the Case ID, date, doctor name, and scan photos list—ready to download anytime.</p></div>', unsafe_allow_html=True)

    st.markdown('<div class="section-divider"></div>', unsafe_allow_html=True)
    st.markdown('<div id="features" class="page-banner"><h2>Key Features & Safety Limits</h2><p>Important limits so this app is always used safely</p></div>', unsafe_allow_html=True)
    l1, l2 = st.columns(2, gap="medium")
    with l1:
        st.markdown('<div class="web-card"><h3>1. Helper Only, Not Final Result</h3><p>This app only helps doctors look at scans faster. It does <strong>not</strong> give a final health answer and cannot replace a real doctor.</p></div><div class="web-card"><h3>2. Checks Only the Photo</h3><p>The app only sees the uploaded scan photo. It does not know the patient\'s past health, pain, or other test reports.</p></div>', unsafe_allow_html=True)
    with l2:
        st.markdown('<div class="web-card"><h3>3. Does Not Measure Size</h3><p>It only tells what type a scan might look like. It does not measure size or mark the exact spot on the brain.</p></div><div class="web-card"><h3>4. Always Ask a Doctor</h3><p>A trained doctor must always check every flagged photo and note before starting any treatment.</p></div>', unsafe_allow_html=True)


# ==================== LOGIN / SIGN UP VIEW ====================
elif view == "Auth":
    st.markdown("<div style='height:14px;'></div>", unsafe_allow_html=True)
    left_auth, _, right_auth = st.columns([1.18, 0.10, 1.02], gap="large")

    with left_auth:
        st.markdown(
            '<div class="auth-left-box">'
            '<div class="auth-kicker">✦ AI-POWERED WORKSPACE</div>'
            '<div class="auth-hero-title">Welcome to<br>NeuroScan <span>AI</span></div>'
            '<div class="auth-hero-sub">Sign in to access your private Brain MRI review dashboard, flagged scan insights, and saved reports.</div>'
            '<div class="auth-feature-list">'
            '<div class="auth-feature-item"><div class="auth-feature-num">1</div><div class="auth-feature-text">Upload & review multi-slice MRI scans side by side</div></div>'
            '<div class="auth-feature-item"><div class="auth-feature-num">2</div><div class="auth-feature-text">Instant flagged case alerts with match scores</div></div>'
            '<div class="auth-feature-item"><div class="auth-feature-num">3</div><div class="auth-feature-text">Per-user isolated history & downloadable reports</div></div>'
            '</div>'
            '</div>',
            unsafe_allow_html=True,
        )

    with right_auth:
        with st.container(border=True):
            st.markdown(
                '<div class="auth-card-head">'
                '<div class="auth-card-title">Access Your Account</div>'
                '<div class="auth-card-sub">Continue to NeuroScan AI Dashboard</div>'
                '</div>',
                unsafe_allow_html=True,
            )

            tab_login, tab_signup = st.tabs(["Login", "Sign Up"])

            with tab_login:
                with st.form("login_form"):
                    u = st.text_input("Username", placeholder="Enter your username", label_visibility="collapsed")
                    p = st.text_input("Password", type="password", placeholder="Enter your password", label_visibility="collapsed")
                    r_chk, r_fg = st.columns([1, 1])
                    with r_chk:
                        st.checkbox("Remember me", value=True)
                    with r_fg:
                        st.markdown(
                            "<div style='text-align:right; padding-top:8px; font-size:13.5px; font-weight:600; color:#2563EB;'>Forgot Password?</div>",
                            unsafe_allow_html=True,
                        )
                    st.markdown("<div style='height:10px;'></div>", unsafe_allow_html=True)
                    if st.form_submit_button("→  Login", type="primary", use_container_width=True):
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
                    st.markdown("<div style='height:8px;'></div>", unsafe_allow_html=True)
                    if st.form_submit_button("Create Account", type="primary", use_container_width=True):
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

        st.markdown("<div style='height:12px;'></div>", unsafe_allow_html=True)
        _, back_col, _ = st.columns([1, 1.25, 1])
        with back_col:
            if st.button("← Back to Home", type="secondary", use_container_width=True):
                go("Landing")


# ==================== DASHBOARD (PER-USER PERSISTENT STORAGE) ====================
elif view == "Dashboard":
    if not st.session_state["logged_in"]:
        go("Auth")

    model, classes, tf, model_ready = load_model()
    if not model_ready:
        st.error("Scan checker file is missing. Please contact the team.")
        st.stop()

    bottom_key = f"uploader_bottom_{current_username}"
    active_items = load_active_uploads(current_username)

    results = []
    if active_items:
        for i, (fname, fpath, img) in enumerate(active_items, start=1):
            pred_cls, conf, prob_map = predict_slice(img, model, classes, tf)
            results.append({
                "slice_id": i,
                "filename": fname,
                "image_path": fpath,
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
        f'<div class="status-bar">'
        f'<div class="status-left">'
        f'<span class="pill-ready"><span class="pill-ready-dot"></span>Ready</span>'
        f'<span class="welcome-text">Welcome, {st.session_state["reviewer_name"]}</span>'
        f'</div>'
        f'<div>{alert_pill}</div>'
        f'</div>',
        unsafe_allow_html=True,
    )

    k1, k2, k3 = st.columns(3, gap="medium")
    with k1:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-icon-box"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><rect x="3" y="3" width="18" height="18" rx="2"/><circle cx="8.5" cy="8.5" r="1.5"/><polyline points="21 15 16 10 5 21"/></svg></div>'
            f'<div class="kpi-content"><div class="kpi-label">Photos Added</div><div class="kpi-value-row"><span class="kpi-value">{total_slices}</span><span class="kpi-sub">This Patient</span></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k2:
        card_cls = "kpi-card kpi-card-alert" if flagged_count else "kpi-card"
        icon_cls = "kpi-icon-box kpi-icon-alert" if flagged_count else "kpi-icon-box"
        stroke_c = "#DC2626" if flagged_count else "#2563EB"
        sub_c = "#DC2626" if flagged_count else "#2563EB"
        st.markdown(
            f'<div class="{card_cls}">'
            f'<div class="{icon_cls}"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="{stroke_c}" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M4 15s1-1 4-1 5 2 8 2 4-1 4-1V3s-1 1-4 1-5-2-8-2-4 1-4 1z"/><line x1="4" y1="22" x2="4" y2="15"/></svg></div>'
            f'<div class="kpi-content"><div class="kpi-label">Need Closer Look</div><div class="kpi-value-row"><span class="kpi-value" style="color:{sub_c if flagged_count else "#0F172A"};">{flagged_count}</span><span class="kpi-sub" style="color:{sub_c};">Flagged</span></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )
    with k3:
        st.markdown(
            f'<div class="kpi-card">'
            f'<div class="kpi-icon-box"><svg width="24" height="24" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"><path d="M14 2H6a2 2 0 0 0-2 2v16a2 2 0 0 0 2 2h12a2 2 0 0 0 2-2V8z"/><polyline points="14 2 14 8 20 8"/><line x1="16" y1="13" x2="8" y2="13"/><line x1="16" y1="17" x2="8" y2="17"/></svg></div>'
            f'<div class="kpi-content"><div class="kpi-label">Your Saved Reports</div><div class="kpi-value-row"><span class="kpi-value">{len(history)}</span><span class="kpi-sub">In History</span></div></div>'
            f'</div>',
            unsafe_allow_html=True,
        )

    if not results:
        empty_html = (
            '<div class="empty-state-card">'
            '<div class="corner-plus-left">'
            '<svg width="86" height="86" viewBox="0 0 100 100" fill="none">'
            '<rect x="20" y="12" width="7" height="24" rx="2" fill="#DBEAFE"/>'
            '<rect x="11.5" y="20.5" width="24" height="7" rx="2" fill="#DBEAFE"/>'
            '<rect x="52" y="42" width="5" height="18" rx="2" fill="#E0ECFF"/>'
            '<rect x="45.5" y="48.5" width="18" height="5" rx="2" fill="#E0ECFF"/>'
            '</svg>'
            '</div>'
            '<svg width="110" height="90" viewBox="0 0 118 96" fill="none" xmlns="http://www.w3.org/2000/svg">'
            '<path d="M6 48 H26 L32 34 L38 62 L44 48 H74 L80 34 L86 62 L92 48 H112" stroke="#BFDBFE" stroke-width="2.5" stroke-linecap="round" stroke-linejoin="round"/>'
            '<rect x="34" y="14" width="50" height="66" rx="10" fill="#EFF6FF" stroke="#60A5FA" stroke-width="2.5"/>'
            '<rect x="47" y="8" width="24" height="11" rx="4" fill="#93C5FD"/>'
            '<circle cx="59" cy="42" r="13" fill="#DBEAFE" stroke="#3B82F6" stroke-width="2"/>'
            '<path d="M53 42 H65 M59 36 V48" stroke="#2563EB" stroke-width="2.5" stroke-linecap="round"/>'
            '<rect x="44" y="62" width="30" height="4" rx="2" fill="#BFDBFE"/>'
            '<rect x="49" y="70" width="20" height="4" rx="2" fill="#DBEAFE"/>'
            '<circle cx="82" cy="74" r="13" fill="#2563EB"/>'
            '<path d="M77 74 H87 M82 69 V79" stroke="#FFFFFF" stroke-width="2.5" stroke-linecap="round"/>'
            '</svg>'
            '<div class="empty-title">Ready to review a new scan</div>'
            '<div class="empty-desc">Upload one or more Brain MRI scan photos (JPG or PNG) below to check them side by side and prepare a simple first draft report.</div>'
            '</div>'
        )
        st.markdown(empty_html, unsafe_allow_html=True)
        _, mid_btn, _ = st.columns([1.6, 1.0, 1.6])
        with mid_btn:
            st.markdown('<div style="margin-top:-52px;">', unsafe_allow_html=True)
            new_uploads = st.file_uploader(
                "Upload Photos",
                type=["jpg", "jpeg", "png"],
                accept_multiple_files=True,
                label_visibility="collapsed",
                key=bottom_key,
            )
            st.markdown('</div>', unsafe_allow_html=True)
            if new_uploads:
                save_active_uploads(current_username, new_uploads)
                reset_workspace_state()
                st.rerun()
    else:
        if "active_idx" not in st.session_state or st.session_state["active_idx"] >= total_slices:
            st.session_state["active_idx"] = 0

        col_left, col_mid, col_right = st.columns([1.0, 1.35, 1.5], gap="medium")

        with col_left:
            if st.button("↻ Upload New Scans", use_container_width=True):
                clear_active_uploads(current_username)
                reset_workspace_state()
                st.rerun()

            st.markdown(f'<div class="sec-header" style="margin-top:12px;">SCAN PHOTOS ({total_slices})</div>', unsafe_allow_html=True)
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
                        _, _, thumb_img = active_items[idx]
                        with t_cols[offset]:
                            st.image(thumb_img, use_container_width=True)
                            is_active = (idx == st.session_state["active_idx"])
                            label = f"▶ #{r['slice_id']}" if is_active else f"#{r['slice_id']} {'⚠' if r['flagged'] else '✓'}"
                            if st.button(label, key=f"slice_btn_{idx}", use_container_width=True, type="primary" if is_active else "secondary"):
                                st.session_state["active_idx"] = idx
                                st.rerun()

        active_idx = st.session_state["active_idx"]
        active = results[active_idx]
        _, _, active_img = active_items[active_idx]

        with col_mid:
            st.markdown(f'<div class="sec-header">SELECTED PHOTO — {active["slice_id"]}/{total_slices}</div>', unsafe_allow_html=True)
            st.image(active_img, use_container_width=True)
            badge_html = '<span class="badge-alert">⚠ Needs Check</span>' if active["flagged"] else '<span class="badge-ok">✓ Looks Normal</span>'
            st.markdown(
                f'<div class="web-card" style="margin-top:8px; padding:18px;">'
                f'<div style="font-size:16px; font-weight:700; color:#0F172A; margin-bottom:8px;">Match Score: {active["confidence"]:.1%}</div>'
                f'{badge_html}'
                f'<span class="badge-info">{active["predicted_class"].capitalize()}</span>'
                f'<span class="badge-info">{active["filename"]}</span>'
                f'</div>',
                unsafe_allow_html=True,
            )

        with col_right:
            st.markdown('<div class="sec-header">FIRST DRAFT NOTE</div>', unsafe_allow_html=True)
            case_id_input = st.text_input("Patient / Case ID", value=f"CASE-{datetime.now().strftime('%Y%m%d-%H%M')}")

            case_sig = (current_username, tuple((r["slice_id"], r["predicted_class"], round(r["confidence"], 3)) for r in results))
            if st.session_state.get("case_sig") != case_sig:
                with st.spinner("Writing first draft note..."):
                    st.session_state["summary_text"] = generate_summary(case_id_input, results, api_key=api_key)
                    st.session_state["case_sig"] = case_sig

            edited_summary = st.text_area("Edit Note Below", value=st.session_state["summary_text"], height=260)
            st.markdown('<div class="notice-box"><strong>Note:</strong> This is only a first draft. A doctor must check and approve the final report.</div>', unsafe_allow_html=True)

            b1, b2, b3 = st.columns([1, 1.2, 1.3], gap="small")
            with b1:
                if st.button("Rewrite Note", use_container_width=True):
                    st.session_state["summary_text"] = generate_summary(case_id_input, results, api_key=api_key)
                    st.rerun()
            with b2:
                if st.button("Save for Review", use_container_width=True):
                    save_report_with_images(
                        username=current_username,
                        reviewer_name=st.session_state["reviewer_name"],
                        case_id=case_id_input,
                        status_label="Flagged for Senior Review",
                        results=results,
                        active_items=active_items,
                        summary_text=edited_summary,
                    )
                    st.toast("Saved to your History with images!", icon="⚠️")
                    st.rerun()
            with b3:
                if st.button("Approve & Save", type="primary", use_container_width=True):
                    save_report_with_images(
                        username=current_username,
                        reviewer_name=st.session_state["reviewer_name"],
                        case_id=case_id_input,
                        status_label="Approved & Signed Off",
                        results=results,
                        active_items=active_items,
                        summary_text=edited_summary,
                    )
                    st.toast("Report & scan images saved to History!", icon="✅")
                    st.rerun()


# ==================== REPORT HISTORY (PER USER WITH SAVED IMAGES) ====================
elif view == "History":
    if not st.session_state["logged_in"]:
        go("Auth")

    st.markdown(f'<div class="page-banner" style="padding:32px; margin-top:8px;"><h2>Saved Reports</h2><p>{len(history)} Report(s) Saved for {st.session_state["reviewer_name"]}</p></div>', unsafe_allow_html=True)

    if not history:
        st.markdown(
            '<div class="empty-state-card">'
            '<div class="empty-title">No saved reports yet</div>'
            '<div class="empty-desc">Review a scan on the <strong>Dashboard</strong> and click <strong>Approve & Save</strong> or <strong>Save for Review</strong> to keep it here.</div>'
            '</div>',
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
                st.write(f"**Doctor:** {h.get('reviewer')} | **Photos:** {h.get('total_slices')} | **Flagged:** {h.get('flagged_count')}")
                slices = h.get("slices", [])
                if slices:
                    st.markdown("**Saved Scan Photos:**")
                    img_cols = st.columns(min(len(slices), 4), gap="small")
                    for s_i, s in enumerate(slices):
                        img_p = s.get("image_path", "")
                        if img_p and os.path.exists(img_p):
                            with img_cols[s_i % len(img_cols)]:
                                st.image(
                                    img_p,
                                    caption=f"#{s.get('slice_id')} · {str(s.get('predicted_class', '')).capitalize()}",
                                    use_container_width=True,
                                )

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

                st.text_area("Saved Note", value=h.get("summary", ""), height=180, key=f"hist_txt_{current_username}_{idx}", disabled=True)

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
                st.download_button("Download Report (.txt)", data=report_txt, file_name=f"{h.get('case_id')}.txt", mime="text/plain", key=f"dl_{current_username}_{idx}")

        st.write("")
        if st.button("Clear My Saved History"):
            clear_user_history(current_username)
            st.rerun()


# -------------------- DARK FOOTER (Landing Page ONLY) --------------------
if view == "Landing":
    st.markdown(
        '<div id="contact" class="dark-footer">'
        '<div style="display:flex; flex-wrap:wrap; justify-content:space-between; gap:24px;">'
        '<div style="flex:1.2; min-width:240px;">'
        '<div style="font-size:22px; font-weight:800; color:#FFFFFF; margin-bottom:10px;">NeuroScan AI<span style="color:#2563EB;">.</span></div>'
        '<div class="footer-text">A simple helper to check Brain MRI scan photos fast and keep every patient report neatly saved in one place.</div>'
        '</div>'
        '<div style="flex:1; min-width:200px;">'
        '<div class="footer-title">Quick Info</div>'
        '<div class="footer-text">Easy scan check tool for doctors and hospital staff.<br>Team AI-TEAM-022 · Mars Shot X Hackathon.</div>'
        '</div>'
        '<div style="flex:1; min-width:200px;">'
        '<div class="footer-title">Safety Note</div>'
        '<div class="footer-text">Helper tool only — not a final health result.<br>Always check with a trained doctor.</div>'
        '</div>'
        '</div>'
        '<div class="footer-bottom">Copyright © 2026 NeuroScan AI (Team AI-TEAM-022) &nbsp;|&nbsp; All Rights Reserved</div>'
        '</div>',
        unsafe_allow_html=True,
    )