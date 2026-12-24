import os
import json
import shutil
from datetime import datetime
from PIL import Image

MODELS_DIR = "models"
USERS_PATH = os.path.join(MODELS_DIR, "users.json")
HISTORY_PATH = os.path.join(MODELS_DIR, "report_history.json")
ACTIVE_SCANS_DIR = os.path.join(MODELS_DIR, "active_scans")
SAVED_SCANS_DIR = os.path.join(MODELS_DIR, "saved_scans")

DEFAULT_USERS = {
    "radiologist": {"password": "mri2026", "name": "Dr. Radiologist"},
    "admin": {"password": "admin123", "name": "Admin Reviewer"},
}


def _safe_name(text: str) -> str:
    return "".join(c if c.isalnum() or c in "-_." else "_" for c in text)


# -------------------- USERS --------------------
def load_users() -> dict:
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
    os.makedirs(MODELS_DIR, exist_ok=True)
    users = load_users()
    users[username] = {"password": password, "name": full_name}
    with open(USERS_PATH, "w", encoding="utf-8") as f:
        json.dump(users, f, indent=2)


# -------------------- ACTIVE WORKSPACE (PER USER) --------------------
def get_user_active_dir(username: str) -> str:
    path = os.path.join(ACTIVE_SCANS_DIR, _safe_name(username))
    os.makedirs(path, exist_ok=True)
    return path


def save_active_uploads(username: str, uploaded_files) -> list:
    """Save newly uploaded Streamlit files immediately to disk for this user."""
    user_dir = get_user_active_dir(username)
    # Clear old active scans before saving new batch
    for f in os.listdir(user_dir):
        fp = os.path.join(user_dir, f)
        if os.path.isfile(fp):
            os.remove(fp)

    saved_paths = []
    for idx, f in enumerate(uploaded_files, start=1):
        img = Image.open(f).convert("RGB")
        safe_orig = _safe_name(f.name)
        dest_name = f"{idx:02d}_{safe_orig}.png"
        dest_path = os.path.join(user_dir, dest_name)
        img.save(dest_path, format="PNG")
        saved_paths.append((f.name, dest_path))
    return saved_paths


def load_active_uploads(username: str) -> list:
    """Load persisted active scans for this user: list of (original_name, path, PIL.Image)."""
    user_dir = os.path.join(ACTIVE_SCANS_DIR, _safe_name(username))
    if not os.path.exists(user_dir):
        return []
    files = sorted(f for f in os.listdir(user_dir) if f.lower().endswith(".png"))
    items = []
    for fname in files:
        fp = os.path.join(user_dir, fname)
        try:
            img = Image.open(fp).convert("RGB")
            # Strip prefix "01_" and trailing ".png" for clean display name
            display_name = fname[3:-4] if len(fname) > 7 and fname[2] == "_" else fname
            items.append((display_name, fp, img))
        except Exception:
            continue
    return items


def clear_active_uploads(username: str):
    user_dir = os.path.join(ACTIVE_SCANS_DIR, _safe_name(username))
    if os.path.exists(user_dir):
        shutil.rmtree(user_dir, ignore_errors=True)


# -------------------- REPORT HISTORY (PER USER) --------------------
def load_all_history() -> list:
    if os.path.exists(HISTORY_PATH):
        try:
            with open(HISTORY_PATH, "r", encoding="utf-8") as f:
                return json.load(f)
        except Exception:
            return []
    return []


def load_user_history(username: str) -> list:
    if not username:
        return []
    return [h for h in load_all_history() if h.get("owner") == username]


def save_report_with_images(
    username: str,
    reviewer_name: str,
    case_id: str,
    status_label: str,
    results: list,
    active_items: list,
    summary_text: str,
) -> dict:
    """Permanently copy active MRI images into saved_scans/<user>/<case_id>/ and append to JSON."""
    os.makedirs(MODELS_DIR, exist_ok=True)
    clean_case_id = case_id.strip() or f"CASE-{datetime.now().strftime('%Y%m%d-%H%M')}"
    safe_case = _safe_name(clean_case_id)
    case_dir = os.path.join(SAVED_SCANS_DIR, _safe_name(username), safe_case)
    os.makedirs(case_dir, exist_ok=True)

    saved_slices = []
    for idx, r in enumerate(results):
        _, _, pil_img = active_items[idx]
        img_filename = f"slice_{r['slice_id']:02d}.png"
        img_path = os.path.join(case_dir, img_filename)
        pil_img.convert("RGB").save(img_path, format="PNG")
        saved_slices.append({
            "slice_id": r["slice_id"],
            "filename": r["filename"],
            "image_path": img_path,
            "predicted_class": r["predicted_class"],
            "confidence": round(r["confidence"], 4),
            "flagged": r["flagged"],
        })

    entry = {
        "owner": username,
        "case_id": clean_case_id,
        "timestamp": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "reviewer": reviewer_name,
        "status": status_label,
        "total_slices": len(results),
        "flagged_count": sum(1 for r in results if r["flagged"]),
        "slices": saved_slices,
        "summary": summary_text,
    }

    all_hist = load_all_history()
    all_hist.insert(0, entry)
    with open(HISTORY_PATH, "w", encoding="utf-8") as f:
        json.dump(all_hist, f, indent=2)
    return entry


def clear_user_history(username: str):
    if os.path.exists(HISTORY_PATH):
        remaining = [h for h in load_all_history() if h.get("owner") != username]
        with open(HISTORY_PATH, "w", encoding="utf-8") as f:
            json.dump(remaining, f, indent=2)
    user_scan_dir = os.path.join(SAVED_SCANS_DIR, _safe_name(username))
    if os.path.exists(user_scan_dir):
        shutil.rmtree(user_scan_dir, ignore_errors=True)