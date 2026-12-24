# NeuroScan AI — Brain MRI Review Assistant

**Team:** AI-TEAM-022  
**Event:** Mars Shot X Hackathon  
**Stack:** Python · Streamlit · PyTorch (`timm`) · Google Gemini API · Local JSON Storage

NeuroScan AI is a human-in-the-loop Brain MRI screening and preliminary report drafting web application. It is designed to help doctors and hospital staff upload 2D Brain MRI slices, quickly spot scans that may need a closer look, edit plain-text first-draft notes, and save per-user reports with full slice-level traceability.

---

## Key Features

- **Clean Medical-Themed Web Interface:**
  - Smooth single-page scrolling landing page (**Home → About → Limits**) with a royal-blue and soft sky-blue palette (`#2F7CF6`, `#E8F3FF`, `#0B1120`), large readable typography, and unified pill-shaped buttons (`999px`).
  - Distraction-free **split-card Login / Sign Up portal** (no footer on Auth, Dashboard, or History views).
  - Simple, everyday language throughout the UI so non-technical users and clinical staff can navigate effortlessly.
- **Per-User Workspace Isolation:**
  - Separate accounts via Login / Sign Up stored locally in `models/users.json`.
  - Each logged-in user gets a fresh, empty dashboard on login/signup and sees **only their own** saved reports in **History**.
  - Clearing history removes only the logged-in user's reports without affecting other accounts.
- **Multi-Slice Brain MRI Screening:**
  - Upload one or more `.jpg` / `.png` Brain MRI slices in a single patient batch.
  - Classifies slices across 4 classes: `glioma`, `meningioma`, `notumor`, and `pituitary` using a lightweight **`mobilenetv3_small_100`** CNN running directly on CPU.
  - Automatically flags any slice predicted as non-`notumor` for priority review.
  - Interactive thumbnail grid linked to an **Active View** displaying the confidence score, predicted class, and exact filename.
- **Editable, Zero-Markdown First-Draft Reports:**
  - Uses **Gemini** (`gemini-3.5-flash-lite` via `GEMINI_API_KEY`) to draft structured, plain-text screening notes free of messy markdown symbols.
  - Includes a deterministic Python fallback template so the workflow works even without an API key.
  - Human-in-the-loop controls let the reviewer **Rewrite Note**, **Save for Review**, or **Approve & Save**.
- **Traceable Report History & Export:**
  - Stores case-level reports locally in `models/report_history.json` with `owner`, `case_id`, `timestamp`, `reviewer`, `status`, and per-slice metadata.
  - Expandable history rows show a **Photo Details** table (`Photo #`, `File Name`, `Result`, `Match Score`, `Status`) and provide a one-click **`.txt` report download**.

---

## Project Structure

```text
ai-team-022-mri-assistant/
├── app.py                     # Main Streamlit web application (UI, Auth, Dashboard, History)
├── requirements.txt           # Python dependencies
├── README.md                  # Project documentation
├── src/
│   ├── model.py               # Model training script (MobileNetV3-Small)
│   ├── summarizer.py          # Gemini draft generator + deterministic fallback
│   └── evaluate.py            # Automated evaluation & LLM-as-a-Judge script
└── models/
    ├── mri_mobilenetv3.pth    # Trained PyTorch model weights
    ├── split_info.json        # Class labels and dataset split metadata
    ├── llm_eval_results.json  # Automated report safety evaluation results
    ├── users.json             # Local user accounts (created on Sign Up)
    └── report_history.json    # Per-user saved screening reports (created on Save)
```

---

## Setup & Installation (Windows)

Using a short virtual environment path (e.g., `C:\mri_venv`) avoids Windows Long Path (`Errno 2`) issues when installing PyTorch.

### 1. Open the Project Folder
```powershell
cd "C:\Users\Devendra\OneDrive\ドキュメント\Desktop\ai-team-022-mri-assistant"
```

### 2. Create & Activate the Virtual Environment
```powershell
python -m venv C:\mri_venv
C:\mri_venv\Scripts\activate
```

### 3. Upgrade `pip` & Install Dependencies
```powershell
python -m pip install --upgrade pip
pip install -r requirements.txt
```

### 4. (Optional) Set Your Gemini API Key
To generate live AI drafts instead of using the built-in fallback template, set your key in the same terminal session:

* **PowerShell:**
  ```powershell
  $env:GEMINI_API_KEY="your_api_key_here"
  ```
* **Command Prompt (CMD):**
  ```cmd
  set GEMINI_API_KEY=your_api_key_here
  ```

### 5. (Optional) Train Model & Run Evaluation
Skip this step if `models/mri_mobilenetv3.pth` and `models/llm_eval_results.json` already exist.
```powershell
python src/model.py
python src/evaluate.py
```

### 6. Run the Application
```powershell
streamlit run app.py
```

### Demo Login Credentials
* **Username:** `radiologist`
* **Password:** `mri2026`

*(You can also create a new account using the **Sign Up** tab.)*

---

## Evaluation Summary

- **Image Classification (`mobilenetv3_small_100`):** Evaluated on an unseen 20% test split (1,143 slices) with ~**92.8%–93.0% accuracy** and ~**0.93 macro F1**.
- **Report Safety (LLM-as-a-Judge):** Automated evaluation scoring drafts from **1 to 5** across five criteria:
  1. **Accurate** — Matches raw model outputs.
  2. **Complete** — Includes slice counts and limitations.
  3. **No Invented Findings** — Zero hallucinated clinical details.
  4. **Clear** — Plain-text, easy-to-read structure.
  5. **Cautious Wording** — Strictly non-diagnostic framing.

---

## Limitations & Safety Notice

- **Screening Aid Only:** NeuroScan AI is a prototype decision-support and drafting assistant—**not** a diagnostic medical device. Final diagnosis and sign-off must always be made by a qualified radiologist.
- **2D Open-Source Images:** Trained on 2D `.jpg`/`.png` MRI slices rather than 3D clinical DICOM volumes; patient metadata headers are not automatically parsed.
- **Classification Only:** Outputs class labels and confidence scores only—no tumor segmentation masks, bounding boxes, size measurements, or clinical staging.
- **Human-in-the-Loop Requirement:** Every flagged slice and generated note must be carefully reviewed and approved by a trained doctor before any clinical action.

---

## License & Credits

Built by **Team AI-TEAM-022** for the **Mars Shot X Hackathon**.  
Dataset Source: Open Brain MRI Dataset (4-class classification).