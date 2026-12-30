# MaizeGuard AI — Automated Maize Foliar Disease Classification, Severity Grading & Yield-Loss Assessment

End-to-end deep learning decision-support system built with **Google Colab (TensorFlow/Keras + OpenCV)**, **FastAPI**, and **React.js (Vite)** using the **Zenodo Maize Leaf Disease Dataset (`12609449`)**.

---

## Project Structure

```text
mcdp/
├── MaizeGuard_Colab_Pipeline.ipynb   # Google Colab notebook (EDA, K-Means ROI, CNN training, Grad-CAM)
├── backend/
│   ├── main.py                       # FastAPI server (/health, /predict, /history)
│   ├── requirements.txt              # Pinned Python dependencies (numpy==2.0.2 for TF compatibility)
│   └── models/                       # Place downloaded maizeguard_cnn_best.keras here
└── frontend/
    ├── package.json
    ├── vite.config.js
    ├── index.html
    └── src/
        ├── App.jsx                   # MaizeGuard AI dashboard UI
        ├── main.jsx
        └── index.css
```

---

## Team Replication Guide (Exact Steps for 100% Consistent Output)

Follow these 3 parts **in exact order**. Every teammate will get the same 4-class model, `keras-cnn` mode, and Grad-CAM output.

### Prerequisites
- **Google Account** (for Google Colab + Google Drive)
- **Python 3.11 or 3.12** (64-bit) — *Do NOT use Python 3.13+ or 3.15 for the backend, because TensorFlow wheels require Python 3.10–3.12.*
- **Node.js 18+** (includes `npm`)
- **Git**

---

### Part 1: Train the 4-Class CNN in Google Colab

1. Clone this repository:
   ```bash
   git clone https://github.com/ytush/maizeguard-ai.git
   cd maizeguard-ai
   ```
2. Open **[Google Colab](https://colab.research.google.com/)**.
3. Click **File → Upload notebook** and select `MaizeGuard_Colab_Pipeline.ipynb`.
4. Select GPU runtime: **Runtime → Change runtime type → T4 GPU → Save**.
5. Click **Runtime → Run all** and approve the Google Drive mount prompt.
6. Verify the notebook outputs:
   - **Section 2** downloads and extracts all 5 Zenodo `12609449` archives automatically. You should see the exact folder counts below:

   ![Colab Section 2 Dataset Extraction](docs/images/colab-dataset-extraction.png)

   - **Section 3** finds all **4 classes** (`Healthy`, `Turcicum_Leaf_Blight`, `Common_Rust`, `Cercospora_Leaf_Spot`) — 2,974 images before deduplication.
   - **Section 5** trains `MaizeGuard_CNN` and saves `maizeguard_cnn_best.keras` to Google Drive at:
     `MyDrive/MaizeGuard_AI/maizeguard_cnn_best.keras`
   - **Section 6** prints Accuracy, Precision, Recall, F1-score, and the Confusion Matrix.
7. Download `maizeguard_cnn_best.keras` from Google Drive and place it at:
   ```text
   backend/models/maizeguard_cnn_best.keras
   ```
   *(Create the `backend/models/` folder if it does not exist.)*

---

### Part 2: Start the FastAPI Backend (Python 3.11 / 3.12)

> **Important:** `requirements.txt` pins `numpy==2.0.2`. Do not upgrade NumPy to `2.4+` or TensorFlow will fail with an `np_dtypes` import error.

#### Windows (PowerShell)
```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\pip install -r requirements.txt tensorflow
.\.venv\Scripts\python.exe -m uvicorn main:app --host 127.0.0.1 --port 8000
```

#### macOS / Linux
```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt tensorflow
uvicorn main:app --host 127.0.0.1 --port 8000
```

#### Verify Backend Mode
Open **http://127.0.0.1:8000/health** in your browser. You should see:
```json
{
  "status": "ok",
  "model_mode": "keras-cnn",
  "classes": [
    "Cercospora_Leaf_Spot",
    "Common_Rust",
    "Healthy",
    "Turcicum_Leaf_Blight"
  ]
}
```
*(If `maizeguard_cnn_best.keras` is missing, `model_mode` falls back to `"cv-heuristic"`.)*

---

### Part 3: Start the React.js Frontend

Open a **second terminal** in the repository root:

```bash
cd frontend
npm install
npm run dev
```

Open **http://localhost:5173/** in your browser:
1. Check the top-right status pill: it must say **`API Online • Mode: keras-cnn`**.
2. Upload any maize leaf image (e.g. from `Testing.zip` in Zenodo `12609449`) and click **Analyze Leaf**.
3. Confirm all 4 visual panels render:
   - `1. Original (224×224)`
   - `2. K-Means (K=2) Leaf Mask`
   - `3. Segmented Leaf ROI`
   - `4. Attention / Grad-CAM Overlay`

---

## Expected Live Application Output

When running in **`keras-cnn`** mode, uploading a test maize leaf image produces the disease prediction, confidence score, infected leaf area %, `0–9` severity grade, qualitative yield-loss risk band, 4-panel visual evidence, recommended action, and scan history:

![MaizeGuard AI Live Prediction Result](docs/images/maizeguard-live-result.jpg)

In the verified run above (`maize_test_image01.webp`):
- **Predicted Disease:** Turcicum Leaf Blight (`96.96%` confidence)
- **Infected Leaf Area:** `3.54%` (diseased pixels inside `K=2` leaf ROI)
- **0–9 Severity Grade:** `1 / 9` (`Mild`)
- **Potential Yield-Loss Risk:** `LOW (1–5%)`

---

## Troubleshooting

| Issue | Cause | Fix |
|---|---|---|
| Blank white screen at `localhost:5173` | Missing `vite.config.js` or stale Vite cache | Ensure `frontend/vite.config.js` exists and restart `npm run dev` |
| `API Online • Mode: cv-heuristic` | `maizeguard_cnn_best.keras` not in `backend/models/` | Download from Drive into `backend/models/maizeguard_cnn_best.keras` and restart `uvicorn` |
| `No matching distribution found for tensorflow` | Using Python 3.13+ or 3.15 | Recreate `.venv` with Python **3.11** or **3.12** |
| `AttributeError: ... '_tf_api_names'` | NumPy `2.4+` installed | Run `pip install "numpy==2.0.2"` inside `.venv` |
