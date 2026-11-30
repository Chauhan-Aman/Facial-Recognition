# Project Startup Guide

This is a client-side static web application powered by `@vladmandic/face-api` (TensorFlow.js 4.22.0) running off the main thread in a Web Worker (`OffscreenCanvas`) with local model weights in `./models/`.

## Why a Local Server Is Required

Opening `index.html` directly via `file://` will fail because:
1. Browsers block `fetch()` requests to local model manifest/shard files (`./models/*`) and Web Worker script imports (`./scripts/inference.worker.js`) due to `file://` origin restrictions.
2. `navigator.mediaDevices.getUserMedia()` (webcam access) and Service Worker registration (`./sw.js`) require a secure context (`http://localhost` or `https://`).

---

## How to Start the Project

### Option 1: Python Built-in HTTP Server (Used Here)
From the project root (`Facial-Recognition/`):

```powershell
python -m http.server 8000
```

Then open in your browser:
- `http://localhost:8000/`

Stop the server anytime with `Ctrl + C` in the terminal.

### Option 2: Node.js (`npx`)
```powershell
npx serve . -l 8000
```
or:
```powershell
npx http-server -p 8000
```

### Option 3: VS Code Live Server
1. Install the **Live Server** extension in VS Code.
2. Right-click `index.html` and select **Open with Live Server**.

---

## Automated E2E Verification

To run the headless Chromium Playwright verification suite (uses fake webcam stream + real local portrait fixture):

```powershell
npm install
npm test
```

---

## Browser Features & Fallback Notes

- **Camera Permission & Photo Mode:** Allow webcam access when prompted. If camera access is denied or unavailable, click **Analyze a Photo** on the permission screen to test any local PNG/JPEG photo offline.
- **Fast Startup vs. Accuracy:** Startup loads only `TinyFace` + `tinyLandmark` + `ageGender` + `faceExpression` (~1.05 MB) inside the inference Web Worker, with automatic adaptive resolution scaling (`320` / `224` / `160`). Switch to **SSD MobileNet** or enable **Identity** mode from the topbar whenever needed.
- **Offline Caching:** After the first load on `http://localhost` or `https://`, `./sw.js` caches ML model shards and app assets for offline use.
