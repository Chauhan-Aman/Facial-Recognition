# Future Scope & Next-Stage Roadmap

With core bugs resolved, ML inference optimized, the UI redesigned, and legacy assets cleaned up (see `improvements.md`), this document tracks future enhancements and completed upgrades.

---

## 1. True Identity Recognition (1:N Face Matching)

- [x] **Opt-In Subject Enrollment (`localStorage`)**
  - Added an opt-in **Identity** toggle (`#toggle-identity`) that lazy-loads `face_recognition_model` (~6.46 MB) only when enabled.
  - Supports enrolling labeled faces from either the live stream or captured/uploaded snapshots (up to 5 samples per subject), matching faces via Euclidean `FaceMatcher` (`0.55` threshold), and displaying matched names + distances in both canvas overlays and `SUBJECT READOUT`.

---

## 2. Next-Generation Inference & Runtime Performance

- [x] **Modern Runtime & Web Worker Offloading**
  - Upgraded `scripts/face-api.min.js` to `@vladmandic/face-api@1.7.15` (TensorFlow.js `4.22.0`).
  - Added `scripts/inference.worker.js` to offload all frame detection, face extraction, and attribute inference onto a dedicated Web Worker with `OffscreenCanvas` and zero-copy `ImageBitmap` transfers (with an automatic main-thread fallback for unsupported browsers).
  - *(Optional future evaluation: `@tensorflow/tfjs-backend-webgpu` once WebGPU support stabilizes across consumer browsers.)*
- [x] **Adaptive Input Resolution Scaling**
  - Automatically scales `TinyFaceDetectorOptions.inputSize` across `[160, 224, 320]` based on rolling inference latency (`> 65 ms` steps down, `< 28 ms` steps up).
- [x] **Model Directory Pruning**
  - Removed unused `./models/mtcnn_model-*` (~1.99 MB); retained `face_recognition_model-*` for opt-in Identity Mode.

---

## 3. Biometric Features & Inspector Enhancements

- [x] **Overlay Rendering on Snapshots & Uploaded Photos**
  - Added a synced `#snapshot-canvas` overlay over `#screenshot` highlighting detected faces (`#1`, `#2`, etc.) and visually tracking the active `#face-tabs` selection.
- [x] **Landmark-Based Liveness & Gaze Signals**
  - Computes Eye Aspect Ratio (EAR) blink detection and approximate head pose (`Center`, `Turned L/R`, `Up/Down`) directly from the 68 facial landmarks at zero extra model cost.
- [x] **Annotated Export (PNG & JSON)**
  - Added **PNG** (frame + precision box overlays) and **JSON** telemetry export buttons in the inspector footer.
- [x] **Session Emotion Timeline**
  - Records rolling dominant-emotion confidence history (up to 60 samples at 500 ms cadence) on a DPR-aware Canvas2D chart inside `SUBJECT READOUT` and includes `sessionTimeline` in JSON exports.

---

## 4. Offline Support & Automated Testing

- [x] **Progressive Web App (PWA) & Model Caching**
  - Added `manifest.webmanifest` and `sw.js` Service Worker (`facial-recognition-v2`: cache-first for `./models/*` & `face-api.min.js`, network-first with offline fallback for app shell assets).
- [x] **Automated Browser E2E Verification**
  - Added `tests/e2e.mjs` (`npm test`) using `playwright-core` + Chromium `--use-fake-device-for-media-stream` to verify Web Worker TF.js 4.22.0 inference, detector/landmark toggles, Skip/Replay Intro, Live/Snapshot switching, Photo Mode face detection + Identity enrollment/matching, JSON export, and mobile responsive layout.
