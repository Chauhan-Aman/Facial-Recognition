# Future Scope & Next-Stage Roadmap

With core bugs resolved, ML inference optimized, the UI redesigned, and legacy assets cleaned up (see `improvements.md`), this document tracks future enhancements and completed upgrades.

---

## 1. True Identity Recognition (1:N Face Matching)

- [x] **Opt-In Subject Enrollment (`localStorage`)**
  - Added an opt-in **Identity** toggle (`#toggle-identity`) that lazy-loads `face_recognition_model` (~6.46 MB) only when enabled.
  - Supports enrolling labeled faces from either the live stream or captured/uploaded snapshots (up to 5 samples per subject), matching faces via `faceapi.FaceMatcher` (`0.55` threshold), and displaying matched names + distances in both canvas overlays and `SUBJECT READOUT`.

---

## 2. Next-Generation Inference & Runtime Performance

- [ ] **Modern Runtime / WebGPU & Web Worker Offloading**
  - Evaluate migrating from legacy `face-api.min.js` to `@vladmandic/face-api` or MediaPipe Tasks Vision (`FaceLandmarker`) to support newer TensorFlow.js WebGL/WebGPU backends and WebAssembly SIMD.
  - Move frame preprocessing and inference onto a dedicated Web Worker with `OffscreenCanvas` so UI animations and interactions stay locked at 60 FPS even during heavy multi-face detection.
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
- [ ] **Session Emotion Timeline**
  - Record emotion probability trends over time for a session summary chart.

---

## 4. Offline Support & Automated Testing

- [x] **Progressive Web App (PWA) & Model Caching**
  - Added `manifest.webmanifest` and `sw.js` Service Worker (cache-first for `./models/*` & `face-api.min.js`, network-first with offline fallback for app shell assets).
- [ ] **Automated Browser E2E Verification**
  - Add Playwright tests using Chromium's `--use-fake-device-for-media-stream` flag to automatically verify camera initialization, `TinyFace` vs. `SSD` switching, `Skip Intro` / `Replay Intro`, `Live` / `Snapshot` readout updates, and `Photo Mode` upload fallback across desktop and mobile viewports.
