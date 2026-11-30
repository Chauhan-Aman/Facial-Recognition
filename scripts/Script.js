let cameraPermissionGranted = false;
window.latestFacePredictions = [];
window.recognitionPaused = false;

const MODEL_URI = "./models";
const TARGET_FRAME_INTERVAL_MS = 50; // ~20 FPS cap for responsive tracking with low overhead
const ATTRIBUTE_REFRESH_MS = 450;    // Decoupled age/gender/expression cadence
const SMOOTHING_ALPHA = 0.25;        // EMA factor for temporal attribute stability
const TINY_INPUT_SIZES = [160, 224, 320];
const HIGH_LATENCY_MS = 65;
const LOW_LATENCY_MS = 28;
const EXPRESSION_ORDER = [
    "happy",
    "neutral",
    "surprised",
    "sad",
    "angry",
    "fearful",
    "disgusted",
];

const getDetectionBox = (det) => (det.detection ? det.detection.box : det.box);

/**
 * Formats smoothed face predictions into structured objects for UI rendering.
 */
const formatFacePredictions = (faces) =>
    faces.map((face, index) => {
        const { age, gender, genderProbability, expressions, identity, pose } = face;
        const sortedExpressions = expressions
            ? Object.entries(expressions)
                .map(([emotion, score]) => ({ emotion, score }))
                .sort((a, b) => b.score - a.score)
            : [];

        const emotions = sortedExpressions
            .filter((item) => Math.round(item.score * 100) > 0)
            .map((item) => `${item.emotion}: ${Math.round(item.score * 100)}%`);

        return {
            faceIndex: index + 1,
            identity: identity?.label || null,
            identityDistance: typeof identity?.distance === "number"
                ? Number(identity.distance.toFixed(2))
                : null,
            pose: pose || null,
            gender: gender || "unknown",
            genderConfidence: genderProbability ? Math.round(genderProbability * 100) : 0,
            age: Number.isFinite(age) ? Math.round(age) : 0,
            expressions: sortedExpressions,
            emotions,
        };
    });

/**
 * Creates a Worker-backed inference client (@vladmandic/face-api + OffscreenCanvas)
 * with an automatic main-thread fallback if Worker/OffscreenCanvas isn't supported.
 */
const createInferenceClient = () => {
    const canUseWorker =
        typeof Worker !== "undefined" &&
        typeof OffscreenCanvas !== "undefined" &&
        typeof createImageBitmap !== "undefined";

    const createWorkerEngine = () => {
        const worker = new Worker("./scripts/inference.worker.js?v=7");
        let nextId = 1;
        const pending = new Map();

        worker.onmessage = (event) => {
            const data = event.data;
            const entry = pending.get(data.id);
            if (!entry) return;
            pending.delete(data.id);
            if (data.ok) entry.resolve(data);
            else entry.reject(new Error(data.error || "Worker inference failed"));
        };

        worker.onerror = (err) => {
            const error = new Error(err?.message || "Inference worker crashed");
            pending.forEach((entry) => entry.reject(error));
            pending.clear();
        };

        const call = (type, payload, transfer = []) =>
            new Promise((resolve, reject) => {
                const id = nextId++;
                pending.set(id, { resolve, reject });
                worker.postMessage({ id, type, ...payload }, transfer);
            });

        return {
            kind: "Worker",
            init: (mode, includeIdentity) => call("init", { mode, includeIdentity }),
            ensureModels: (mode, includeIdentity) => call("ensureModels", { mode, includeIdentity }),
            detectFrame: async (sourceEl, opts) => {
                const bitmap = await createImageBitmap(sourceEl);
                return call("detectFrame", { bitmap, ...opts }, [bitmap]);
            },
            detectImage: async (sourceEl, opts) => {
                const bitmap = await createImageBitmap(sourceEl);
                return call("detectImage", { bitmap, ...opts }, [bitmap]);
            },
            extractDescriptor: (source, faceIndex) =>
                call("extractDescriptor", { source, faceIndex }),
            terminate: () => worker.terminate(),
        };
    };

    const loadFaceApiScript = () =>
        new Promise((resolve, reject) => {
            if (typeof window.faceapi !== "undefined") {
                resolve();
                return;
            }
            const script = document.createElement("script");
            script.src = "./scripts/face-api.min.js?v=7";
            script.onload = resolve;
            script.onerror = () => reject(new Error("Failed to load face-api.min.js"));
            document.head.appendChild(script);
        });

    const createMainThreadEngine = () => {
        let lastFrameDetections = [];
        let lastImageDetections = [];
        let lastFrameCanvas = null;
        let lastImageSource = null;

        const getOptions = (mode, tinyInputSize) =>
            mode === "ssd"
                ? new window.faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 })
                : new window.faceapi.TinyFaceDetectorOptions({
                    inputSize: tinyInputSize || 320,
                    scoreThreshold: 0.5,
                });

        const ensure = async (mode, includeIdentity) => {
            await loadFaceApiScript();
            await window.faceapi.tf.ready();
            const loaders = [];
            if (!faceapi.nets.ageGenderNet.isLoaded) {
                loaders.push(faceapi.nets.ageGenderNet.loadFromUri(MODEL_URI));
            }
            if (!faceapi.nets.faceExpressionNet.isLoaded) {
                loaders.push(faceapi.nets.faceExpressionNet.loadFromUri(MODEL_URI));
            }
            if (mode === "ssd") {
                if (!faceapi.nets.ssdMobilenetv1.isLoaded) {
                    loaders.push(faceapi.nets.ssdMobilenetv1.loadFromUri(MODEL_URI));
                }
                if (!faceapi.nets.faceLandmark68Net.isLoaded) {
                    loaders.push(faceapi.nets.faceLandmark68Net.loadFromUri(MODEL_URI));
                }
            } else {
                if (!faceapi.nets.tinyFaceDetector.isLoaded) {
                    loaders.push(faceapi.nets.tinyFaceDetector.loadFromUri(MODEL_URI));
                }
                if (!faceapi.nets.faceLandmark68TinyNet.isLoaded) {
                    loaders.push(faceapi.nets.faceLandmark68TinyNet.loadFromUri(MODEL_URI));
                }
            }
            if (includeIdentity && !faceapi.nets.faceRecognitionNet.isLoaded) {
                loaders.push(faceapi.nets.faceRecognitionNet.loadFromUri(MODEL_URI));
            }
            if (loaders.length > 0) await Promise.all(loaders);
            return { backend: faceapi.tf.getBackend(), tfjs: faceapi.tf.version_core };
        };

        const frameCanvas = document.createElement("canvas");
        const frameCtx = frameCanvas.getContext("2d");

        return {
            kind: "Main",
            init: ensure,
            ensureModels: ensure,
            detectFrame: async (sourceEl, { mode, tinyInputSize, showLandmarks, needAttributes, computeIdentity }) => {
                const vw = sourceEl.videoWidth || sourceEl.width;
                const vh = sourceEl.videoHeight || sourceEl.height;
                if (frameCanvas.width !== vw || frameCanvas.height !== vh) {
                    frameCanvas.width = vw;
                    frameCanvas.height = vh;
                }
                frameCtx.drawImage(sourceEl, 0, 0, vw, vh);
                lastFrameCanvas = frameCanvas;

                const options = getOptions(mode, tinyInputSize);
                const useTiny = mode !== "ssd";
                const detections = showLandmarks
                    ? await faceapi.detectAllFaces(frameCanvas, options).withFaceLandmarks(useTiny)
                    : await faceapi.detectAllFaces(frameCanvas, options);
                lastFrameDetections = detections;

                if (detections.length === 0) return { detections: [] };

                let ageGenderList = null;
                let expressionsList = null;
                let descriptorList = null;

                if (needAttributes) {
                    const regions = detections.map((d) => d.alignedRect || d.detection || d);
                    const crops = await faceapi.extractFaces(frameCanvas, regions);
                    const runIdentity = computeIdentity && faceapi.nets.faceRecognitionNet.isLoaded;
                    [ageGenderList, expressionsList, descriptorList] = await Promise.all([
                        Promise.all(crops.map((c) => faceapi.nets.ageGenderNet.predictAgeAndGender(c))),
                        Promise.all(crops.map((c) => faceapi.nets.faceExpressionNet.predictExpressions(c))),
                        runIdentity
                            ? Promise.all(crops.map((c) => faceapi.nets.faceRecognitionNet.computeFaceDescriptor(c)))
                            : Promise.resolve(null),
                    ]);
                }

                return {
                    detections: detections.map((det, idx) => {
                        const box = getDetectionBox(det);
                        const ag = ageGenderList?.[idx];
                        const expr = expressionsList?.[idx];
                        return {
                            box: { x: box.x, y: box.y, width: box.width, height: box.height },
                            positions: det.landmarks ? det.landmarks.positions.map((p) => ({ x: p.x, y: p.y })) : null,
                            ageGender: ag ? { age: ag.age, gender: ag.gender, genderProbability: ag.genderProbability } : null,
                            expressions: expr ? { ...expr } : null,
                            descriptor: descriptorList?.[idx] ? new Float32Array(descriptorList[idx]) : null,
                        };
                    }),
                };
            },
            detectImage: async (sourceEl, { mode, tinyInputSize, includeIdentity }) => {
                await ensure(mode, includeIdentity);
                lastImageSource = sourceEl;
                const options = getOptions(mode, tinyInputSize);
                const useTiny = mode !== "ssd";

                let task = faceapi
                    .detectAllFaces(sourceEl, options)
                    .withFaceLandmarks(useTiny)
                    .withAgeAndGender()
                    .withFaceExpressions();
                if (includeIdentity) task = task.withFaceDescriptors();

                const rawDets = await task;
                lastImageDetections = rawDets;
                const width = sourceEl.naturalWidth || sourceEl.width || 720;
                const height = sourceEl.naturalHeight || sourceEl.height || 480;

                return {
                    width,
                    height,
                    detections: rawDets.map((det) => {
                        const box = getDetectionBox(det);
                        return {
                            box: { x: box.x, y: box.y, width: box.width, height: box.height },
                            positions: det.landmarks ? det.landmarks.positions.map((p) => ({ x: p.x, y: p.y })) : null,
                            age: det.age,
                            gender: det.gender,
                            genderProbability: det.genderProbability,
                            expressions: det.expressions ? { ...det.expressions } : null,
                            descriptor: det.descriptor ? new Float32Array(det.descriptor) : null,
                        };
                    }),
                };
            },
            extractDescriptor: async (source, faceIndex) => {
                await ensure("tiny", true);
                const list = source === "image" ? lastImageDetections : lastFrameDetections;
                const srcEl = source === "image" ? lastImageSource : lastFrameCanvas;
                const det = list[faceIndex] || list[0];
                if (!det || !srcEl) return { descriptor: null };
                if (det.descriptor) return { descriptor: new Float32Array(det.descriptor) };
                const region = det.alignedRect || det.detection || det;
                const [crop] = await faceapi.extractFaces(srcEl, [region]);
                const descriptor = crop ? await faceapi.nets.faceRecognitionNet.computeFaceDescriptor(crop) : null;
                return { descriptor: descriptor ? new Float32Array(descriptor) : null };
            },
        };
    };

    let activeEngine = null;

    const init = async (mode, includeIdentity) => {
        if (canUseWorker && !activeEngine) {
            try {
                const workerEngine = createWorkerEngine();
                const info = await workerEngine.init(mode, includeIdentity);
                activeEngine = workerEngine;
                return { ...info, kind: workerEngine.kind };
            } catch (err) {
                console.warn("Worker inference unavailable, falling back to main thread:", err);
            }
        }
        if (!activeEngine) {
            activeEngine = createMainThreadEngine();
        }
        const info = await activeEngine.init(mode, includeIdentity);
        return { ...info, kind: activeEngine.kind };
    };

    return {
        init,
        ensureModels: (mode, includeIdentity) =>
            activeEngine ? activeEngine.ensureModels(mode, includeIdentity) : init(mode, includeIdentity),
        detectFrame: (sourceEl, opts) => activeEngine.detectFrame(sourceEl, opts),
        detectImage: async (sourceEl, opts) => {
            if (!activeEngine) await init(opts.mode, opts.includeIdentity);
            return activeEngine.detectImage(sourceEl, opts);
        },
        extractDescriptor: (source, faceIndex) => activeEngine.extractDescriptor(source, faceIndex),
    };
};

/**
 * Smooths age, gender probability, expression scores, and cached identity across frames.
 */
const createAttributeTracker = () => {
    let tracks = [];

    const getCenter = (box) => ({
        x: box.x + box.width * 0.5,
        y: box.y + box.height * 0.5,
    });

    const findMatchingTrack = (box, usedIndices) => {
        const center = getCenter(box);
        const maxDistance = Math.max(box.width, box.height) * 0.65;
        let bestIdx = -1;
        let bestDist = Infinity;

        for (let i = 0; i < tracks.length; i++) {
            if (usedIndices.has(i)) continue;
            const prev = getCenter(tracks[i].box);
            const dist = Math.hypot(center.x - prev.x, center.y - prev.y);
            if (dist < maxDistance && dist < bestDist) {
                bestDist = dist;
                bestIdx = i;
            }
        }
        return bestIdx;
    };

    const blendExpressions = (prevExpr, nextExpr) => {
        if (!prevExpr) {
            return { ...nextExpr };
        }
        const blended = {};
        for (const key of Object.keys(nextExpr)) {
            const prevVal = prevExpr[key] ?? nextExpr[key];
            blended[key] = prevVal * (1 - SMOOTHING_ALPHA) + nextExpr[key] * SMOOTHING_ALPHA;
        }
        return blended;
    };

    return {
        hasAllAttributes: (detections) => {
            if (detections.length === 0 || detections.length !== tracks.length) return false;
            const used = new Set();
            return detections.every((det) => {
                const idx = findMatchingTrack(getDetectionBox(det), used);
                if (idx === -1) return false;
                used.add(idx);
                return true;
            });
        },
        updateWithFreshAttributes: (detections, identityList = null) => {
            const used = new Set();
            const nextTracks = detections.map((det, i) => {
                const box = getDetectionBox(det);
                const matchIdx = findMatchingTrack(box, used);
                if (matchIdx !== -1) used.add(matchIdx);
                const prev = matchIdx !== -1 ? tracks[matchIdx] : null;

                const rawAG = det.ageGender;
                const rawMaleProb = rawAG.gender === "male"
                    ? rawAG.genderProbability
                    : 1 - rawAG.genderProbability;
                const smoothedMaleProb = prev
                    ? prev.maleProb * (1 - SMOOTHING_ALPHA) + rawMaleProb * SMOOTHING_ALPHA
                    : rawMaleProb;
                const gender = smoothedMaleProb >= 0.5 ? "male" : "female";
                const genderProbability = gender === "male" ? smoothedMaleProb : 1 - smoothedMaleProb;
                const age = prev
                    ? prev.age * (1 - SMOOTHING_ALPHA) + rawAG.age * SMOOTHING_ALPHA
                    : rawAG.age;
                const expressions = blendExpressions(prev?.expressions, det.expressions);
                const identity = identityList ? identityList[i] : prev?.identity || null;

                return {
                    box,
                    age,
                    maleProb: smoothedMaleProb,
                    gender,
                    genderProbability,
                    expressions,
                    identity,
                };
            });

            tracks = nextTracks;
            return nextTracks;
        },
        attachCachedAttributes: (detections) => {
            const used = new Set();
            const nextTracks = [];

            const enriched = detections.map((det) => {
                const box = getDetectionBox(det);
                const matchIdx = findMatchingTrack(box, used);
                if (matchIdx === -1) return null;
                used.add(matchIdx);
                const track = tracks[matchIdx];
                nextTracks.push({ ...track, box });
                return track;
            });

            tracks = nextTracks;
            return enriched;
        },
        resetIdentities: () => {
            tracks = tracks.map((t) => ({ ...t, identity: null }));
        },
        reset: () => {
            tracks = [];
        },
    };
};

/**
 * Reuses a fixed pool of DOM rows for the Subject Readout inspector.
 */
const createReadoutRenderer = ({ onFaceSelect } = {}) => {
    const emptyEl = document.getElementById("readout-empty");
    const metricsEl = document.getElementById("readout-metrics");
    const faceTabsEl = document.getElementById("face-tabs");
    const ageEl = document.getElementById("metric-age");
    const genderEl = document.getElementById("metric-gender");
    const genderConfEl = document.getElementById("metric-gender-conf");
    const facesEl = document.getElementById("metric-faces");
    const poseEl = document.getElementById("metric-pose");
    const livenessEl = document.getElementById("metric-liveness");
    const identityCellEl = document.getElementById("identity-metric-cell");
    const identityEl = document.getElementById("metric-identity");
    const timelineSectionEl = document.getElementById("timeline-section");
    const topEmotionEl = document.getElementById("top-emotion-label");
    const listEl = document.getElementById("expressions-list");
    const predictiveResultsEl = document.getElementById("predictive-results");

    let selectedFaceIdx = 0;
    let lastPredictions = [];
    let lastOrderKey = "";
    let lastSignalMeta = {};
    const rowsByEmotion = new Map();

    EXPRESSION_ORDER.forEach((emotion) => {
        const row = document.createElement("div");
        row.className = "expr-row";

        const nameEl = document.createElement("span");
        nameEl.className = "expr-name";
        nameEl.textContent = emotion;

        const trackEl = document.createElement("div");
        trackEl.className = "expr-track";

        const fillEl = document.createElement("div");
        fillEl.className = "expr-fill";
        trackEl.appendChild(fillEl);

        const pctEl = document.createElement("span");
        pctEl.className = "expr-pct";
        pctEl.textContent = "0%";

        row.append(nameEl, trackEl, pctEl);
        listEl.appendChild(row);
        rowsByEmotion.set(emotion, { row, nameEl, fillEl, pctEl });
    });

    const renderFaceTabs = (count) => {
        if (count <= 1) {
            faceTabsEl.hidden = true;
            selectedFaceIdx = 0;
            return;
        }
        faceTabsEl.hidden = false;
        if (selectedFaceIdx >= count) selectedFaceIdx = 0;

        if (faceTabsEl.childElementCount !== count) {
            faceTabsEl.textContent = "";
            for (let i = 0; i < count; i++) {
                const btn = document.createElement("button");
                btn.type = "button";
                btn.className = "face-tab";
                btn.textContent = `Face ${i + 1}`;
                btn.addEventListener("click", () => {
                    selectedFaceIdx = i;
                    render(lastPredictions, null, lastSignalMeta);
                    if (typeof onFaceSelect === "function") {
                        onFaceSelect(selectedFaceIdx);
                    }
                });
                faceTabsEl.appendChild(btn);
            }
        }

        Array.from(faceTabsEl.children).forEach((btn, idx) => {
            btn.classList.toggle("is-active", idx === selectedFaceIdx);
        });
    };

    const render = (predictions, emptyMessage = null, signalMeta = {}) => {
        lastPredictions = predictions;
        lastSignalMeta = signalMeta;
        predictiveResultsEl.textContent = JSON.stringify(predictions);

        if (!predictions || predictions.length === 0) {
            faceTabsEl.hidden = true;
            emptyEl.textContent = emptyMessage ||
                "Position a face in the frame to stream live age, gender, and expression estimates.";
            emptyEl.hidden = false;
            metricsEl.hidden = true;
            return;
        }

        renderFaceTabs(predictions.length);
        const face = predictions[selectedFaceIdx] || predictions[0];
        emptyEl.hidden = true;
        metricsEl.hidden = false;

        ageEl.textContent = `${face.age}y`;
        genderEl.textContent = face.gender;
        genderConfEl.textContent = `${face.genderConfidence}% conf`;
        facesEl.textContent = String(predictions.length);

        if (poseEl) {
            poseEl.textContent = signalMeta.pose || face.pose || "Center";
        }
        if (livenessEl) {
            livenessEl.textContent = signalMeta.liveness || "Static image";
        }
        if (identityCellEl && identityEl) {
            const showIdentity = Boolean(signalMeta.identityEnabled);
            identityCellEl.hidden = !showIdentity;
            if (showIdentity) {
                if (face.identity && face.identity !== "unknown" && face.identity !== "Unknown") {
                    identityEl.textContent = face.identityDistance !== null
                        ? `${face.identity} (${face.identityDistance})`
                        : face.identity;
                } else {
                    identityEl.textContent = signalMeta.hasSubjects ? "Unknown" : "No profiles";
                }
            }
        }

        if (timelineSectionEl) {
            timelineSectionEl.hidden = Boolean(signalMeta.hideTimeline);
        }

        const sorted = face.expressions || [];
        const dominant = sorted[0];
        topEmotionEl.textContent = dominant
            ? `${dominant.emotion} · ${Math.round(dominant.score * 100)}%`
            : "--";

        const orderKey = sorted.map((item) => item.emotion).join(",");
        const orderChanged = orderKey !== lastOrderKey;
        lastOrderKey = orderKey;

        sorted.forEach((item, rank) => {
            const entry = rowsByEmotion.get(item.emotion);
            if (!entry) return;
            const pct = Math.round(item.score * 100);
            const scale = Math.max(0, Math.min(1, item.score));
            entry.row.classList.toggle("is-dominant", rank === 0);
            entry.fillEl.style.transform = `scaleX(${scale.toFixed(3)})`;
            entry.pctEl.textContent = `${pct}%`;
            if (orderChanged) {
                listEl.appendChild(entry.row);
            }
        });
    };

    return {
        render,
        getSelectedFaceIndex: () => selectedFaceIdx,
    };
};

const setStatusIndicator = (state, badgeText) => {
    const dot = document.getElementById("camera-dot");
    const badge = document.getElementById("status-badge");
    if (dot) {
        dot.className = `status-dot is-${state}`;
    }
    if (badge && badgeText) {
        badge.textContent = badgeText;
    }
};

let activeStream = null;
const stopCurrentStream = () => {
    if (!activeStream) return;
    activeStream.getTracks().forEach((track) => track.stop());
    activeStream = null;
};

window.addEventListener("pagehide", stopCurrentStream);

const syncStageAspect = (videoFeedEl) => {
    const vw = videoFeedEl.videoWidth || 1280;
    const vh = videoFeedEl.videoHeight || 720;
    const aspect = `${vw} / ${vh}`;
    const arRatio = String(vw / vh);
    const feedStage = document.getElementById("feed-stage");
    const stageCol = document.querySelector(".stage-column");
    const screenshotContainer = document.getElementById("screenshot-container");
    if (feedStage) {
        feedStage.style.aspectRatio = aspect;
        feedStage.style.setProperty("--stage-ar", arRatio);
    }
    if (stageCol) {
        stageCol.style.setProperty("--stage-ar", arRatio);
    }
    if (screenshotContainer && !screenshotContainer.dataset.customAspect) {
        screenshotContainer.style.aspectRatio = aspect;
    }
};

const populateCameraDevices = async (activeDeviceId = null) => {
    if (!navigator.mediaDevices?.enumerateDevices) return;
    const wrap = document.getElementById("camera-select-wrap");
    const select = document.getElementById("camera-select");
    if (!wrap || !select) return;

    const devices = await navigator.mediaDevices.enumerateDevices();
    const videoInputs = devices.filter((d) => d.kind === "videoinput");
    if (videoInputs.length <= 1) {
        wrap.hidden = true;
        return;
    }

    select.textContent = "";
    videoInputs.forEach((device, idx) => {
        const opt = document.createElement("option");
        opt.value = device.deviceId;
        opt.textContent = device.label || `Camera ${idx + 1}`;
        if (activeDeviceId && device.deviceId === activeDeviceId) {
            opt.selected = true;
        }
        select.appendChild(opt);
    });
    wrap.hidden = false;
};

const initCamera = async (deviceId = null) => {
    stopCurrentStream();

    const videoConstraints = deviceId
        ? { deviceId: { exact: deviceId }, width: { ideal: 1280 }, height: { ideal: 720 } }
        : { width: { ideal: 1280 }, height: { ideal: 720 }, facingMode: "user" };

    const stream = await navigator.mediaDevices.getUserMedia({
        video: videoConstraints,
        audio: false,
    });

    activeStream = stream;
    cameraPermissionGranted = true;

    const workspace = document.getElementById("container");
    workspace.classList.remove("photo-only");
    workspace.style.display = "grid";
    document.getElementById("controls-bar").style.display = "flex";
    document.getElementById("no-permission-message").style.display = "none";

    const introBtn = document.getElementById("intro-toggle-btn");
    const sourceLiveBtn = document.getElementById("source-live-btn");
    const retakeBtn = document.getElementById("retake-btn");
    if (introBtn) introBtn.disabled = false;
    if (sourceLiveBtn) sourceLiveBtn.disabled = false;
    if (retakeBtn) retakeBtn.disabled = false;

    const videoFeedEl = document.getElementById("video-feed");
    videoFeedEl.srcObject = stream;
    await new Promise((resolve) => {
        if (videoFeedEl.readyState >= 1) {
            resolve();
            return;
        }
        videoFeedEl.addEventListener("loadedmetadata", resolve, { once: true });
    });

    syncStageAspect(videoFeedEl);

    const activeTrack = stream.getVideoTracks()[0];
    const activeDeviceId = activeTrack?.getSettings?.().deviceId || deviceId;
    await populateCameraDevices(activeDeviceId);

    const placeholder = document.getElementById("camera-placeholder");
    if (placeholder) placeholder.classList.add("is-hidden");

    setStatusIndicator("loading", "Loading Models");
    return { stream, videoFeedEl };
};

window.cameraReadyPromise = initCamera();
window.cameraReadyPromise.catch(() => {});

// Register offline Service Worker on supported secure/localhost origins
if (
    "serviceWorker" in navigator &&
    (location.protocol === "https:" ||
        location.hostname === "localhost" ||
        location.hostname === "127.0.0.1")
) {
    window.addEventListener("load", () => {
        navigator.serviceWorker.register("./sw.js").catch(() => {});
    });
}

document.addEventListener("DOMContentLoaded", () => {
    const Biometrics = window.Biometrics;
    const engine = createInferenceClient();

    const workspace = document.getElementById("container");
    const inspector = document.getElementById("analyze-results");
    const videoFeedEl = document.getElementById("video-feed");
    const canvas = document.getElementById("canvas");
    const canvasCtx = canvas.getContext("2d");
    const img = document.getElementById("screenshot");
    const snapshotCanvas = document.getElementById("snapshot-canvas");
    const screenshotFrame = document.getElementById("screenshot-container");
    const captureMetaEl = document.getElementById("capture-meta");
    const retakeBtn = document.getElementById("retake-btn");
    const uploadPhotoBtn = document.getElementById("upload-photo-btn");
    const uploadFallbackBtn = document.getElementById("upload-fallback-btn");
    const photoUploadInput = document.getElementById("photo-upload-input");
    const sourceLiveBtn = document.getElementById("source-live-btn");
    const sourceSnapBtn = document.getElementById("source-snap-btn");
    const cameraSelect = document.getElementById("camera-select");
    const retryBtn = document.getElementById("retry-camera-btn");
    const detectorSelect = document.getElementById("detector-mode");
    const landmarksToggle = document.getElementById("toggle-landmarks");
    const identityToggle = document.getElementById("toggle-identity");
    const identityPanel = document.getElementById("identity-panel");
    const enrollForm = document.getElementById("enroll-form");
    const enrollNameInput = document.getElementById("enroll-name-input");
    const enrolledListEl = document.getElementById("enrolled-list");
    const identityCountEl = document.getElementById("identity-count");
    const timelineCanvas = document.getElementById("emotion-timeline-canvas");
    const timelineSummaryEl = document.getElementById("timeline-summary");
    const exportPngBtn = document.getElementById("export-png-btn");
    const exportJsonBtn = document.getElementById("export-json-btn");
    const perfStatsEl = document.getElementById("perf-stats");
    const canvasimg = document.getElementById("canvasimg");
    const screenshotCtx = canvasimg.getContext("2d");

    const tracker = createAttributeTracker();
    const livenessTracker = Biometrics.createLivenessTracker();
    const emotionTimeline = Biometrics.createEmotionTimeline(timelineCanvas, timelineSummaryEl);

    let activeMode = detectorSelect ? detectorSelect.value : "tiny";
    let runtimeLabel = "Worker";
    let runtimeBackend = "webgl";
    let tinySizeIdx = TINY_INPUT_SIZES.indexOf(320);
    let slowStreak = 0;
    let fastStreak = 0;
    let showLandmarks = landmarksToggle ? landmarksToggle.checked : true;
    let identityEnabled = identityToggle ? identityToggle.checked : false;
    let isSwitchingModel = false;
    let modelSwitchSeq = 0;
    let isSwitchingCamera = false;
    let readoutSource = "live"; // "live" | "snapshot"

    let enrolledSubjects = Biometrics.loadEnrolledSubjects();
    let faceMatcher = Biometrics.buildFaceMatcher(enrolledSubjects);

    let snapshotDetections = [];
    let snapshotPredictions = [];
    let snapshotDescriptors = [];
    let latestLiveDetections = [];
    let latestLiveDescriptors = [];
    let latestLiveness = { status: "Monitoring", pose: "Center", blinkCount: 0 };

    let scanTimerId = null;
    let uploadedObjectUrl = null;
    let loopStarted = false;
    let isDetecting = false;
    let lastFrameTime = 0;
    let lastAttributeTime = 0;
    let emaLatencyMs = 0;
    let canvasHasDrawing = false;

    const readoutRenderer = createReadoutRenderer({
        onFaceSelect: (faceIdx) => {
            if (readoutSource === "snapshot" && snapshotDetections.length > 0) {
                Biometrics.drawSnapshotOverlay(
                    snapshotCanvas,
                    snapshotDetections,
                    snapshotPredictions,
                    faceIdx
                );
            }
        },
    });

    const getSignalMeta = (isSnapshot = false) => ({
        identityEnabled,
        hasSubjects: enrolledSubjects.length > 0,
        pose: isSnapshot
            ? snapshotPredictions[readoutRenderer.getSelectedFaceIndex()]?.pose || "Static"
            : latestLiveness.pose,
        liveness: isSnapshot ? "Static capture" : latestLiveness.status,
        hideTimeline: !cameraPermissionGranted && emotionTimeline.getPoints().length === 0,
    });

    const renderEnrolledList = () => {
        if (!enrolledListEl || !identityCountEl) return;
        identityCountEl.textContent = `${enrolledSubjects.length} saved`;
        enrolledListEl.textContent = "";

        if (enrolledSubjects.length === 0) {
            const empty = document.createElement("span");
            empty.className = "readout-footnote";
            empty.textContent = "No subjects enrolled yet. Enter a name and click Enroll Face.";
            enrolledListEl.appendChild(empty);
            return;
        }

        enrolledSubjects.forEach((subject) => {
            const chip = document.createElement("span");
            chip.className = "enrolled-chip";
            const text = document.createElement("span");
            text.textContent = `${subject.label} (${subject.descriptors.length})`;
            const delBtn = document.createElement("button");
            delBtn.type = "button";
            delBtn.setAttribute("aria-label", `Remove ${subject.label}`);
            delBtn.textContent = "×";
            delBtn.addEventListener("click", () => {
                enrolledSubjects = Biometrics.removeSubjectByLabel(enrolledSubjects, subject.label);
                faceMatcher = Biometrics.buildFaceMatcher(enrolledSubjects);
                tracker.resetIdentities();
                lastAttributeTime = 0;
                renderEnrolledList();
                if (readoutSource === "snapshot" && img.classList.contains("has-image")) {
                    analyzeSnapshotSource(img);
                }
            });
            chip.append(text, delBtn);
            enrolledListEl.appendChild(chip);
        });
    };

    renderEnrolledList();

    const triggerScanSweep = () => {
        if (scanTimerId) clearTimeout(scanTimerId);
        screenshotFrame.classList.add("is-scanning");
        scanTimerId = setTimeout(() => {
            screenshotFrame.classList.remove("is-scanning");
            scanTimerId = null;
        }, 1300);
    };

    const setReadoutSource = (nextSource) => {
        readoutSource = nextSource;
        if (sourceLiveBtn) sourceLiveBtn.classList.toggle("is-active", nextSource === "live");
        if (sourceSnapBtn) sourceSnapBtn.classList.toggle("is-active", nextSource === "snapshot");

        if (nextSource === "snapshot") {
            readoutRenderer.render(
                snapshotPredictions,
                "No face detected in this snapshot. Click Retake or Upload another photo.",
                getSignalMeta(true)
            );
            Biometrics.drawSnapshotOverlay(
                snapshotCanvas,
                snapshotDetections,
                snapshotPredictions,
                readoutRenderer.getSelectedFaceIndex()
            );
        } else {
            readoutRenderer.render(window.latestFacePredictions, null, getSignalMeta(false));
        }
    };

    const analyzeSnapshotSource = async (sourceEl) => {
        const result = await engine.detectImage(sourceEl, {
            mode: activeMode,
            tinyInputSize: TINY_INPUT_SIZES[tinySizeIdx],
            includeIdentity: identityEnabled,
        });

        snapshotCanvas.width = result.width;
        snapshotCanvas.height = result.height;
        snapshotDetections = result.detections;
        snapshotDescriptors = result.detections.map((d) => d.descriptor || null);

        const enriched = result.detections.map((det) => {
            const match = identityEnabled && faceMatcher && det.descriptor
                ? faceMatcher.findBestMatch(det.descriptor)
                : null;
            return {
                age: det.age,
                gender: det.gender,
                genderProbability: det.genderProbability,
                expressions: det.expressions,
                pose: det.positions ? Biometrics.estimateHeadPose(det.positions) : null,
                identity: match ? { label: match.label, distance: match.distance } : null,
            };
        });

        snapshotPredictions = formatFacePredictions(enriched);
        Biometrics.drawSnapshotOverlay(
            snapshotCanvas,
            snapshotDetections,
            snapshotPredictions,
            readoutRenderer.getSelectedFaceIndex()
        );

        if (readoutSource === "snapshot") {
            setReadoutSource("snapshot");
        }
    };

    window.captureSnapshot = async ({ scan = true, switchToSnapshot = false } = {}) => {
        if (!cameraPermissionGranted || videoFeedEl.readyState < 2) return false;
        if (uploadedObjectUrl) {
            URL.revokeObjectURL(uploadedObjectUrl);
            uploadedObjectUrl = null;
        }
        delete screenshotFrame.dataset.customAspect;
        syncStageAspect(videoFeedEl);

        const vw = videoFeedEl.videoWidth || 720;
        const vh = videoFeedEl.videoHeight || 480;
        canvasimg.width = vw;
        canvasimg.height = vh;
        screenshotCtx.drawImage(videoFeedEl, 0, 0, vw, vh);
        img.src = canvasimg.toDataURL("image/png");

        img.classList.add("has-image");
        screenshotFrame.classList.add("has-capture");
        if (retakeBtn) retakeBtn.textContent = "Retake";
        if (sourceSnapBtn) sourceSnapBtn.disabled = false;
        if (exportPngBtn) exportPngBtn.disabled = false;
        if (captureMetaEl) {
            captureMetaEl.hidden = false;
            captureMetaEl.textContent = new Date().toLocaleTimeString([], {
                hour: "2-digit",
                minute: "2-digit",
                second: "2-digit",
            });
        }

        if (scan) triggerScanSweep();

        try {
            await analyzeSnapshotSource(canvasimg);
            if (switchToSnapshot) {
                setReadoutSource("snapshot");
            }
        } finally {
            screenshotCtx.clearRect(0, 0, vw, vh);
        }
        return true;
    };

    const handlePhotoUpload = async (file) => {
        if (!file) return;
        if (uploadedObjectUrl) {
            URL.revokeObjectURL(uploadedObjectUrl);
        }
        uploadedObjectUrl = URL.createObjectURL(file);

        img.src = uploadedObjectUrl;
        await new Promise((resolve, reject) => {
            img.onload = resolve;
            img.onerror = reject;
        });

        if (img.naturalWidth && img.naturalHeight) {
            screenshotFrame.dataset.customAspect = "1";
            screenshotFrame.style.aspectRatio = `${img.naturalWidth} / ${img.naturalHeight}`;
        }

        img.classList.add("has-image");
        screenshotFrame.classList.add("has-capture");
        if (sourceSnapBtn) sourceSnapBtn.disabled = false;
        if (exportPngBtn) exportPngBtn.disabled = false;
        if (captureMetaEl) {
            captureMetaEl.hidden = false;
            captureMetaEl.textContent = "Uploaded";
        }

        if (!cameraPermissionGranted) {
            document.getElementById("no-permission-message").style.display = "none";
            workspace.style.display = "grid";
            workspace.classList.add("has-inspector", "photo-only");
            inspector.classList.add("is-visible", "is-entered");
            if (sourceLiveBtn) sourceLiveBtn.disabled = true;
            if (retakeBtn) retakeBtn.disabled = true;
            setStatusIndicator("live", "Photo Mode");
            if (perfStatsEl) perfStatsEl.textContent = "Local photo analysis";
        } else {
            workspace.classList.add("has-inspector");
            inspector.classList.add("is-visible", "is-entered");
        }

        triggerScanSweep();
        readoutSource = "snapshot";
        setReadoutSource("snapshot");
        await analyzeSnapshotSource(img);
    };

    const enrollActiveFace = async (name) => {
        const trimmed = name.trim();
        if (!trimmed) return;

        await engine.ensureModels(activeMode, true);
        const faceIdx = readoutRenderer.getSelectedFaceIndex();
        let descriptor = null;

        if (readoutSource === "snapshot" && img.classList.contains("has-image")) {
            if (!snapshotDescriptors[faceIdx]) {
                await analyzeSnapshotSource(img);
            }
            descriptor = snapshotDescriptors[faceIdx] || snapshotDescriptors[0] || null;
        } else {
            descriptor = latestLiveDescriptors[faceIdx] || null;
            if (!descriptor && latestLiveDetections[faceIdx]) {
                const res = await engine.extractDescriptor("live", faceIdx);
                descriptor = res.descriptor;
            }
        }

        if (!descriptor) {
            readoutRenderer.render(
                readoutSource === "snapshot" ? snapshotPredictions : window.latestFacePredictions,
                "No face found to enroll. Center a face or capture a clear snapshot first.",
                getSignalMeta(readoutSource === "snapshot")
            );
            return;
        }

        enrolledSubjects = Biometrics.upsertSubjectDescriptor(enrolledSubjects, trimmed, descriptor);
        faceMatcher = Biometrics.buildFaceMatcher(enrolledSubjects);
        lastAttributeTime = 0;
        renderEnrolledList();
        if (enrollNameInput) enrollNameInput.value = "";

        if (readoutSource === "snapshot" && img.classList.contains("has-image")) {
            await analyzeSnapshotSource(img);
        }
    };

    if (sourceLiveBtn) {
        sourceLiveBtn.addEventListener("click", () => {
            if (!sourceLiveBtn.disabled) setReadoutSource("live");
        });
    }
    if (sourceSnapBtn) {
        sourceSnapBtn.addEventListener("click", () => {
            if (!sourceSnapBtn.disabled) setReadoutSource("snapshot");
        });
    }
    if (retakeBtn) {
        retakeBtn.addEventListener("click", () => {
            window.captureSnapshot({ scan: true, switchToSnapshot: true });
        });
    }

    const triggerFilePicker = () => {
        if (photoUploadInput) {
            photoUploadInput.value = "";
            photoUploadInput.click();
        }
    };
    if (uploadPhotoBtn) uploadPhotoBtn.addEventListener("click", triggerFilePicker);
    if (uploadFallbackBtn) uploadFallbackBtn.addEventListener("click", triggerFilePicker);
    if (photoUploadInput) {
        photoUploadInput.addEventListener("change", (event) => {
            const file = event.target.files?.[0];
            if (file) {
                handlePhotoUpload(file).catch((err) => {
                    console.error("Failed to analyze uploaded photo:", err);
                    readoutRenderer.render([], "Unable to load that image file. Try a PNG or JPEG photo.");
                });
            }
        });
    }

    if (identityToggle) {
        identityToggle.addEventListener("change", async (event) => {
            identityEnabled = event.target.checked;
            if (identityPanel) identityPanel.hidden = !identityEnabled;
            if (!identityEnabled) {
                tracker.resetIdentities();
                if (readoutSource === "snapshot" && img.classList.contains("has-image")) {
                    await analyzeSnapshotSource(img);
                } else {
                    readoutRenderer.render(window.latestFacePredictions, null, getSignalMeta(false));
                }
                return;
            }

            isSwitchingModel = true;
            setStatusIndicator("loading", "Loading ID Net");
            if (perfStatsEl) perfStatsEl.textContent = "Loading FaceRecognition (~6.5 MB)...";
            try {
                const info = await engine.ensureModels(activeMode, true);
                if (info?.backend) runtimeBackend = info.backend;
                lastAttributeTime = 0;
                if (img.classList.contains("has-image")) {
                    await analyzeSnapshotSource(img);
                }
                setStatusIndicator(
                    cameraPermissionGranted ? (window.recognitionPaused ? "paused" : "live") : "live",
                    cameraPermissionGranted ? (window.recognitionPaused ? "Paused" : "Live") : "Photo Mode"
                );
            } finally {
                isSwitchingModel = false;
            }
        });
    }

    if (enrollForm) {
        enrollForm.addEventListener("submit", (event) => {
            event.preventDefault();
            if (!enrollNameInput) return;
            enrollActiveFace(enrollNameInput.value).catch((err) => {
                console.error("Enrollment failed:", err);
            });
        });
    }

    if (exportPngBtn) {
        exportPngBtn.addEventListener("click", () => {
            Biometrics.exportAnnotatedSnapshotPng(img, snapshotCanvas);
        });
    }
    if (exportJsonBtn) {
        exportJsonBtn.addEventListener("click", () => {
            Biometrics.exportTelemetryJson({
                exportedAt: new Date().toISOString(),
                runtime: `${runtimeLabel} (${runtimeBackend})`,
                source: readoutSource,
                detector: activeMode,
                tinyInputSize: activeMode === "tiny" ? TINY_INPUT_SIZES[tinySizeIdx] : null,
                liveness: readoutSource === "live" ? latestLiveness : null,
                faces: readoutSource === "snapshot" ? snapshotPredictions : window.latestFacePredictions,
                sessionTimeline: emotionTimeline.getPoints(),
            });
        });
    }

    if (detectorSelect) {
        detectorSelect.addEventListener("change", async (event) => {
            const nextMode = event.target.value;
            const seq = ++modelSwitchSeq;
            isSwitchingModel = true;
            setStatusIndicator("loading", "Switching");
            if (perfStatsEl) {
                perfStatsEl.textContent = nextMode === "ssd"
                    ? "Loading SSD MobileNet..."
                    : "Switching to TinyFace...";
            }
            try {
                await engine.ensureModels(nextMode, identityEnabled);
                if (seq !== modelSwitchSeq) return;
                activeMode = nextMode;
                slowStreak = 0;
                fastStreak = 0;
                if (img.classList.contains("has-image")) {
                    await analyzeSnapshotSource(img);
                }
                if (!cameraPermissionGranted) {
                    setStatusIndicator("live", "Photo Mode");
                    if (perfStatsEl) perfStatsEl.textContent = "Local photo analysis";
                } else {
                    setStatusIndicator(
                        window.recognitionPaused ? "paused" : "live",
                        window.recognitionPaused ? "Paused" : "Live"
                    );
                }
            } finally {
                if (seq === modelSwitchSeq) {
                    isSwitchingModel = false;
                }
            }
        });
    }

    if (landmarksToggle) {
        landmarksToggle.addEventListener("change", (event) => {
            showLandmarks = event.target.checked;
        });
    }

    if (cameraSelect) {
        cameraSelect.addEventListener("change", async (event) => {
            const nextDeviceId = event.target.value;
            if (!nextDeviceId) return;
            isSwitchingCamera = true;
            setStatusIndicator("loading", "Switching Camera");
            try {
                await initCamera(nextDeviceId);
                tracker.reset();
                livenessTracker.reset();
                emotionTimeline.clear();
                lastAttributeTime = 0;
                setStatusIndicator(
                    window.recognitionPaused ? "paused" : "live",
                    window.recognitionPaused ? "Paused" : "Live"
                );
            } catch (err) {
                console.error("Failed to switch camera:", err);
                setStatusIndicator("error", "Camera Error");
            } finally {
                isSwitchingCamera = false;
            }
        });
    }

    window.setRecognitionPaused = (paused) => {
        window.recognitionPaused = Boolean(paused);
        if (window.recognitionPaused) {
            canvasCtx.clearRect(0, 0, canvas.width, canvas.height);
            setStatusIndicator("paused", "Paused");
        } else if (cameraPermissionGranted) {
            setStatusIndicator("live", "Live");
        }
    };

    const syncCanvasResolution = () => {
        const vw = videoFeedEl.videoWidth || 720;
        const vh = videoFeedEl.videoHeight || 480;
        if (canvas.width !== vw || canvas.height !== vh) {
            canvas.width = vw;
            canvas.height = vh;
        }
    };

    const clearOverlay = () => {
        if (canvasHasDrawing) {
            canvasCtx.clearRect(0, 0, canvas.width, canvas.height);
            canvasHasDrawing = false;
        }
    };

    const adjustAdaptiveInputSize = (latencyMs) => {
        if (activeMode !== "tiny") return;
        if (latencyMs > HIGH_LATENCY_MS) {
            slowStreak += 1;
            fastStreak = 0;
            if (slowStreak >= 5 && tinySizeIdx > 0) {
                tinySizeIdx -= 1;
                slowStreak = 0;
            }
        } else if (latencyMs < LOW_LATENCY_MS) {
            fastStreak += 1;
            slowStreak = 0;
            if (fastStreak >= 15 && tinySizeIdx < TINY_INPUT_SIZES.length - 1) {
                tinySizeIdx += 1;
                fastStreak = 0;
            }
        } else {
            slowStreak = 0;
            fastStreak = 0;
        }
    };

    const runInferenceTick = async (now) => {
        if (
            !cameraPermissionGranted ||
            isDetecting ||
            isSwitchingModel ||
            isSwitchingCamera ||
            document.hidden ||
            window.recognitionPaused ||
            videoFeedEl.readyState < 2 ||
            videoFeedEl.paused ||
            !videoFeedEl.videoWidth ||
            videoFeedEl.style.display === "none"
        ) {
            if (window.recognitionPaused || videoFeedEl.style.display === "none") {
                clearOverlay();
            }
            return;
        }

        if (now - lastFrameTime < TARGET_FRAME_INTERVAL_MS) {
            return;
        }

        isDetecting = true;
        lastFrameTime = now;
        const tickStart = performance.now();

        try {
            syncCanvasResolution();
            const needAttributeRefresh =
                !tracker.hasAllAttributes(latestLiveDetections) ||
                now - lastAttributeTime >= ATTRIBUTE_REFRESH_MS;
            const computeIdentity = identityEnabled && Boolean(faceMatcher);

            const res = await engine.detectFrame(videoFeedEl, {
                mode: activeMode,
                tinyInputSize: TINY_INPUT_SIZES[tinySizeIdx],
                showLandmarks,
                needAttributes: needAttributeRefresh,
                computeIdentity,
            });
            const detections = res.detections || [];

            canvasCtx.clearRect(0, 0, canvas.width, canvas.height);

            if (detections.length === 0) {
                tracker.reset();
                latestLiveDetections = [];
                latestLiveDescriptors = [];
                window.latestFacePredictions = [];
                if (readoutSource === "live") {
                    readoutRenderer.render([], null, getSignalMeta(false));
                }
                canvasHasDrawing = false;
            } else {
                latestLiveDetections = detections;

                const selectedIdx = Math.min(
                    readoutRenderer.getSelectedFaceIndex(),
                    detections.length - 1
                );
                latestLiveness = livenessTracker.update(detections[selectedIdx]?.positions || null);

                const hasFreshAttrs = detections.every((d) => d.ageGender && d.expressions);
                let attributes;
                if (hasFreshAttrs) {
                    const descriptorList = detections.map((d) => d.descriptor || null);
                    let identityList = null;
                    if (computeIdentity && descriptorList.some(Boolean)) {
                        latestLiveDescriptors = descriptorList;
                        identityList = descriptorList.map((desc) =>
                            desc ? faceMatcher.findBestMatch(desc) : null
                        );
                    } else if (!identityEnabled) {
                        latestLiveDescriptors = [];
                    }

                    attributes = tracker.updateWithFreshAttributes(detections, identityList);
                    lastAttributeTime = now;
                } else {
                    attributes = tracker.attachCachedAttributes(detections);
                }

                Biometrics.drawPrecisionOverlay(canvasCtx, detections, attributes, showLandmarks);
                canvasHasDrawing = true;

                const validAttributes = attributes
                    .filter(Boolean)
                    .map((attr) => ({ ...attr, pose: latestLiveness.pose }));
                const predictions = formatFacePredictions(validAttributes);
                window.latestFacePredictions = predictions;

                const activePred = predictions[selectedIdx] || predictions[0];
                const topExpr = activePred?.expressions?.[0];
                if (topExpr) {
                    emotionTimeline.record(topExpr.emotion, topExpr.score, now);
                }

                if (readoutSource === "live") {
                    readoutRenderer.render(predictions, null, getSignalMeta(false));
                }

                if (
                    window.introCompleted &&
                    !screenshotFrame.classList.contains("has-capture")
                ) {
                    window.captureSnapshot({ scan: true });
                }
            }

            const tickLatency = performance.now() - tickStart;
            emaLatencyMs = emaLatencyMs
                ? emaLatencyMs * 0.8 + tickLatency * 0.2
                : tickLatency;
            adjustAdaptiveInputSize(emaLatencyMs);

            if (perfStatsEl) {
                const effectiveFps = Math.min(
                    Math.round(1000 / Math.max(emaLatencyMs, TARGET_FRAME_INTERVAL_MS)),
                    60
                );
                const modeLabel = activeMode === "ssd"
                    ? "SSD"
                    : `Tiny·${TINY_INPUT_SIZES[tinySizeIdx]}`;
                const lmLabel = showLandmarks ? "LM:On" : "LM:Off";
                perfStatsEl.textContent = `${runtimeLabel}·${runtimeBackend} · ${modeLabel} · ${lmLabel} · ~${effectiveFps} FPS · ${Math.round(emaLatencyMs)} ms`;
            }
        } finally {
            isDetecting = false;
        }
    };

    const startDetectionLoop = () => {
        if (loopStarted) return;
        loopStarted = true;
        const loop = (now) => {
            runInferenceTick(now);
            requestAnimationFrame(loop);
        };
        requestAnimationFrame(loop);
    };

    const run = async () => {
        try {
            await window.cameraReadyPromise;
            syncCanvasResolution();

            if (perfStatsEl) {
                perfStatsEl.textContent = "Loading TinyFace (~1.05 MB)...";
            }
            const info = await engine.init(activeMode, identityEnabled);
            runtimeLabel = info.kind;
            runtimeBackend = info.backend || "webgl";
            setStatusIndicator("live", "Live");
            startDetectionLoop();
        } catch (error) {
            cameraPermissionGranted = false;
            setStatusIndicator("error", "Camera Blocked");
            if (perfStatsEl) perfStatsEl.textContent = "Camera unavailable";
            const introBtn = document.getElementById("intro-toggle-btn");
            if (introBtn) introBtn.disabled = true;
            workspace.style.display = "none";
            document.getElementById("no-permission-message").style.display = "block";
            console.error("Camera permission denied or initialization failed: ", error);
        }
    };

    if (retryBtn) {
        retryBtn.addEventListener("click", () => {
            setStatusIndicator("loading", "Retrying");
            window.cameraReadyPromise = initCamera();
window.cameraReadyPromise.catch(() => {});
            run();
            if (typeof window.startIntroSequence === "function") {
                window.startIntroSequence();
            }
        });
    }

    run();
});
