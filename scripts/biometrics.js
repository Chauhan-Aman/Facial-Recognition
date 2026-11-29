/**
 * Biometric geometry, local identity storage, precision canvas overlays, and export helpers.
 */
(() => {
    const STORAGE_KEY = "fr_enrolled_subjects_v1";
    const EAR_CLOSE_THRESHOLD = 0.21;
    const EAR_OPEN_THRESHOLD = 0.24;
    const MAX_SAMPLES_PER_SUBJECT = 5;

    const distance = (a, b) => Math.hypot(a.x - b.x, a.y - b.y);

    const computeEyeAspectRatio = (eyePts) => {
        if (!eyePts || eyePts.length < 6) return 0.3;
        const v1 = distance(eyePts[1], eyePts[5]);
        const v2 = distance(eyePts[2], eyePts[4]);
        const h = Math.max(1e-5, distance(eyePts[0], eyePts[3]));
        return (v1 + v2) / (2 * h);
    };

    const estimateHeadPose = (landmarks) => {
        if (!landmarks) return "Unknown";
        const jaw = landmarks.getJawOutline();
        const nose = landmarks.getNose();
        const leftEye = landmarks.getLeftEye();
        const rightEye = landmarks.getRightEye();
        if (!jaw.length || !nose.length || !leftEye.length || !rightEye.length) {
            return "Unknown";
        }

        const noseTip = nose[3] || nose[0];
        const leftJaw = jaw[0];
        const rightJaw = jaw[16];
        const chin = jaw[8];

        const eyeMidY =
            (leftEye.reduce((sum, p) => sum + p.y, 0) / leftEye.length +
                rightEye.reduce((sum, p) => sum + p.y, 0) / rightEye.length) *
            0.5;

        const jawSpan = Math.max(1, rightJaw.x - leftJaw.x);
        const yawOffset = ((noseTip.x - leftJaw.x) / jawSpan - 0.5) * 2;
        const vertSpan = Math.max(1, chin.y - eyeMidY);
        const pitchRatio = (noseTip.y - eyeMidY) / vertSpan;

        const parts = [];
        if (yawOffset < -0.22) parts.push("Turned L");
        else if (yawOffset > 0.22) parts.push("Turned R");

        if (pitchRatio < 0.33) parts.push("Up");
        else if (pitchRatio > 0.57) parts.push("Down");

        return parts.length ? parts.join(" · ") : "Center";
    };

    const createLivenessTracker = () => {
        let wasClosed = false;
        let blinkCount = 0;
        let lastPose = "Center";
        const posesSeen = new Set();

        return {
            update: (landmarks) => {
                if (!landmarks) {
                    return { blinkCount, status: "Off (LM disabled)", pose: "N/A", ear: null };
                }
                const leftEar = computeEyeAspectRatio(landmarks.getLeftEye());
                const rightEar = computeEyeAspectRatio(landmarks.getRightEye());
                const ear = (leftEar + rightEar) * 0.5;

                if (!wasClosed && ear < EAR_CLOSE_THRESHOLD) {
                    wasClosed = true;
                } else if (wasClosed && ear > EAR_OPEN_THRESHOLD) {
                    wasClosed = false;
                    blinkCount += 1;
                }

                lastPose = estimateHeadPose(landmarks);
                if (lastPose !== "Unknown") posesSeen.add(lastPose);

                const verified = blinkCount >= 1 || posesSeen.size >= 2;
                const status = verified
                    ? `Verified (${blinkCount} blink${blinkCount === 1 ? "" : "s"})`
                    : "Monitoring";

                return { blinkCount, status, pose: lastPose, ear };
            },
            reset: () => {
                wasClosed = false;
                blinkCount = 0;
                lastPose = "Center";
                posesSeen.clear();
            },
        };
    };

    // Local identity storage (1:N face matching)
    const loadEnrolledSubjects = () => {
        try {
            const raw = localStorage.getItem(STORAGE_KEY);
            if (!raw) return [];
            const parsed = JSON.parse(raw);
            if (!Array.isArray(parsed)) return [];
            return parsed
                .filter((item) => typeof item?.label === "string" && Array.isArray(item?.descriptors))
                .map((item) => ({
                    label: item.label,
                    descriptors: item.descriptors.map((arr) => new Float32Array(arr)),
                }));
        } catch {
            return [];
        }
    };

    const saveEnrolledSubjects = (subjects) => {
        const serializable = subjects.map((item) => ({
            label: item.label,
            descriptors: item.descriptors.map((desc) => Array.from(desc)),
        }));
        localStorage.setItem(STORAGE_KEY, JSON.stringify(serializable));
    };

    const buildFaceMatcher = (subjects, threshold = 0.55) => {
        if (!subjects || subjects.length === 0) return null;
        const labeled = subjects.map(
            (item) => new faceapi.LabeledFaceDescriptors(item.label, item.descriptors)
        );
        return new faceapi.FaceMatcher(labeled, threshold);
    };

    const upsertSubjectDescriptor = (subjects, rawLabel, descriptor) => {
        const label = rawLabel.trim();
        if (!label || !descriptor) return subjects;
        const copy = subjects.map((item) => ({
            label: item.label,
            descriptors: [...item.descriptors],
        }));

        const existing = copy.find((item) => item.label.toLowerCase() === label.toLowerCase());
        if (existing) {
            existing.label = label;
            existing.descriptors.push(new Float32Array(descriptor));
            if (existing.descriptors.length > MAX_SAMPLES_PER_SUBJECT) {
                existing.descriptors.shift();
            }
        } else {
            copy.push({ label, descriptors: [new Float32Array(descriptor)] });
        }
        saveEnrolledSubjects(copy);
        return copy;
    };

    const removeSubjectByLabel = (subjects, label) => {
        const next = subjects.filter((item) => item.label !== label);
        saveEnrolledSubjects(next);
        return next;
    };

    const getBox = (det) => (det.detection ? det.detection.box : det.box);

    const drawCornerBox = (ctx, box, strokeColor, bracketColor, lineWidth = 2) => {
        const x = Math.round(box.x);
        const y = Math.round(box.y);
        const w = Math.round(box.width);
        const h = Math.round(box.height);
        const corner = Math.max(10, Math.min(20, Math.round(Math.min(w, h) * 0.16)));

        ctx.strokeStyle = strokeColor;
        ctx.lineWidth = 1;
        ctx.strokeRect(x + 0.5, y + 0.5, w, h);

        ctx.strokeStyle = bracketColor;
        ctx.lineWidth = lineWidth;
        ctx.beginPath();
        ctx.moveTo(x, y + corner);
        ctx.lineTo(x, y);
        ctx.lineTo(x + corner, y);
        ctx.moveTo(x + w - corner, y);
        ctx.lineTo(x + w, y);
        ctx.lineTo(x + w, y + corner);
        ctx.moveTo(x + w, y + h - corner);
        ctx.lineTo(x + w, y + h);
        ctx.lineTo(x + w - corner, y + h);
        ctx.moveTo(x + corner, y + h);
        ctx.lineTo(x, y + h);
        ctx.lineTo(x, y + h - corner);
        ctx.stroke();

        return { x, y, w, h };
    };

    const drawPrecisionOverlay = (ctx, detections, attributes, showLandmarks) => {
        const canvasWidth = ctx.canvas.width;

        detections.forEach((det, idx) => {
            const box = getBox(det);
            const attr = attributes[idx];
            const { x, y } = drawCornerBox(
                ctx,
                box,
                "rgba(52, 211, 153, 0.38)",
                "#34d399"
            );

            if (showLandmarks && det.landmarks && det.landmarks.positions) {
                ctx.fillStyle = "rgba(238, 242, 246, 0.78)";
                ctx.beginPath();
                const pts = det.landmarks.positions;
                for (let i = 0; i < pts.length; i++) {
                    const px = pts[i].x;
                    const py = pts[i].y;
                    ctx.moveTo(px + 1.4, py);
                    ctx.arc(px, py, 1.4, 0, Math.PI * 2);
                }
                ctx.fill();
            }

            if (attr) {
                let topEmotion = "";
                let topScore = -1;
                for (const [emotion, score] of Object.entries(attr.expressions || {})) {
                    if (score > topScore) {
                        topScore = score;
                        topEmotion = emotion;
                    }
                }
                const conf = Math.round(attr.genderProbability * 100);
                const age = Math.round(attr.age);
                const idPrefix = attr.identity && attr.identity.label !== "Unknown"
                    ? `${attr.identity.label} · `
                    : "";
                const label = topEmotion
                    ? `${idPrefix}${attr.gender} ${conf}% · ${age}y · ${topEmotion} ${Math.round(topScore * 100)}%`
                    : `${idPrefix}${attr.gender} ${conf}% · ${age}y`;

                ctx.font = '600 12px ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
                const textMetrics = ctx.measureText(label);
                const padX = 8;
                const badgeW = Math.ceil(textMetrics.width) + padX * 2;
                const badgeH = 22;
                const badgeX = Math.max(4, Math.min(x, canvasWidth - badgeW - 4));
                const badgeY = y - badgeH - 6 >= 4 ? y - badgeH - 6 : y + 6;

                ctx.fillStyle = "rgba(10, 12, 15, 0.86)";
                ctx.fillRect(badgeX, badgeY, badgeW, badgeH);
                ctx.fillStyle = "#34d399";
                ctx.fillRect(badgeX, badgeY, 2, badgeH);
                ctx.fillStyle = "#eef2f6";
                ctx.textBaseline = "middle";
                ctx.fillText(label, badgeX + padX, badgeY + badgeH * 0.5);
            }
        });
    };

    const drawSnapshotOverlay = (canvas, detections, predictions, activeIndex = 0) => {
        if (!canvas) return;
        const ctx = canvas.getContext("2d");
        ctx.clearRect(0, 0, canvas.width, canvas.height);
        if (!detections || detections.length === 0) return;

        detections.forEach((det, idx) => {
            const isSelected = idx === activeIndex;
            const box = getBox(det);
            const pred = predictions[idx];
            const { x, y } = drawCornerBox(
                ctx,
                box,
                isSelected ? "rgba(52, 211, 153, 0.45)" : "rgba(141, 152, 168, 0.3)",
                isSelected ? "#34d399" : "#8d98a8",
                isSelected ? 2.5 : 1.5
            );

            const idName = pred?.identity && pred.identity !== "Unknown" ? ` · ${pred.identity}` : "";
            const tag = `#${idx + 1}${idName}`;
            ctx.font = '600 11px ui-monospace, "SFMono-Regular", Menlo, Consolas, monospace';
            const padX = 6;
            const w = Math.ceil(ctx.measureText(tag).width) + padX * 2;
            const h = 18;
            const bx = Math.max(2, Math.min(x, canvas.width - w - 2));
            const by = y - h - 4 >= 2 ? y - h - 4 : y + 4;

            ctx.fillStyle = "rgba(10, 12, 15, 0.88)";
            ctx.fillRect(bx, by, w, h);
            ctx.fillStyle = isSelected ? "#34d399" : "#8d98a8";
            ctx.fillRect(bx, by, 2, h);
            ctx.fillStyle = "#eef2f6";
            ctx.textBaseline = "middle";
            ctx.fillText(tag, bx + padX, by + h * 0.5);
        });
    };

    const triggerBlobDownload = (blob, filename) => {
        const url = URL.createObjectURL(blob);
        const link = document.createElement("a");
        link.href = url;
        link.download = filename;
        document.body.appendChild(link);
        link.click();
        link.remove();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
    };

    const exportAnnotatedSnapshotPng = (imgEl, overlayCanvas) => {
        if (!imgEl || !imgEl.src || !imgEl.naturalWidth) return false;
        const out = document.createElement("canvas");
        out.width = imgEl.naturalWidth;
        out.height = imgEl.naturalHeight;
        const ctx = out.getContext("2d");
        ctx.drawImage(imgEl, 0, 0, out.width, out.height);
        if (overlayCanvas && overlayCanvas.width && overlayCanvas.height) {
            ctx.drawImage(overlayCanvas, 0, 0, out.width, out.height);
        }
        out.toBlob((blob) => {
            if (blob) {
                triggerBlobDownload(blob, `facial-analysis-${Date.now()}.png`);
            }
        }, "image/png");
        return true;
    };

    const exportTelemetryJson = (payload) => {
        const blob = new Blob([JSON.stringify(payload, null, 2)], { type: "application/json" });
        triggerBlobDownload(blob, `facial-telemetry-${Date.now()}.json`);
    };

    window.Biometrics = {
        estimateHeadPose,
        createLivenessTracker,
        loadEnrolledSubjects,
        buildFaceMatcher,
        upsertSubjectDescriptor,
        removeSubjectByLabel,
        drawPrecisionOverlay,
        drawSnapshotOverlay,
        exportAnnotatedSnapshotPng,
        exportTelemetryJson,
    };
})();
