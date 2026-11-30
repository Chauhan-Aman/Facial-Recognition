/* Dedicated Web Worker running @vladmandic/face-api (TF.js 4.22.0) on OffscreenCanvas */
self.HTMLImageElement = class {};
self.HTMLVideoElement = class {};
self.HTMLCanvasElement = OffscreenCanvas;
self.CanvasRenderingContext2D = OffscreenCanvasRenderingContext2D;

importScripts("./face-api.min.js?v=7");

faceapi.env.setEnv({
    Canvas: OffscreenCanvas,
    CanvasRenderingContext2D: OffscreenCanvasRenderingContext2D,
    Image: self.HTMLImageElement,
    Video: self.HTMLVideoElement,
    ImageData,
    createCanvasElement: () => new OffscreenCanvas(300, 150),
    createImageElement: () => ({}),
    fetch: self.fetch.bind(self),
});

const MODEL_URI = "../models";
const TINY_OPTIONS = {
    160: new faceapi.TinyFaceDetectorOptions({ inputSize: 160, scoreThreshold: 0.5 }),
    224: new faceapi.TinyFaceDetectorOptions({ inputSize: 224, scoreThreshold: 0.5 }),
    320: new faceapi.TinyFaceDetectorOptions({ inputSize: 320, scoreThreshold: 0.5 }),
};
const SSD_OPTIONS = new faceapi.SsdMobilenetv1Options({ minConfidence: 0.5 });

const workCanvas = new OffscreenCanvas(720, 480);
const workCtx = workCanvas.getContext("2d");
const imageCanvas = new OffscreenCanvas(720, 480);
const imageCtx = imageCanvas.getContext("2d");

let lastFrameDetections = [];
let lastImageDetections = [];

const getDetectorOptions = (mode, tinyInputSize) =>
    mode === "ssd" ? SSD_OPTIONS : (TINY_OPTIONS[tinyInputSize] || TINY_OPTIONS[320]);

const ensureModelsLoaded = async (mode, includeIdentity) => {
    await faceapi.tf.ready();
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

    if (loaders.length > 0) {
        await Promise.all(loaders);
    }
};

const serializeBox = (box) => ({
    x: box.x,
    y: box.y,
    width: box.width,
    height: box.height,
});

const serializePositions = (landmarks) =>
    landmarks ? landmarks.positions.map((p) => ({ x: p.x, y: p.y })) : null;

const serializeExpressions = (expr) => {
    if (!expr) return null;
    return {
        neutral: expr.neutral || 0,
        happy: expr.happy || 0,
        sad: expr.sad || 0,
        angry: expr.angry || 0,
        fearful: expr.fearful || 0,
        disgusted: expr.disgusted || 0,
        surprised: expr.surprised || 0,
    };
};

self.onmessage = async (event) => {
    const msg = event.data;
    const { id, type } = msg;

    try {
        if (type === "init" || type === "ensureModels") {
            await ensureModelsLoaded(msg.mode, Boolean(msg.includeIdentity));
            self.postMessage({
                id,
                ok: true,
                backend: faceapi.tf.getBackend(),
                tfjs: faceapi.tf.version_core,
            });
            return;
        }

        if (type === "detectFrame") {
            const { bitmap, mode, tinyInputSize, showLandmarks, needAttributes, computeIdentity } = msg;
            if (workCanvas.width !== bitmap.width || workCanvas.height !== bitmap.height) {
                workCanvas.width = bitmap.width;
                workCanvas.height = bitmap.height;
            }
            workCtx.clearRect(0, 0, workCanvas.width, workCanvas.height);
            workCtx.drawImage(bitmap, 0, 0);
            bitmap.close();

            const options = getDetectorOptions(mode, tinyInputSize);
            const useTinyLandmarks = mode !== "ssd";

            const detections = showLandmarks
                ? await faceapi.detectAllFaces(workCanvas, options).withFaceLandmarks(useTinyLandmarks)
                : await faceapi.detectAllFaces(workCanvas, options);

            lastFrameDetections = detections;

            if (detections.length === 0) {
                self.postMessage({ id, ok: true, detections: [] });
                return;
            }

            let ageGenderList = null;
            let expressionsList = null;
            let descriptorList = null;

            if (needAttributes) {
                const regions = detections.map((d) => d.alignedRect || d.detection || d);
                const faceCanvases = await faceapi.extractFaces(workCanvas, regions);
                const runIdentity = computeIdentity && faceapi.nets.faceRecognitionNet.isLoaded;

                [ageGenderList, expressionsList, descriptorList] = await Promise.all([
                    Promise.all(faceCanvases.map((c) => faceapi.nets.ageGenderNet.predictAgeAndGender(c))),
                    Promise.all(faceCanvases.map((c) => faceapi.nets.faceExpressionNet.predictExpressions(c))),
                    runIdentity
                        ? Promise.all(
                            faceCanvases.map((c) => faceapi.nets.faceRecognitionNet.computeFaceDescriptor(c))
                        )
                        : Promise.resolve(null),
                ]);
            }

            const serialized = detections.map((det, idx) => {
                const box = det.detection ? det.detection.box : det.box;
                const ag = ageGenderList?.[idx];
                const expr = expressionsList?.[idx];
                const desc = descriptorList?.[idx];

                return {
                    box: serializeBox(box),
                    positions: serializePositions(det.landmarks),
                    ageGender: ag
                        ? { age: ag.age, gender: ag.gender, genderProbability: ag.genderProbability }
                        : null,
                    expressions: serializeExpressions(expr),
                    descriptor: desc ? new Float32Array(desc) : null,
                };
            });

            self.postMessage({ id, ok: true, detections: serialized });
            return;
        }

        if (type === "detectImage") {
            const { bitmap, mode, tinyInputSize, includeIdentity } = msg;
            if (imageCanvas.width !== bitmap.width || imageCanvas.height !== bitmap.height) {
                imageCanvas.width = bitmap.width;
                imageCanvas.height = bitmap.height;
            }
            imageCtx.clearRect(0, 0, imageCanvas.width, imageCanvas.height);
            imageCtx.drawImage(bitmap, 0, 0);
            bitmap.close();

            await ensureModelsLoaded(mode, Boolean(includeIdentity));
            const options = getDetectorOptions(mode, tinyInputSize);
            const useTinyLandmarks = mode !== "ssd";

            let task = faceapi
                .detectAllFaces(imageCanvas, options)
                .withFaceLandmarks(useTinyLandmarks)
                .withAgeAndGender()
                .withFaceExpressions();

            if (includeIdentity) {
                task = task.withFaceDescriptors();
            }

            const rawDets = await task;
            lastImageDetections = rawDets;

            const serialized = rawDets.map((det) => {
                const box = det.detection ? det.detection.box : det.box;
                return {
                    box: serializeBox(box),
                    positions: serializePositions(det.landmarks),
                    age: det.age,
                    gender: det.gender,
                    genderProbability: det.genderProbability,
                    expressions: serializeExpressions(det.expressions),
                    descriptor: det.descriptor ? new Float32Array(det.descriptor) : null,
                };
            });

            self.postMessage({
                id,
                ok: true,
                width: imageCanvas.width,
                height: imageCanvas.height,
                detections: serialized,
            });
            return;
        }

        if (type === "extractDescriptor") {
            const { source, faceIndex } = msg;
            await ensureModelsLoaded("tiny", true);
            const list = source === "image" ? lastImageDetections : lastFrameDetections;
            const canvas = source === "image" ? imageCanvas : workCanvas;
            const det = list[faceIndex] || list[0];
            if (!det) {
                self.postMessage({ id, ok: true, descriptor: null });
                return;
            }
            if (det.descriptor) {
                self.postMessage({ id, ok: true, descriptor: new Float32Array(det.descriptor) });
                return;
            }
            const region = det.alignedRect || det.detection || det;
            const [crop] = await faceapi.extractFaces(canvas, [region]);
            const descriptor = crop
                ? await faceapi.nets.faceRecognitionNet.computeFaceDescriptor(crop)
                : null;
            self.postMessage({
                id,
                ok: true,
                descriptor: descriptor ? new Float32Array(descriptor) : null,
            });
            return;
        }

        throw new Error(`Unknown worker message type: ${type}`);
    } catch (err) {
        self.postMessage({ id, ok: false, error: err?.message || String(err) });
    }
};
