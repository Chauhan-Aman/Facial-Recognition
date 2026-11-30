import http from "node:http";
import fs from "node:fs";
import path from "node:path";
import assert from "node:assert/strict";
import { fileURLToPath } from "node:url";
import { chromium } from "playwright-core";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, "..");
const FIXTURE_FACE = path.join(__dirname, "fixtures", "sample-face.jpg");

const MIME_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".webmanifest": "application/manifest+json; charset=utf-8",
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".mp4": "video/mp4",
};

const startStaticServer = () =>
    new Promise((resolve) => {
        const server = http.createServer((req, res) => {
            const rawPath = (req.url || "/").split("?")[0];
            const relPath = rawPath === "/" ? "index.html" : rawPath.replace(/^\/+/, "");
            const filePath = path.resolve(ROOT, relPath);
            if (!filePath.startsWith(ROOT) || !fs.existsSync(filePath) || fs.statSync(filePath).isDirectory()) {
                res.writeHead(404);
                res.end("Not Found");
                return;
            }
            const ext = path.extname(filePath).toLowerCase();
            res.writeHead(200, { "Content-Type": MIME_TYPES[ext] || "application/octet-stream" });
            fs.createReadStream(filePath).pipe(res);
        });
        server.listen(0, "127.0.0.1", () => {
            const { port } = server.address();
            resolve({ server, baseUrl: `http://127.0.0.1:${port}` });
        });
    });

const runTests = async () => {
    const { server, baseUrl } = await startStaticServer();
    let browser;

    try {
        // 1. Live Fake Camera + Web Worker + Controls + Skip/Replay Intro
        browser = await chromium.launch({
            headless: true,
            args: [
                "--use-fake-device-for-media-stream",
                "--use-fake-ui-for-media-stream",
            ],
        });

        const liveCtx = await browser.newContext({ viewport: { width: 1280, height: 800 } });
        const page = await liveCtx.newPage();
        const pageErrors = [];
        page.on("pageerror", (err) => pageErrors.push(err.message));

        await page.goto(`${baseUrl}/`, { waitUntil: "domcontentloaded" });

        await page.waitForFunction(() => {
            const badge = document.getElementById("status-badge")?.textContent?.trim();
            const perf = document.getElementById("perf-stats")?.textContent || "";
            return badge === "Live" && perf.includes("FPS");
        }, null, { timeout: 20000 });

        const perfText = await page.textContent("#perf-stats");
        assert.match(perfText, /Worker·webgl/i, `Expected Worker·webgl telemetry, got: ${perfText}`);
        assert.match(perfText, /Tiny·320/, `Expected Tiny·320 telemetry, got: ${perfText}`);

        const placeholderHidden = await page.locator("#camera-placeholder").evaluate((el) =>
            el.classList.contains("is-hidden")
        );
        assert.equal(placeholderHidden, true, "Camera placeholder should be hidden");

        // Skip intro immediately
        await page.click("#intro-toggle-btn");
        await page.waitForSelector("#analyze-results.is-visible", { timeout: 5000 });
        await page.waitForFunction(() =>
            document.getElementById("screenshot-container")?.classList.contains("has-capture")
        , null, { timeout: 5000 });

        assert.equal(await page.textContent("#intro-toggle-btn"), "Replay Intro");
        assert.equal(await page.isDisabled("#source-snap-btn"), false);
        assert.equal(await page.isDisabled("#export-png-btn"), false);

        // Switch detector to SSD (wait for actual SSD inference tick) and back to Tiny
        await page.selectOption("#detector-mode", "ssd");
        await page.waitForFunction(() =>
            (document.getElementById("perf-stats")?.textContent || "").includes("SSD ·")
        , null, { timeout: 25000 });
        await page.selectOption("#detector-mode", "tiny");
        await page.waitForFunction(() =>
            (document.getElementById("perf-stats")?.textContent || "").includes("Tiny·")
        , null, { timeout: 15000 });

        // Toggle Landmarks off and on
        await page.click('label[for="toggle-landmarks"]');
        await page.waitForFunction(() =>
            (document.getElementById("perf-stats")?.textContent || "").includes("LM:Off")
        , null, { timeout: 5000 });
        await page.click('label[for="toggle-landmarks"]');

        // Replay intro -> skip again
        await page.click("#intro-toggle-btn");
        await page.waitForFunction(() =>
            !document.getElementById("container")?.classList.contains("has-inspector")
        , null, { timeout: 3000 });
        await page.click("#intro-toggle-btn");
        await page.waitForSelector("#analyze-results.is-visible", { timeout: 3000 });

        const desktopOverflow = await page.evaluate(() =>
            document.documentElement.scrollWidth > window.innerWidth
        );
        assert.equal(desktopOverflow, false, "Desktop layout must not overflow horizontally");
        assert.deepEqual(pageErrors, [], `Unexpected page errors in live mode: ${pageErrors.join("; ")}`);
        await liveCtx.close();

        // 2. Camera Blocked -> Photo Mode + Real Face Detection + Identity Enrollment/Match + Exports + Mobile
        const photoCtx = await browser.newContext({
            viewport: { width: 1280, height: 800 },
            acceptDownloads: true,
        });
        const photoPage = await photoCtx.newPage();
        const photoErrors = [];
        photoPage.on("pageerror", (err) => photoErrors.push(err.message));

        await photoPage.addInitScript(() => {
            Object.defineProperty(navigator, "mediaDevices", {
                value: {
                    getUserMedia: () => Promise.reject(new DOMException("Permission denied", "NotAllowedError")),
                    enumerateDevices: () => Promise.resolve([]),
                },
            });
        });

        await photoPage.goto(`${baseUrl}/`, { waitUntil: "domcontentloaded" });
        await photoPage.waitForSelector("#no-permission-message", { state: "visible", timeout: 8000 });
        assert.equal(await photoPage.textContent("#status-badge"), "Camera Blocked");

        // Upload real face fixture via Analyze a Photo fallback
        const [chooser] = await Promise.all([
            photoPage.waitForEvent("filechooser"),
            photoPage.click("#upload-fallback-btn"),
        ]);
        await chooser.setFiles(FIXTURE_FACE);

        await photoPage.waitForFunction(() => {
            const age = document.getElementById("metric-age")?.textContent || "--";
            return age !== "--";
        }, null, { timeout: 20000 });

        assert.equal(await photoPage.textContent("#status-badge"), "Photo Mode");
        assert.equal(await photoPage.textContent("#metric-faces"), "1");
        assert.equal((await photoPage.textContent("#metric-gender")).toLowerCase(), "male");

        // Verify snapshot overlay canvas actually rendered bounding box pixels
        const hasOverlayPixels = await photoPage.evaluate(() => {
            const c = document.getElementById("snapshot-canvas");
            const data = c.getContext("2d").getImageData(0, 0, c.width, c.height).data;
            for (let i = 3; i < data.length; i += 4) {
                if (data[i] > 0) return true;
            }
            return false;
        });
        assert.equal(hasOverlayPixels, true, "Snapshot canvas should render face overlay");

        // Enable Identity Mode -> enroll subject -> verify 1:N match
        await photoPage.click('label[for="toggle-identity"]');
        await photoPage.waitForSelector("#identity-panel", { state: "visible", timeout: 15000 });
        await photoPage.fill("#enroll-name-input", "Arthur");
        await photoPage.click("#enroll-btn");

        await photoPage.waitForFunction(() => {
            const idText = document.getElementById("metric-identity")?.textContent || "";
            return idText.startsWith("Arthur");
        }, null, { timeout: 10000 });

        const chipsText = await photoPage.textContent("#enrolled-list");
        assert.match(chipsText, /Arthur \(1\)/);

        // Verify JSON & PNG exports
        const [jsonDownload] = await Promise.all([
            photoPage.waitForEvent("download"),
            photoPage.click("#export-json-btn"),
        ]);
        assert.match(jsonDownload.suggestedFilename(), /^facial-telemetry-.*\.json$/);

        const [pngDownload] = await Promise.all([
            photoPage.waitForEvent("download"),
            photoPage.click("#export-png-btn"),
        ]);
        assert.match(pngDownload.suggestedFilename(), /^facial-analysis-.*\.png$/);

        // Mobile viewport overflow check
        await photoPage.setViewportSize({ width: 390, height: 844 });
        const mobileOverflow = await photoPage.evaluate(() =>
            document.documentElement.scrollWidth > window.innerWidth
        );
        assert.equal(mobileOverflow, false, "Mobile layout (390px) must not overflow horizontally");
        assert.deepEqual(photoErrors, [], `Unexpected page errors in photo mode: ${photoErrors.join("; ")}`);

        await photoCtx.close();
        console.log("E2E_ALL_PASSED");
    } finally {
        if (browser) await browser.close();
        server.closeAllConnections();
        server.close();
    }
};

runTests().catch((err) => {
    console.error("E2E_FAILED:", err);
    process.exit(1);
});

