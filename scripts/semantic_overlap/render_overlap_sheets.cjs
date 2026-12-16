// Render the frozen HTML export offline using its own WebGL geometry and depth-tested edges.
const {chromium} = require("playwright");
const fs = require("node:fs/promises");
const path = require("node:path");
const {pathToFileURL} = require("node:url");

const root = path.resolve(__dirname, "../../research-results/semantic-overlap/overlap-error-viewer");
const output = path.join(root, "sheets");

// Runs inside the viewer page. Each column uses the same camera and triangle buffers.
function renderMesh({pairIndex, side}) {
    const pair = pairs[pairIndex];
    const raw = pair[side];
    const panel = panels[0];
    const gl = panel.gl;
    const mesh = meshData(raw);
    const gt = mesh.fields.gt;
    const delta = gt.map((label, i) => {
        const e2Correct = Number(mesh.fields.E2p[i] > 0.5) === label;
        const e5Correct = Number(mesh.fields.E5p[i] > 0.5) === label;
        if (e2Correct) return e5Correct ? 0 : 2;
        return e5Correct ? 1 : 3;
    });
    const deltaColors = [colors[0], colors[1], colors[2], "#41474b"];
    mesh.fields.change = delta;
    panel.setMesh(mesh);
    byId("boundary").checked = true;

    const tileW = 420, tileH = 285, margin = 24, labelW = 108, gap = 6, top = 153;
    panel.canvas.style.width = tileW + "px";
    panel.canvas.style.height = tileH + "px";
    const views = [[-45, 16], [135, -16], [45, 16], [-135, -16], [0, 76], [180, -76]];
    const sheet = document.createElement("canvas");
    sheet.width = 2 * margin + labelW + 4 * tileW + 3 * gap;
    sheet.height = top + views.length * (tileH + gap) + margin;
    const ctx = sheet.getContext("2d");
    ctx.fillStyle = "white";
    ctx.fillRect(0, 0, sheet.width, sheet.height);
    function text(s, x, y, font, color = "#213436") {
        ctx.font = font;
        ctx.fillStyle = color;
        ctx.fillText(s, x, y);
    }
    function key(x, y, color, label) {
        ctx.fillStyle = color;
        ctx.fillRect(x, y - 11, 12, 12);
        text(label, x + 17, y, "16px sans-serif");
    }
    text(raw.name, margin, 37, "bold 30px sans-serif");
    text("Overlap with " + pair[1 - side].name + "   ·   Reserved validation   ·   Seed 1234   ·   15,200 updates",
        margin, 64, "18px sans-serif");
    text("Purple edges join opposite ground-truth labels", sheet.width - 402, 36, "16px sans-serif", "#61309a");
    ctx.fillStyle = "#61309a";
    ctx.fillRect(sheet.width - 434, 29, 24, 3);

    const modes = ["gt", "E2e", "E5e", "change"];
    const titles = ["Ground-truth overlap", "E2 errors", "E5 errors", "E5 versus E2"];
    const keys = [["Outside", "Overlap"], ["TN", "TP", "FP", "FN"], ["TN", "TP", "FP", "FN"],
        ["Both correct", "Corrected", "Introduced", "Both fail"]];
    text("Camera", margin, 106, "bold 18px sans-serif");
    text("Yaw / pitch", margin, 134, "15px sans-serif");
    for (const [col, mode] of modes.entries()) {
        const x = margin + labelW + col * (tileW + gap);
        const palette = mode === "change" ? deltaColors : colors;
        text(titles[col], x, 107, "bold 23px sans-serif");
        if (col === 1 || col === 2) {
            text("IoU " + (100 * raw[col === 1 ? "E2" : "E5"].iou).toFixed(2) + "%",
                x + 124, 107, "17px sans-serif");
        }
        let keyX = x;
        keys[col].forEach((label, i) => {
            key(keyX, 134, palette[i], label);
            keyX += ctx.measureText(label).width + 34;
        });
        byId("left").value = mode;
        panel.setMode();
        gl.uniform3fv(panel.u["palette[0]"], palette.flatMap(rgb));
        for (const [row, [yaw, pitch]] of views.entries()) {
            const cam = cameras[0];
            cam.yaw = yaw * Math.PI / 180;
            cam.pitch = pitch * Math.PI / 180;
            cam.pan = [0, 0];
            cam.zoom = 1;
            panel.draw();
            // Fit the projected bounding box independent of masks, for the identical framing in each column.
            const matrix = gl.getUniform(panel.program, panel.u.rotation);
            const low = [Infinity, Infinity], high = [-Infinity, -Infinity];
            const positions = mesh.positions;
            for (let i = 0; i < positions.length; i += 3) {
                for (let axis = 0; axis < 2; axis++) {
                    let projected = 0;
                    for (let j = 0; j < 3; j++) projected += matrix[3 * j + axis] * (positions[i + j] - mesh.center[j]);
                    projected *= (axis === 0 ? tileH / tileW : 1) / mesh.radius;
                    low[axis] = Math.min(low[axis], projected);
                    high[axis] = Math.max(high[axis], projected);
                }
            }
            cam.zoom = 1.86 / Math.max(high[0] - low[0], high[1] - low[1]);
            cam.pan = low.map((v, j) => -cam.zoom * (v + high[j]) / 2);
            panel.draw();
            const y = top + row * (tileH + gap);
            ctx.drawImage(panel.canvas, x, y, tileW, tileH);
            if (col === 0) text(yaw + "° / " + pitch + "°", margin, y + tileH / 2, "16px sans-serif");
        }
    }
    if (gl.getError() !== gl.NO_ERROR) throw Error("WebGL drawing error");
    return {name: raw.name, data: sheet.toDataURL("image/png").split(",")[1]};
}

async function main() {
    const browser = await chromium.launch({executablePath: process.env.CHROME_BIN,
        args: ["--use-angle=swiftshader", "--enable-unsafe-swiftshader"]});
    try {
        const page = await browser.newPage({deviceScaleFactor: 1, viewport: {width: 1200, height: 900}});
        await page.goto(pathToFileURL(path.join(root, "viewer.html")).href);
        const count = await page.evaluate(() => {
            if (byId("status").textContent) throw Error(byId("status").textContent);
            byId("left").add(new Option("E5 versus E2", "change"));
            return pairs.length;
        });
        if (count !== 9) throw Error("Expected nine frozen validation pairs");
        await fs.mkdir(output, {recursive: true});
        for (let pairIndex = 0; pairIndex < count; pairIndex++) {
            for (const side of [0, 1]) {
                const {name, data} = await page.evaluate(renderMesh, {pairIndex, side});
                const file = path.join(output, (pairIndex + 1) + "-" + name + ".png");
                await fs.writeFile(file, Buffer.from(data, "base64"));
                console.log(file);
            }
        }
    } finally {
        await browser.close();
    }
}

main().catch(error => { console.error(error); process.exitCode = 1; });
