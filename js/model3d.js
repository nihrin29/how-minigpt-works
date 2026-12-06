// A small hand-written 3D viewer of my GPT (no 3D library): every box is projected with
// perspective, faces are sorted far-to-near ("painter's algorithm") and filled on a 2D canvas.
// x = token positions (context window), y = up through the layers, z = model width (768 numbers).
(function () {
  const cv = document.getElementById("m3d");
  if (!cv) return;
  const ctx = cv.getContext("2d");
  const info = document.getElementById("m3d-info");

  // ---------- real numbers from model.py ----------
  const P = {
    tokEmb: 8192 * 768, posEmb: 256 * 768, ln: 2 * 768,
    qkv: 768 * 3 * 768, proj: 768 * 768 + 768,
    ffUp: 768 * 3072 + 3072, ffDown: 3072 * 768 + 768, headBias: 8192,
  };
  P.attn = P.qkv + P.proj;
  P.ff = P.ffUp + P.ffDown;
  P.block = P.attn + P.ff + 2 * P.ln;
  P.total = 13 * P.block + P.tokEmb + P.posEmb + P.ln + P.headBias;   // = 98,610,176
  const n = (v) => v.toLocaleString("en-US");

  const HEADS = ["#7a4fb5", "#2f6db5", "#2a9d8f", "#4d9a3c", "#c9a227", "#d9622b", "#c2410c", "#b5306b", "#8b5cf6", "#0e7490", "#65a30d", "#a16207"];
  const C = { token: "#2f6db5", embed: "#5b8fd1", ln: "#bdb3a0", attn: "#7a4fb5", proj: "#a78bd0", ff: "#d9622b", ffDown: "#b5521f", out: "#1f4d3a", pipe: "#2d6a4f", hot: "#e08a3c" };
  const X = 16, Z = 6;   // drawn size of one T × C slab: 16 columns (each = 16 positions) × 6 deep (= 768)

  // ---------- state ----------
  let W = 0, H = 0, yaw = -0.45, pitch = 0.25, zoom = 1, auto = true, autoT = 0;
  let mode = "overview", open = -1, e = 0, run = null, hits = [];
  const lerp = (a, b, t) => a + (b - a) * t;

  // ---------- the scene for the current state ----------
  function scene() {
    const boxes = [], labels = [], dims = [];
    const box = (x, y, z, w, h, d, color, tag, alpha = 1) => { const b = { x, y, z, w, h, d, color, tag, alpha }; boxes.push(b); return b; };
    const hot = (b) => { if (b) { b.hot = true; b.alpha = 1; } };
    const stage = run ? run.stage : -1;   // which part the forward-pass animation is on

    for (let i = 0; i < 16; i++) box(-7.5 + i, -4.2, 0, 0.78, 0.78, 0.78, C.token, "tokens");
    if (stage === 0) boxes.forEach(hot);
    const emb = box(0, -2.6, 0, X, 0.3, Z, C.embed, "embed", 0.9);
    if (stage === 1) hot(emb);

    // 13 blocks; the open one is "exploded" by e (0 = closed, 1 = fully open)
    let y = -1.6, focus = 0;
    const blockY = [], sub = [];
    for (let i = 0; i < 13; i++) {
      const t = i === open ? e : 0;
      const gap = lerp(0.04, 0.9, t);
      const showHeads = t > 0.02 || mode === "heads";
      const layers = [
        ["ln1", lerp(0.06, 0.18, t)], ["attn", lerp(0.4, 1.2, t)], ["proj", lerp(0, 0.25, t)],
        ["ln2", lerp(0.06, 0.18, t)], ["ffUp", lerp(0.4, 0.7, t)], ["ffDown", lerp(0, 0.7, t)],
      ];
      const y0 = y;
      const myBoxes = [];
      layers.forEach(([kind, h]) => {
        if (h < 0.01) return;
        const cy = y + h / 2, tag = "block:" + i;
        if (kind === "attn") {
          const hg = lerp(0, 0.22, t), slice = (Z - 11 * hg) / 12;
          for (let k = 0; k < 12; k++) {
            const z = -Z / 2 + slice / 2 + k * (slice + hg);
            myBoxes.push(box(0, cy, z, X, h, slice, showHeads ? HEADS[k] : C.attn, tag, showHeads ? 0.92 : 0.85));
          }
        } else if (kind === "ffUp") {
          myBoxes.push(box(0, cy, 0, X, h, lerp(Z, 4 * Z, t), C.ff, tag, 0.85));
        } else {
          const col = kind === "proj" ? C.proj : kind === "ffDown" ? C.ffDown : C.ln;
          myBoxes.push(box(0, cy, 0, X, h, Z, col, tag, 0.9));
        }
        if (t > 0.6) sub.push([kind, cy, i]);
        y += h + gap;
      });
      blockY.push([y0, y - gap]);
      if (i === open) focus = (y0 + y - gap) / 2;
      else if (e > 0.02) myBoxes.forEach((b) => (b.alpha *= 1 - 0.95 * e));   // fade the other blocks
      if (mode === "ff") myBoxes.filter((b) => b.color === C.ff).forEach((b) => (b.hot = true));
      if (stage === 2 + i) myBoxes.forEach(hot);
      y += lerp(0.38, 0.9, t);
    }

    const lnf = box(0, y + 0.05, 0, X, 0.1, Z, C.ln, "head", 0.9);
    const head = box(0, y + 0.55, 0, X, 0.4, 14, C.out, "head", 0.55);
    const next = box(7.5, y + 1.6, 0, 0.78, 0.78, 0.78, C.hot, "head");
    if (stage === 15) [lnf, head, next].forEach(hot);
    const topY = y + 2;

    // residual stream: a pipe at the left, joined to every block
    const pipeOn = mode === "residual";
    box(-9.7, (-2.6 + y) / 2, 0, 0.45, y + 2.6, 0.45, C.pipe, "pipe", pipeOn ? 0.95 : 0.3);
    if (pipeOn) blockY.forEach(([a, b]) => { box(-8.85, a + 0.05, 0, 1.3, 0.1, 0.3, C.pipe, "pipe", 0.9); box(-8.85, b - 0.05, 0, 1.3, 0.1, 0.3, C.pipe, "pipe", 0.9); });
    if (run && stage >= 1 && stage <= 15) {
      const yy = stage === 1 ? -2.6 : stage === 15 ? y : (blockY.at(stage - 2)[0] + blockY.at(stage - 2)[1]) / 2;
      box(-9.7, yy, 0, 0.9, 0.9, 0.9, C.hot, "pipe");
    }

    // ---------- labels for the current mode ----------
    const L = (x, y, z, text, dx = 14, dy = 0, strong = false) => labels.push({ p: [x, y, z], text, dx, dy, strong });
    const mid = (i) => (blockY.at(i)[0] + blockY.at(i)[1]) / 2;
    // (the model lies on its side: a label at x = 8 sits above a slab, at x = -8 below it)
    if (mode === "overview") {
      L(-8, -4.2, 0, "Input: token IDs", 0, 22);
      L(8, -2.6, 0, "Embedding", 0, -16);
      L(8, mid(6), 0, "13 Transformer blocks", 0, -16, true);
      L(-8, y + 0.55, 0, "Output layer: 8,192 scores", 0, 22);
      L(8.2, y + 1.6, 0, "Next token", 0, -16);
    }
    if (mode === "blocks") {
      blockY.forEach((_, i) => L(8, mid(i), 0, String(i + 1), 0, -12, true));
      L(-8, mid(6), 0, "13 blocks: same shape, different learned numbers", 0, 22);
    }
    if (mode === "context") dims.push({ a: [-8, -5.4, 0.6], b: [8, -5.4, 0.6], text: "context: 256 positions", left: true });
    if (mode === "width") dims.push({ a: [8.4, -2.6, -Z / 2], b: [8.4, -2.6, Z / 2], text: "width: 768 numbers per position" });
    if (mode === "residual") L(-9.7, mid(9), 0, "residual stream: x = x + block(x)", 0, 22, true);
    if (mode === "heads" && open >= 0 && e > 0.6) {
      const s = sub.find((q) => q[0] === "attn");
      if (s) dims.push({ a: [8.4, s[1], -Z / 2 - 1.2], b: [8.4, s[1], Z / 2 + 1.2], text: "12 heads × 64 numbers = 768" });
    }
    if (mode === "ff" && open >= 0 && e > 0.6) {
      const s = sub.find((q) => q[0] === "ffUp");
      if (s) dims.push({ a: [8.4, s[1], -2 * Z], b: [8.4, s[1], 2 * Z], text: "3,072 = 4 × 768 (then GELU)" });
    }
    if (open >= 0 && e > 0.6 && (mode === "block" || mode === "overview")) {
      const names = { ln1: "LayerNorm 1", attn: "12 attention heads", proj: "join heads + project", ln2: "LayerNorm 2", ffUp: "up: 768 → 3,072 + GELU", ffDown: "down: 3,072 → 768" };
      const spot = { ln1: [-8, 22], attn: [8, -14], proj: [-8, 40], ln2: [8, -32], ffUp: [-8, 58], ffDown: [8, -50] };   // staggered above / below
      sub.forEach(([k, cy]) => L(spot[k][0], cy, 0, names[k], 0, spot[k][1]));
    }
    return { boxes, labels, dims, minY: -4.6, maxY: topY, focus };
  }

  // ---------- camera ----------
  let cam;
  function setCam(s) {
    const mid = (s.minY + s.maxY) / 2, span = s.maxY - s.minY;
    const t = open >= 0 ? e : 0;   // while a block opens, fly the camera to it
    cam = { cx: lerp(mid, s.focus, t), cy: 0, sx: 0, dist: lerp(span * 1.25 + 10, 30, t) / zoom, f: H * 1.55, cyw: Math.cos(yaw), syw: Math.sin(yaw), cp: Math.cos(pitch), sp: Math.sin(pitch) };
  }
  const rot = (x, y, z) => {   // world → camera (yaw around y, then pitch around x)
    const x1 = x * cam.cyw - z * cam.syw, z1 = x * cam.syw + z * cam.cyw;
    return [x1, y * cam.cp - z1 * cam.sp, y * cam.sp + z1 * cam.cp];
  };
  // the scene is built standing up; swapping its x and y lays it on its side (input left, output right)
  const toCam = (p) => { const r = rot(p[1] - cam.cx, p[0] - cam.cy, p[2]); r[2] += cam.dist; return r; };
  const toScreen = (c) => [W / 2 + cam.sx + (c[0] * cam.f) / c[2], H / 2 - (c[1] * cam.f) / c[2]];

  // ---------- drawing ----------
  const FACES = [[0, 1, 2, 3, 0, 0, -1], [5, 4, 7, 6, 0, 0, 1], [4, 0, 3, 7, -1, 0, 0], [1, 5, 6, 2, 1, 0, 0], [3, 2, 6, 7, 0, 1, 0], [4, 5, 1, 0, 0, -1, 0]];
  const rgb = (hex) => [1, 3, 5].map((i) => parseInt(hex.slice(i, i + 2), 16));
  const LIGHT = (() => { const v = [-0.35, 0.8, -0.5], m = Math.hypot(...v); return v.map((a) => a / m); })();

  function draw() {
    if (!W) return;
    const s = scene();
    setCam(s);
    ctx.clearRect(0, 0, W, H);
    const faces = [];
    s.boxes.forEach((b) => {
      if (b.alpha < 0.06) return;   // almost invisible: skip
      const v = [];
      for (const [sx, sy, sz] of [[-1, -1, -1], [1, -1, -1], [1, 1, -1], [-1, 1, -1], [-1, -1, 1], [1, -1, 1], [1, 1, 1], [-1, 1, 1]])
        v.push(toCam([b.x + (sx * b.w) / 2, b.y + (sy * b.h) / 2, b.z + (sz * b.d) / 2]));
      FACES.forEach((f) => {
        const nrm = rot(f[5], f[4], f[6]);   // same x/y swap as toCam
        const c = [0, 1, 2].map((k) => (v[f[0]][k] + v[f[1]][k] + v[f[2]][k] + v[f[3]][k]) / 4);
        if (nrm[0] * c[0] + nrm[1] * c[1] + nrm[2] * c[2] >= 0) return;   // facing away
        if ([f[0], f[1], f[2], f[3]].some((k) => v[k][2] < 1)) return;   // behind the camera
        const lit = 0.6 + 0.4 * Math.max(0, nrm[0] * LIGHT[0] + nrm[1] * LIGHT[1] + nrm[2] * LIGHT[2]);
        faces.push({ pts: [f[0], f[1], f[2], f[3]].map((k) => toScreen(v[k])), depth: c[2], b, lit });
      });
    });
    faces.sort((p, q) => q.depth - p.depth);
    hits = [];
    faces.forEach(({ pts, b, lit }) => {
      const [r, g, bl] = rgb(b.color).map((c) => Math.round(Math.min(255, c * lit + (b.hot ? 40 : 0))));
      ctx.beginPath(); pts.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.closePath();
      ctx.fillStyle = `rgba(${r},${g},${bl},${b.alpha})`; ctx.fill();
      ctx.strokeStyle = b.hot ? "#e08a3c" : "rgba(31,42,36,0.25)"; ctx.lineWidth = b.hot ? 1.6 : 0.6; ctx.stroke();
      hits.push({ pts, tag: b.tag });
    });
    // dimension lines
    s.dims.forEach((d) => {
      const a = toScreen(toCam(d.a)), b = toScreen(toCam(d.b));
      ctx.strokeStyle = "#1f4d3a"; ctx.lineWidth = 1.5; ctx.beginPath(); ctx.moveTo(a[0], a[1]); ctx.lineTo(b[0], b[1]); ctx.stroke();
      const ang = Math.atan2(b[1] - a[1], b[0] - a[0]) + Math.PI / 2;
      [a, b].forEach((p) => { ctx.beginPath(); ctx.moveTo(p[0] + 6 * Math.cos(ang), p[1] + 6 * Math.sin(ang)); ctx.lineTo(p[0] - 6 * Math.cos(ang), p[1] - 6 * Math.sin(ang)); ctx.stroke(); });
      if (d.left) text(Math.min(a[0], b[0]) - 10, (a[1] + b[1]) / 2 + 4, d.text, true, "right");
      else text((a[0] + b[0]) / 2 + 8, (a[1] + b[1]) / 2 - 12, d.text, true, "left");
    });
    // labels with a short leader line (dx = 0: the text sits centred above or below its point)
    s.labels.forEach((l) => {
      const p = toScreen(toCam(l.p));
      const tx = p[0] + l.dx, ty = p[1] + l.dy;
      const endY = l.dx === 0 ? ty + (l.dy < 0 ? 2 : -12) : ty;
      ctx.strokeStyle = "rgba(31,77,58,0.55)"; ctx.lineWidth = 1; ctx.beginPath(); ctx.moveTo(p[0], p[1]); ctx.lineTo(tx - (l.dx > 0 ? 3 : l.dx < 0 ? -3 : 0), endY); ctx.stroke();
      text(tx, ty + 4, l.text, l.strong, l.dx > 0 ? "left" : l.dx < 0 ? "right" : "center");
    });
  }
  function text(x, y, words, strong, align) {
    ctx.font = `${strong ? 700 : 500} ${W < 520 ? 11 : 13}px "Segoe UI", system-ui, sans-serif`;
    ctx.textAlign = align; ctx.lineJoin = "round";
    ctx.strokeStyle = "rgba(251,248,241,0.95)"; ctx.lineWidth = 4; ctx.strokeText(words, x, y);
    ctx.fillStyle = strong ? "#1f4d3a" : "#1f2a24"; ctx.fillText(words, x, y);
  }

  // ---------- explanations ----------
  const TEXT = {
    overview: `<b>The whole model, left to right.</b> 256 token IDs go in. The embedding turns each into 768 numbers. 13 identical Transformer blocks refine those numbers. The output layer turns them into 8,192 scores (one per possible next token) at every position.<br><b>${n(P.total)}</b> parameters in total. Drag to rotate, click any block to open it.`,
    context: `<b>Context window (block_size) = 256.</b> The model reads up to 256 tokens at once, and every block works on all 256 positions in parallel. The drawing shows 16 columns to stay readable; each stands for 16 positions.<br>Position embedding: 256 × 768 = <b>${n(P.posEmb)}</b> parameters.`,
    width: `<b>Model width (n_embd) = 768.</b> Every position carries a vector of 768 numbers through the whole model; that's the depth of every slab. These 768 numbers are the "residual stream".<br>Token embedding: 8,192 × 768 = <b>${n(P.tokEmb)}</b> parameters (shared with the output layer by weight tying).`,
    heads: `<b>12 attention heads per block, each 64 numbers wide: 12 × 64 = 768.</b> Each head looks for its own kind of relationship between positions (one might track the subject, another the previous word). Their outputs are joined back into 768 numbers and projected.<br>Attention per block: ${n(P.qkv)} (Q, K, V) + ${n(P.proj)} (projection) = <b>${n(P.attn)}</b>.`,
    blocks: `<b>13 blocks (n_layer).</b> Same shape, different learned numbers. Each block: LayerNorm → attention → add, then LayerNorm → feed-forward → add.<br>One block: <b>${n(P.block)}</b> parameters. All 13: <b>${n(13 * P.block)}</b>, which is ${((13 * P.block) / P.total * 100).toFixed(0)}% of the model.`,
    ff: `<b>Feed-forward: each position on its own goes 768 → 3,072 (4× wider) → GELU → back to 768.</b> The wide middle gives every token room to "think" about what attention gathered.<br>Per block: <b>${n(P.ff)}</b>. All 13: <b>${n(13 * P.ff)}</b>, the biggest share of the model.`,
    residual: `<b>Residual stream (the green pipe).</b> Blocks don't replace the 768 numbers, they <i>add</i> to them: <code>x = x + attn(ln1(x))</code>, then <code>x = x + ffwd(ln2(x))</code>. This highway lets the training signal (the gradient) flow straight down through all 13 blocks.`,
  };
  const blockText = (i) => `<b>Block ${i + 1} of 13, opened.</b> Left to right: LayerNorm 1 (${n(P.ln)}) → 12 heads: Q, K, V (${n(P.qkv)}) → join heads + projection (${n(P.proj)}) → add to the stream → LayerNorm 2 (${n(P.ln)}) → up 768 → 3,072 (${n(P.ffUp)}) → GELU → down 3,072 → 768 (${n(P.ffDown)}) → add.<br>Total: <b>${n(P.block)}</b> parameters. Click the block again to close it.`;
  const STAGES = ["<b>Input.</b> 256 token IDs, numbers between 0 and 8,191. Shape (B, T) = (64, 256).",
    "<b>Embedding.</b> Each ID looks up its 768-number vector, and the position vector is added. Shape (64, 256, 768)."]
    .concat(Array.from({ length: 13 }, (_, i) => `<b>Block ${i + 1} of 13.</b> Attention lets each position gather information from earlier positions; the feed-forward then works on each position alone. Both results are added to the stream. Shape in and out: (64, 256, 768).`))
    .concat(["<b>Output.</b> Final LayerNorm, then the output layer gives 8,192 scores per position. Softmax turns the last position's scores into probabilities, and the next token is picked."]);
  const setInfo = () => {
    info.innerHTML = run ? STAGES.at(run.stage) : mode === "block" && open >= 0 ? blockText(open) : TEXT[mode] || TEXT.overview;
    document.querySelectorAll(".m3d-mode").forEach((b) => (b.className = "btn m3d-mode" + (b.dataset.m === mode ? "" : " ghost")));
  };

  // ---------- controls ----------
  function setMode(m) {
    run = null; mode = m;
    if (m === "heads" || m === "ff") open = open >= 0 ? open : 0;
    if (m === "overview" || m === "context" || m === "width" || m === "residual" || m === "blocks") open = -1;
    document.getElementById("m3d-open").value = open;
    setInfo();
  }
  document.querySelectorAll(".m3d-mode").forEach((b) => (b.onclick = () => setMode(b.dataset.m)));
  document.getElementById("m3d-open").onchange = (ev) => { run = null; open = +ev.target.value; mode = open >= 0 ? "block" : "overview"; setInfo(); };
  document.getElementById("m3d-zoom").oninput = (ev) => (zoom = +ev.target.value);
  document.getElementById("m3d-reset").onclick = () => { yaw = -0.45; pitch = 0.25; zoom = 1; autoT = 0; document.getElementById("m3d-zoom").value = 1; auto = true; setMode("overview"); };
  document.getElementById("m3d-run").onclick = () => { open = -1; mode = "overview"; document.getElementById("m3d-open").value = -1; run = { t0: performance.now(), stage: 0 }; setInfo(); };

  // drag to rotate, click to open a block
  let drag = null;
  cv.addEventListener("pointerdown", (ev) => { drag = { x: ev.clientX, y: ev.clientY, yaw, pitch, moved: false }; cv.setPointerCapture(ev.pointerId); cv.style.cursor = "grabbing"; });
  cv.addEventListener("pointermove", (ev) => {
    if (!drag) return;
    const dx = ev.clientX - drag.x, dy = ev.clientY - drag.y;
    if (Math.abs(dx) + Math.abs(dy) > 4) { drag.moved = true; auto = false; }
    yaw = drag.yaw + dx * 0.008; pitch = Math.max(-0.2, Math.min(1.3, drag.pitch + dy * 0.006));
  });
  cv.addEventListener("pointerup", (ev) => {
    cv.style.cursor = "grab";
    if (drag && !drag.moved) {
      const r = cv.getBoundingClientRect(), px = ev.clientX - r.left, py = ev.clientY - r.top;
      for (let i = hits.length - 1; i >= 0; i--) {
        if (inside(px, py, hits.at(i).pts)) {
          const tag = hits.at(i).tag;
          if (tag.startsWith("block:")) { const k = +tag.slice(6); run = null; open = open === k ? -1 : k; mode = open >= 0 ? "block" : "overview"; document.getElementById("m3d-open").value = open; setInfo(); }
          else if (tag === "tokens") setMode("context");
          else if (tag === "embed") setMode("width");
          else if (tag === "pipe") setMode("residual");
          break;
        }
      }
    }
    drag = null;
  });
  function inside(x, y, pts) {
    let ok = false;
    for (let i = 0, j = pts.length - 1; i < pts.length; j = i++) {
      const [xi, yi] = pts.at(i), [xj, yj] = pts.at(j);
      if (yi > y !== yj > y && x < ((xj - xi) * (y - yi)) / (yj - yi) + xi) ok = !ok;
    }
    return ok;
  }

  // ---------- size + animation loop (only while visible) ----------
  function resize() {
    const dpr = window.devicePixelRatio || 1;
    W = cv.clientWidth; H = Math.round(W * (W < 520 ? 0.85 : 0.6));
    cv.style.height = H + "px"; cv.width = W * dpr; cv.height = H * dpr;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
  }
  window.addEventListener("resize", resize);
  resize();
  let visible = false;
  new IntersectionObserver((en) => { visible = en[0].isIntersecting; }).observe(cv);
  let last = performance.now();
  function frame(now) {
    const dt = Math.min(0.1, (now - last) / 1000);   // seconds since the last frame, so speed doesn't depend on frame rate
    last = now;
    if (visible) {
      const target = open >= 0 ? 1 : 0;
      e += (target - e) * (1 - Math.exp(-dt / 0.15));
      if (Math.abs(target - e) < 0.005) e = target;
      if (auto && !drag) { autoT += dt; yaw = -0.45 + 0.3 * Math.sin(autoT * 0.5); }   // gentle sway, input stays on the left
      if (run) {
        const st = Math.floor((now - run.t0) / 650);
        if (st > 15) { run = null; setInfo(); }
        else if (st !== run.stage) { run.stage = st; setInfo(); }
      }
      draw();
    }
    requestAnimationFrame(frame);
  }
  setInfo();
  requestAnimationFrame(frame);
})();
