// "Video" of one full training step on a tiny network: 2 inputs -> 2 hidden (ReLU) -> 1 output.
// Every number is computed here, so changing the inputs, target or learning rate keeps it all correct.
(function () {
  const svg = document.getElementById("nv");
  if (!svg) return;
  const $ = (id) => document.getElementById(id);
  const START = { w11: 0.5, w12: -0.3, b1: 0.1, w21: -0.4, w22: 0.6, b2: 0, v1: 0.7, v2: 0.5, c: 0.1 };
  let p = { ...START }, stage = 0, timer = null, hist = [];
  const f = (v) => { const s = v !== 0 && Math.abs(v) < 0.0005 ? Number(v.toPrecision(2)).toFixed(-Math.floor(Math.log10(Math.abs(v))) + 1) : String(+v.toFixed(4)); return s.startsWith("-") ? "−" + s.slice(1) : s; };
  const k = (v) => (v < 0 ? "(" + f(v) + ")" : f(v));   // wrap negatives in brackets inside a sum
  const relu = (z) => Math.max(0, z);

  // the whole training step, forward + backward + update
  function compute() {
    const x1 = +$("nv-x1").value, x2 = +$("nv-x2").value, t = +$("nv-t").value, lr = +$("nv-lr").value;
    const z1 = p.w11 * x1 + p.w12 * x2 + p.b1, z2 = p.w21 * x1 + p.w22 * x2 + p.b2;
    const a1 = relu(z1), a2 = relu(z2);
    const y = p.v1 * a1 + p.v2 * a2 + p.c, L = (y - t) ** 2;
    const dy = 2 * (y - t);                                       // ∂L/∂y
    const g = { v1: dy * a1, v2: dy * a2, c: dy };               // output layer
    const da1 = dy * p.v1, da2 = dy * p.v2;                       // blame passed back to the hidden neurons
    const dz1 = z1 > 0 ? da1 : 0, dz2 = z2 > 0 ? da2 : 0;         // ReLU: slope 1 if on, 0 if off
    Object.assign(g, { w11: dz1 * x1, w12: dz1 * x2, b1: dz1, w21: dz2 * x1, w22: dz2 * x2, b2: dz2 });
    const np = {}; for (const key in p) np[key] = p[key] - lr * g[key];
    const nz1 = np.w11 * x1 + np.w12 * x2 + np.b1, nz2 = np.w21 * x1 + np.w22 * x2 + np.b2;
    const ny = np.v1 * relu(nz1) + np.v2 * relu(nz2) + np.c, nL = (ny - t) ** 2;
    return { x1, x2, t, lr, z1, z2, a1, a2, y, L, dy, g, da1, da2, dz1, dz2, np, nz1, nz2, ny, nL };
  }

  // ---------- drawing ----------
  const N = { x1: [70, 90], x2: [70, 250], h1: [320, 90], h2: [320, 250], o: [560, 170] };
  const E = [["x1", "h1", "w11"], ["x2", "h1", "w12"], ["x1", "h2", "w21"], ["x2", "h2", "w22"], ["h1", "o", "v1"], ["h2", "o", "v2"]];
  const NAMES = ["The network", "Inputs", "Neuron 1", "Neuron 2", "ReLU", "Output", "Loss",
    "∂L/∂y", "Output grads", "Blame back", "Through ReLU", "First-layer grads", "Update", "Forward again"];
  const LAST = NAMES.length - 1;

  function draw(r) {
    const s = stage;
    const fwd = { 2: ["w11", "w12"], 3: ["w21", "w22"], 5: ["v1", "v2"], 13: ["w11", "w12", "w21", "w22", "v1", "v2"] }[s] || [];
    const bwd = { 8: ["v1", "v2"], 9: ["v1", "v2"], 11: ["w11", "w12", "w21", "w22"] }[s] || [];
    const P = s === 13 ? r.np : p;
    let h = `<defs><marker id="nv-ar" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" orient="auto"><path d="M0,0 L10,5 L0,10 z" fill="#c2410c"/></marker></defs>`;
    E.forEach(([a, b, w]) => {
      const [x0, y0] = N[a], [x1, y1] = N[b];
      const on = fwd.includes(w), back = bwd.includes(w);
      const col = back ? "#c2410c" : on ? "#2d6a4f" : "#cfc6b4";
      h += `<line x1="${x0}" y1="${y0}" x2="${x1}" y2="${y1}" stroke="${col}" stroke-width="${on || back ? 4 : 2}" ${on || back ? `class="flowline" style="${back ? "animation-direction:reverse" : ""}"` : ""}/>`;
      const tt = b === "o" ? 0.45 : 0.28, lx = x0 + (x1 - x0) * tt, ly = y0 + (y1 - y0) * tt;
      const upd = s === 12 && Math.abs(r.g[w]) > 1e-12;
      const txt = upd ? `${w} = ${f(p[w])} → ${f(r.np[w])}` : `${w} = ${f(P[w])}`;
      h += label(lx, ly - 8, txt, upd ? "#c2410c" : "#1f2a24", upd);
      if (s >= gradStage(w) && s <= 12) h += label(lx, ly + 12, `grad ${f(r.g[w])}`, "#c2410c", false, 11.5);
    });
    // nodes
    const node = (id, val, sub, state) => {
      const [x, y] = N[id];
      const fill = state === "off" ? "#e7e2d6" : state === "hot" ? "#e08a3c" : state === "on" ? "#2d6a4f" : state === "back" ? "#fbe3d3" : "#fffdf8";
      const tc = state === "hot" || state === "on" ? "#fff" : "#1f2a24";
      let o = `<circle cx="${x}" cy="${y}" r="34" fill="${fill}" stroke="${state === "back" ? "#c2410c" : "#1f4d3a"}" stroke-width="2"/>`;
      o += `<text x="${x}" y="${y + 6}" text-anchor="middle" font-size="17" font-weight="700" font-family="Consolas,monospace" fill="${tc}">${val}</text>`;
      if (sub) o += `<text x="${x}" y="${y + 54}" text-anchor="middle" font-size="12.5" fill="#5a5245">${sub}</text>`;
      return o;
    };
    const xs = s >= 1 ? [f(r.x1), f(r.x2)] : ["x₁", "x₂"];
    h += node("x1", xs[0], "input 1", s === 1 ? "hot" : s >= 1 ? "on" : "");
    h += node("x2", xs[1], "input 2", s === 1 ? "hot" : s >= 1 ? "on" : "");
    const hid = (i) => {
      const z = s === 13 ? (i === 1 ? r.nz1 : r.nz2) : i === 1 ? r.z1 : r.z2, myStage = i === 1 ? 2 : 3;
      if (s < myStage) return node("h" + i, "h" + "₁₂"[i - 1], `b${i} = ${f(P["b" + i])}`, "");
      const showA = s >= 4, off = showA && z <= 0;
      const val = showA ? f(relu(z)) : f(z);
      const st = s === myStage || (s === 4) ? (off ? "off" : "hot") : (s >= 9 && s <= 11) ? (off ? "off" : "back") : off ? "off" : "on";
      return node("h" + i, val, (off ? "ReLU: off" : showA ? "after ReLU" : "z (before ReLU)") + ` · b${i} = ${f(P["b" + i])}`, st);
    };
    h += hid(1) + hid(2);
    const yv = s === 13 ? r.ny : r.y;
    h += node("o", s >= 5 ? f(yv) : "y", `output · c = ${f(P.c)}`, s === 5 || s === 13 ? "hot" : s >= 7 && s <= 8 ? "back" : s >= 5 ? "on" : "");
    // target + loss box
    if (s >= 6) {
      const L = s === 13 ? r.nL : r.L;
      h += `<rect x="620" y="120" width="96" height="100" rx="12" fill="${s === 6 || s === 13 ? "#fdecc8" : "#fffdf8"}" stroke="#c9a227" stroke-width="2"/>`;
      h += `<text x="668" y="146" text-anchor="middle" font-size="12.5" fill="#5a5245">target ${f(r.t)}</text>`;
      h += `<text x="668" y="176" text-anchor="middle" font-size="18" font-weight="700" font-family="Consolas,monospace" fill="#1f2a24">${f(L)}</text>`;
      h += `<text x="668" y="204" text-anchor="middle" font-size="12.5" fill="#5a5245">loss</text>`;
      h += `<line x1="594" y1="170" x2="620" y2="170" stroke="#c9a227" stroke-width="2"/>`;
    }
    if (s === 7) h += `<line x1="620" y1="240" x2="580" y2="214" stroke="#c2410c" stroke-width="3" marker-end="url(#nv-ar)"/><text x="640" y="258" text-anchor="middle" font-size="13" font-weight="700" fill="#c2410c">∂L/∂y = ${f(r.dy)}</text>`;
    if (s === 0) h += `<text x="360" y="330" text-anchor="middle" font-size="13" fill="#5a5245">6 weights on the lines + 3 biases (b1, b2, c) = 9 knobs</text>`;
    svg.innerHTML = h;
  }
  const gradStage = (w) => (w[0] === "v" ? 8 : 11);
  function label(x, y, t, col, bold, size = 12.5) {
    return `<text x="${x}" y="${y}" text-anchor="middle" font-size="${size}" font-weight="${bold ? 700 : 600}" font-family="Consolas,monospace" stroke="#fbf8f1" stroke-width="4" paint-order="stroke" fill="${col}">${t}</text>`;
  }

  // ---------- the explanation for each step, with the real numbers ----------
  function say(r) {
    const P = p, g = r.g;
    const T = [
      `<b>Meet the network.</b> 2 inputs → 2 hidden neurons (ReLU) → 1 output. It has 9 knobs: 6 weights on the lines and 3 biases. We want the output to be <b>${f(r.t)}</b>. One training step = forward pass → loss → backward pass → update. Press play.`,
      `<b>Forward pass, step 1: the inputs.</b> x₁ = ${f(r.x1)}, x₂ = ${f(r.x2)}. (In my GPT, these would be the 768 numbers of a token.)`,
      `<b>Neuron 1</b> multiplies each input by its weight, adds them up, and adds its bias:<div class="nv-calc">z₁ = w11·x₁ + w12·x₂ + b1<br>= ${k(P.w11)}×${k(r.x1)} + ${k(P.w12)}×${k(r.x2)} + ${k(P.b1)} = <b>${f(r.z1)}</b></div>`,
      `<b>Neuron 2</b> does the same with its own weights:<div class="nv-calc">z₂ = ${k(P.w21)}×${k(r.x1)} + ${k(P.w22)}×${k(r.x2)} + ${k(P.b2)} = <b>${f(r.z2)}</b></div>`,
      `<b>ReLU</b> keeps positive numbers and turns negative ones into 0:<div class="nv-calc">a₁ = ReLU(${f(r.z1)}) = <b>${f(r.a1)}</b><br>a₂ = ReLU(${f(r.z2)}) = <b>${f(r.a2)}</b></div>${r.z1 <= 0 || r.z2 <= 0 ? "A neuron that outputs 0 is \"off\" for this input. Remember this: it will matter in the backward pass." : ""}`,
      `<b>Output neuron</b>: weighted sum of the hidden values plus its bias:<div class="nv-calc">y = v1·a₁ + v2·a₂ + c<br>= ${k(P.v1)}×${k(r.a1)} + ${k(P.v2)}×${k(r.a2)} + ${k(P.c)} = <b>${f(r.y)}</b></div>`,
      `<b>Loss: how wrong?</b> We wanted ${f(r.t)} and got ${f(r.y)}. Squared error:<div class="nv-calc">L = (y − target)² = (${f(r.y)} − ${f(r.t)})² = <b>${f(r.L)}</b></div>Now the backward pass works out how each of the 9 knobs should change to make this smaller.`,
      `<b>Backward pass starts at the loss.</b> If y moved a little, how much would L move?<div class="nv-calc">∂L/∂y = 2(y − target) = 2 × (${f(r.y)} − ${f(r.t)}) = <b>${f(r.dy)}</b></div>${r.dy < 0 ? "Negative: making y bigger would lower the loss (y is too small)." : "Positive: making y smaller would lower the loss (y is too big)."}`,
      `<b>Gradients of the output weights</b> (chain rule: ∂L/∂y × what the weight was multiplied by):<div class="nv-calc">∂L/∂v1 = ${k(r.dy)} × a₁ ${k(r.a1)} = <b>${f(g.v1)}</b><br>∂L/∂v2 = ${k(r.dy)} × a₂ ${k(r.a2)} = <b>${f(g.v2)}</b><br>∂L/∂c &nbsp;= ${k(r.dy)} × 1 = <b>${f(g.c)}</b></div>${r.a2 === 0 || r.a1 === 0 ? "A weight whose input was 0 gets gradient 0: it didn't affect the output, so it isn't to blame." : ""}`,
      `<b>Pass the blame back</b> to each hidden neuron, through the weight that connects it to the output:<div class="nv-calc">∂L/∂a₁ = ${k(r.dy)} × v1 ${k(P.v1)} = <b>${f(r.da1)}</b><br>∂L/∂a₂ = ${k(r.dy)} × v2 ${k(P.v2)} = <b>${f(r.da2)}</b></div>`,
      `<b>Through ReLU.</b> ReLU's slope is 1 where the neuron was on, and 0 where it was off:<div class="nv-calc">∂L/∂z₁ = ${k(r.da1)} × ${r.z1 > 0 ? 1 : 0} = <b>${f(r.dz1)}</b><br>∂L/∂z₂ = ${k(r.da2)} × ${r.z2 > 0 ? 1 : 0} = <b>${f(r.dz2)}</b></div>${r.z2 <= 0 || r.z1 <= 0 ? "The \"off\" neuron gets no blame, so its weights won't change this step." : ""}`,
      `<b>Gradients of the first-layer weights</b>: blame of the neuron × the input on that line:<div class="nv-calc">∂L/∂w11 = ${k(r.dz1)} × ${k(r.x1)} = <b>${f(g.w11)}</b><br>∂L/∂w12 = ${k(r.dz1)} × ${k(r.x2)} = <b>${f(g.w12)}</b><br>∂L/∂b1 = <b>${f(g.b1)}</b><br>∂L/∂w21 = ${k(r.dz2)} × ${k(r.x1)} = <b>${f(g.w21)}</b><br>∂L/∂w22 = ${k(r.dz2)} × ${k(r.x2)} = <b>${f(g.w22)}</b><br>∂L/∂b2 = <b>${f(g.b2)}</b></div>All 9 gradients are ready. This is what <code>loss.backward()</code> does, for 98.6 M knobs.`,
      `<b>Update (gradient descent)</b>, with learning rate ${f(r.lr)}: new = old − lr × gradient.<div class="nv-calc">${["w11", "w12", "b1", "v1", "c", "w21", "w22", "b2", "v2"].map((w) => `${w}: ${k(P[w])} − ${f(r.lr)}×${k(g[w])} = <b>${f(r.np[w])}</b>`).join("<br>")}</div>This is <code>optimizer.step()</code>.`,
      `<b>Forward pass again with the new knobs.</b><div class="nv-calc">new y = <b>${f(r.ny)}</b> (target ${f(r.t)})<br>loss: ${f(r.L)} → <b>${f(r.nL)}</b></div>${r.nL < r.L ? `The loss went down by ${((1 - r.nL / r.L) * 100).toFixed(1)}% in one step.` : "The loss went <i>up</i>: the learning rate is too big, so the step jumped over the bottom. Try a smaller one."} Real training repeats this step thousands of times (my GPT: 122,000 steps).`,
    ];
    return T[stage];
  }

  // the same step in my real GPT, shown next to the toy numbers
  const MINE = [
    "98,610,176 knobs instead of 9. Same idea, same four steps, just much bigger.",
    "Each token enters as 768 numbers (not 2), and a batch holds 64 × 256 = 16,384 tokens at once.",
    "One neuron in my feed-forward layer adds up 768 inputs × weights (not 2). Each block has 3,072 of these neurons.",
    "All 3,072 neurons of a layer are computed together as one matrix multiplication on the GPU.",
    "My model uses GELU, a smooth version of ReLU: small negatives become small negatives instead of exactly 0, so \"off\" neurons still get a little gradient.",
    "The output layer gives 8,192 scores (one per token in my vocabulary), not 1 number.",
    "My loss is cross-entropy (−log of the probability given to the correct next token), not squared error. A random guess starts at ln(8,192) ≈ 9.01.",
    "Same chain rule, started from the cross-entropy loss. PyTorch's autograd does it all.",
    "Each output weight's gradient = blame × its input, exactly like here, for 6.3 M output weights (shared with the embedding).",
    "The blame flows backwards through all 13 blocks. The residual stream gives it a shortcut so it doesn't fade away.",
    "With GELU the slope is never exactly 0, so no neuron is completely cut off.",
    "loss.backward() computes all 98,610,176 gradients at once.",
    "AdamW, not plain gradient descent: it adapts the step for each knob. Learning rate: up to 0.0006 (pretraining) with warm-up and a cosine schedule.",
    "My GPT repeated this 122,000 times (about 2 B tokens, ~1 epoch).",
  ];

  function render() {
    const r = compute();
    draw(r);
    $("nv-mine").innerHTML = MINE[stage];
    $("nv-say").innerHTML = say(r) + (hist.length ? `<div class="nv-hist">Loss after each step so far: ${hist.map(f).join(" → ")} → <b>${f(r.L)}</b></div>` : "");
    document.querySelectorAll(".nv-stop").forEach((b) => { b.classList.toggle("on", +b.dataset.i === stage); b.classList.toggle("done", +b.dataset.i < stage); });
    $("nv-prev").disabled = stage === 0;
    $("nv-next").disabled = stage === LAST;
    $("nv-again").style.display = stage === LAST ? "" : "none";
  }
  const go = (i) => { stage = Math.max(0, Math.min(LAST, i)); render(); };
  const stop = () => { clearInterval(timer); timer = null; $("nv-play").textContent = "▶ Play"; };

  $("nv-rail").innerHTML = NAMES.map((n, i) => `<button class="nv-stop${i >= 7 && i <= 11 ? " back" : ""}" data-i="${i}">${n}</button>`).join("");
  $("nv-rail").onclick = (ev) => { const b = ev.target.closest(".nv-stop"); if (b) { stop(); go(+b.dataset.i); } };
  $("nv-play").onclick = () => {
    if (timer) return stop();
    if (stage === LAST) go(0);
    $("nv-play").textContent = "❚❚ Pause";
    timer = setInterval(() => (stage >= LAST ? stop() : go(stage + 1)), 3800);
  };
  $("nv-prev").onclick = () => { stop(); go(stage - 1); };
  $("nv-next").onclick = () => { stop(); go(stage + 1); };
  $("nv-again").onclick = () => { const r = compute(); hist.push(r.L); p = r.np; go(1); };
  $("nv-reset").onclick = () => { stop(); p = { ...START }; hist = []; go(0); };
  ["nv-x1", "nv-x2", "nv-t", "nv-lr"].forEach((id) => ($(id).oninput = () => { hist = []; render(); }));
  render();
})();
