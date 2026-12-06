// Live demo: follow one real sentence through my model, stage by stage.
// All numbers come from window.TRACE (recorded from out/general/ckpt.pt by running the model on CPU).
(function () {
  const root = document.getElementById("td");
  if (!root || !window.TRACE) return;
  const $ = (id) => document.getElementById(id);
  const show = (p) => p.replace(/ /g, "␣");                    // make the leading space of a token visible
  const pct = (v) => (v * 100 < 1 ? (v * 100).toFixed(1) : Math.round(v * 100)) + "%";
  const HEADS = ["#7a4fb5", "#2f6db5", "#2a9d8f", "#4d9a3c", "#c9a227", "#d9622b", "#c2410c", "#b5306b", "#8b5cf6", "#0e7490", "#65a30d", "#a16207"];
  const NAMES = ["Window", "Tokens", "Embedding"].concat(Array.from({ length: 13 }, (_, i) => String(i + 1))).concat(["Output"]);
  const LAST = NAMES.length - 1;   // 16
  let S = TRACE[0], stage = 0, head = -1, timer = null;

  // the rail at the top: a tiny flat version of the model, click any stop
  $("td-rail").innerHTML = NAMES.map((n, i) => `<button class="td-stop${i >= 3 && i < LAST ? " blk" : ""}" data-i="${i}" title="${i >= 3 && i < LAST ? "Block " + n : n}">${n}</button>`).join("");
  $("td-rail").onclick = (ev) => { const b = ev.target.closest(".td-stop"); if (b) { stop(); go(+b.dataset.i); } };

  // the first block where the final answer becomes the top guess and stays there
  const firstRight = () => {
    const ans = S.top5[0][0];
    let k = S.layers.length;
    for (let i = S.layers.length - 1; i >= 0 && S.layers[i].lens[0][0] === ans; i--) k = i;
    return k;   // 0-based block index
  };

  function chips(hi) {
    return `<div class="td-chips">${S.pieces.map((p, i) => `<span class="td-chip${i === hi ? " on" : ""}"><b>${show(p)}</b><small>pos ${i}</small></span>`).join("")}</div>`;
  }
  function bars(list, color, fmt = pct) {
    const max = Math.max(...list.map((q) => q[1]));
    return list.map(([w, v]) => `<div class="td-bar"><span class="td-w">${show(w)}</span><span class="td-track"><span style="width:${(v / max) * 100}%;background:${color}"></span></span><span class="td-v">${fmt(v)}</span></div>`).join("");
  }
  function nums(arr, color) {
    return `<div class="td-nums">${arr.map((v) => `<span style="background:${v >= 0 ? color : "#c2410c"};opacity:${0.35 + Math.min(0.65, Math.abs(v) * 6)}">${v.toFixed(3)}</span>`).join("")}<span class="td-more">… 760 more</span></div>`;
  }

  // attention: arcs from the last token back to every token it can see
  function arcs(weights, color) {
    const T = weights.length, Wd = 640, step = Wd / T, y = 150;
    const xs = weights.map((_, i) => step * i + step / 2);
    let svg = `<svg viewBox="0 0 ${Wd} 200" width="100%" style="max-width:${Wd}px;display:block">`;
    weights.forEach((w, i) => {
      if (i === T - 1) return;
      const x0 = xs[T - 1], x1 = xs[i], h = Math.min(150, 26 + (x0 - x1) * 0.28);
      svg += `<path d="M${x0},${y - 14} C${x0},${y - 14 - h} ${x1},${y - 14 - h} ${x1},${y - 14}" fill="none" stroke="${color}" stroke-width="${1 + w * 22}" stroke-opacity="${0.25 + w * 0.75}" stroke-linecap="round"/>`;
      if (w >= 0.03) svg += `<text x="${(x0 + x1) / 2}" y="${y - 14 - h * 0.75 - 4}" text-anchor="middle" font-size="12" font-weight="600" fill="#1f2a24">${pct(w)}</text>`;
    });
    weights.forEach((w, i) => {
      const last = i === T - 1;
      svg += `<rect x="${xs[i] - step / 2 + 4}" y="${y - 12}" width="${step - 8}" height="30" rx="8" fill="${last ? "#e08a3c" : "#fffdf8"}" stroke="${last ? "#c2410c" : "#d9d0bf"}"/>`;
      svg += `<text x="${xs[i]}" y="${y + 8}" text-anchor="middle" font-size="13" font-family="Consolas,monospace" fill="${last ? "#fff" : "#1f2a24"}">${show(S.pieces[i])}</text>`;
      if (last) svg += `<text x="${xs[i]}" y="${y + 38}" text-anchor="middle" font-size="11.5" fill="#7a6f5c">itself: ${pct(w)}</text>`;
    });
    return svg + "</svg>";
  }

  function render() {
    const T = S.ids.length, lastP = S.pieces[T - 1];
    document.querySelectorAll(".td-stop").forEach((b) => b.classList.toggle("on", +b.dataset.i === stage));
    document.querySelectorAll(".td-stop").forEach((b) => b.classList.toggle("done", +b.dataset.i < stage));
    $("td-head-wrap").style.display = stage >= 3 && stage < LAST ? "" : "none";
    let h = "";
    if (stage === 0) {
      h = `<p><b>Step 1: the 256-slot window.</b> My model always reads a window of up to <b>256 tokens</b> (block_size). This sentence fills only <b>${T}</b> of them. In training, all 256 slots were full of text.</p>
        <div class="td-grid">${Array.from({ length: 256 }, (_, i) => `<span class="${i < T ? "on" : ""}" title="position ${i}">${i < T ? show(S.pieces[i]) : ""}</span>`).join("")}</div>
        <p class="td-note">Each slot sees only the slots to its <b>left</b> (the causal mask). The model makes a guess at <b>every</b> slot, but for writing the next word, only the <b>last</b> slot (<code>${show(lastP)}</code>, position ${T - 1}) matters. So from here on, we follow that one.</p>`;
    } else if (stage === 1) {
      h = `<p><b>Step 2: text → token IDs.</b> The tokenizer cuts the text into pieces from my 8,192-token vocabulary. Each piece becomes a number. ␣ marks a space; it's part of the token.</p>
        <div class="td-chips">${S.pieces.map((p, i) => `<span class="td-chip${i === T - 1 ? " on" : ""}"><b>${show(p)}</b><small>ID ${S.ids[i]}</small></span>`).join("")}</div>
        <p class="td-note">The model never sees letters, only these ${T} numbers. Shape: (B, T) = (1, ${T}).${S.pieces.length > S.prompt.split(" ").length ? " Rare words get split into smaller pieces." : ""}</p>`;
    } else if (stage === 2) {
      const sum = S.emb.map((v, i) => +(v + S.pos[i]).toFixed(3));
      h = `<p><b>Step 3: embedding.</b> Each ID picks its row of <b>768 numbers</b> from the token table, and the row for its position is added. Here are the first 8 numbers for <code>${show(lastP)}</code>:</p>
        <div class="td-emb"><span>token "${show(lastP)}"</span>${nums(S.emb, "#2f6db5")}<span>+ position ${T - 1}</span>${nums(S.pos, "#2a9d8f")}<span>= input vector</span>${nums(sum, "#1f4d3a")}</div>
        <p class="td-note">If the model had to guess right now, with no blocks yet: <b>${show(S.embLens[0][0])}</b> (${pct(S.embLens[0][1])}). It just repeats the same word, because the output layer shares its weights with the embedding (weight tying). The 13 blocks have to do all the thinking.</p>`;
    } else if (stage < LAST) {
      const i = stage - 3, L = S.layers[i], w = head < 0 ? L.attnMean : L.heads[head];
      const col = head < 0 ? "#7a4fb5" : HEADS[head];
      let top = 1;   // the strongest token, not counting the first one (the "sink") and itself
      for (let k = 2; k < T - 1; k++) if (w[k] > w[top]) top = k;
      const fr = firstRight(), ans = S.top5[0][0];
      const phase = i === fr ? `<span class="td-flag">⭐ The final answer <b>${show(ans)}</b> first becomes the top guess here, in block ${i + 1}.</span>`
        : i < fr ? (i < 4 ? "Early blocks: the guesses are common little words. The model is still working out the grammar." : "Middle blocks: the guess is still changing as more meaning is gathered.")
        : "Later blocks: the answer is settled; these blocks mostly sharpen or soften the confidence.";
      h = `<p><b>Block ${i + 1} of 13.</b> ${phase}</p>
        <div class="td-two">
          <div><div class="td-sub">① Attention: where <code>${show(lastP)}</code> looks (${head < 0 ? "average of 12 heads" : "head " + (head + 1)})</div>${arcs(w, col)}
            <p class="td-note">${w[top] < 0.05 ? `Here it puts almost everything (${pct(w[0])}) on the first token: this head has nothing useful to do for this word.` : `Apart from the first token, it looks most at <b>${show(S.pieces[top])}</b> (${pct(w[top])}).`}${head < 0 && w[0] > 0.3 && w[top] >= 0.05 ? ` The big share on <code>${show(S.pieces[0])}</code> is normal: heads with nothing useful to find "park" on the first token (an <i>attention sink</i>). Pick a single head to see sharper patterns.` : ""}</p></div>
          <div><div class="td-sub">② If the model stopped after this block, its guess would be:</div>${bars(L.lens, "#d9622b")}
            <div class="td-sub" style="margin-top:14px">③ How much each part adds to the stream (length of the vector)</div>
            ${bars([["attention", L.attnAdd], ["feed-forward", L.ffAdd]], "#2a9d8f", (v) => v.toFixed(1))}
            <p class="td-note">The 768 numbers now have length <b>${L.norm}</b> (after block 1 it was ${S.layers[0].norm}). Every block <i>adds</i> to the stream; it never replaces it.</p></div>
        </div>`;
    } else {
      h = `<p><b>Output.</b> After block 13: the final LayerNorm, then the output layer gives <b>8,192 scores</b>, one per token. Softmax turns them into probabilities. The top 5:</p>
        ${bars(S.top5, "#1f4d3a")}
        <p class="td-sentence">${S.prompt}<span class="td-next">${S.top5[0][0]}</span></p>
        <p class="td-note">The model doesn't always take the top one: sample.py <i>samples</i> from these probabilities, so <b>${show(S.top5[0][0])}</b> is the most likely pick (about ${pct(S.top5[0][1])} of the time at temperature 1), but the others can win too. Then the new token is added to the window, and the whole trip runs again for the next word.</p>`;
    }
    $("td-stage").innerHTML = h;
    $("td-prev").disabled = stage === 0;
    $("td-next").disabled = stage === LAST;
  }
  function go(i) { stage = Math.max(0, Math.min(LAST, i)); render(); }
  function stop() { clearInterval(timer); timer = null; $("td-play").textContent = "▶ Play"; }
  $("td-play").onclick = () => {
    if (timer) return stop();
    if (stage === LAST) go(0);
    $("td-play").textContent = "❚❚ Pause";
    timer = setInterval(() => { if (stage >= LAST) stop(); else go(stage + 1); }, stage < 3 ? 2600 : 2200);
  };
  $("td-prev").onclick = () => { stop(); go(stage - 1); };
  $("td-next").onclick = () => { stop(); go(stage + 1); };
  $("td-head").innerHTML = `<option value="-1">average of 12</option>` + HEADS.map((_, k) => `<option value="${k}">head ${k + 1}</option>`).join("");
  $("td-head").onchange = (ev) => { head = +ev.target.value; render(); };
  $("td-pick").innerHTML = TRACE.map((t, k) => `<button class="btn${k ? " ghost" : ""}" data-k="${k}">"${t.prompt} …"</button>`).join("");
  $("td-pick").onclick = (ev) => {
    const b = ev.target.closest("button"); if (!b) return;
    S = TRACE[+b.dataset.k];
    $("td-pick").querySelectorAll("button").forEach((x) => (x.className = "btn" + (x === b ? "" : " ghost")));
    stop(); go(0);
  };
  render();
})();
