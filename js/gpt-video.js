// "Video" of a whole forward pass through a tiny copy of my GPT, every number shown.
// The tiny model uses the same GPTLanguageModel class as my real one (pre-norm, GELU, weight tying),
// just with width 4 instead of 768. Its weights are in window.TINY (trained, then rounded to 2 decimals).
(function () {
  const root = document.getElementById("gv");
  if (!root || !window.TINY) return;
  const $ = (id) => document.getElementById(id);
  const W = TINY.w, VOC = TINY.vocab;
  const REAL = {   // what my real tokenizer does with the same words (checked with out/base_meta.json)
    "the dog drinks": [["the", 1013], [" dog", 2522], [" dr", 1947], ["inks", 2674]],
    "the cat drinks": [["the", 1013], [" cat", 2010], [" dr", 1947], ["inks", 2674]],
    "the dog eats": [["the", 1013], [" dog", 2522], [" e", 301], ["ats", 1433]],
    "the cat eats": [["the", 1013], [" cat", 2010], [" e", 301], ["ats", 1433]],
  };

  // ---------- the maths (same order as model.py) ----------
  const T = (M) => M[0].map((_, j) => M.map((r) => r[j]));
  const lin = (X, Wt, b) => X.map((x) => Wt.map((w, o) => w.reduce((s, wi, i) => s + wi * x[i], 0) + (b ? b[o] : 0)));   // x @ W.T + b, like nn.Linear
  const add = (A, B) => A.map((r, i) => r.map((v, j) => v + B[i][j]));
  const lnRow = (x, g, b) => { const m = x.reduce((s, v) => s + v, 0) / x.length, va = x.reduce((s, v) => s + (v - m) ** 2, 0) / x.length; return { m, va, n: x.map((v) => (v - m) / Math.sqrt(va + 1e-5)), y: x.map((v, i) => ((v - m) / Math.sqrt(va + 1e-5)) * g[i] + b[i]) }; };
  const ln = (X, g, b) => X.map((x) => lnRow(x, g, b).y);
  const erf = (x) => { const s = Math.sign(x), a = Math.abs(x), t = 1 / (1 + 0.3275911 * a); return s * (1 - (((((1.061405429 * t - 1.453152027) * t) + 1.421413741) * t - 0.284496736) * t + 0.254829592) * t * Math.exp(-a * a)); };
  const gelu = (x) => 0.5 * x * (1 + erf(x / Math.SQRT2));
  const softmax = (r) => { const m = Math.max(...r.filter((v) => v > -Infinity)), e = r.map((v) => (v === -Infinity ? 0 : Math.exp(v - m))), s = e.reduce((a, b) => a + b, 0); return e.map((v) => v / s); };

  function forward(ids) {
    const n = ids.length, C = 4, hs = 2;
    const tok = ids.map((i) => W.token_embedding[i]), pos = W.position_embedding.slice(0, n);
    const x0 = add(tok, pos);
    const h1 = ln(x0, W["ln1.w"], W["ln1.b"]);
    const qkv = lin(h1, W["sa.qkv.w"]);
    const Q = qkv.map((r) => r.slice(0, C)), K = qkv.map((r) => r.slice(C, 2 * C)), Vv = qkv.map((r) => r.slice(2 * C));
    const heads = [0, 1].map((hd) => {
      const sl = (M) => M.map((r) => r.slice(hd * hs, hd * hs + hs));
      const q = sl(Q), k = sl(K), v = sl(Vv);
      const raw = q.map((qi) => k.map((kj) => (qi[0] * kj[0] + qi[1] * kj[1]) / Math.sqrt(hs)));
      const masked = raw.map((r, i) => r.map((v2, j) => (j > i ? -Infinity : v2)));
      const att = masked.map(softmax);
      const out = att.map((a) => [0, 1].map((d) => a.reduce((s, w, j) => s + w * v[j][d], 0)));
      return { q, k, v, raw, masked, att, out };
    });
    const cat = heads[0].out.map((r, i) => r.concat(heads[1].out[i]));
    const attn = lin(cat, W["sa.proj.w"], W["sa.proj.b"]);
    const x1 = add(x0, attn);
    const h2 = ln(x1, W["ln2.w"], W["ln2.b"]);
    const up = lin(h2, W["ffwd.net.0.w"], W["ffwd.net.0.b"]);
    const act = up.map((r) => r.map(gelu));
    const down = lin(act, W["ffwd.net.2.w"], W["ffwd.net.2.b"]);
    const x2 = add(x1, down);
    const hf = ln(x2, W["ln_f.w"], W["ln_f.b"]);
    const logits = lin(hf, W.token_embedding, W["lm_head.b"]);   // weight tying: the same table, used backwards
    const probs = logits.map(softmax);
    return { ids, tok, pos, x0, h1, Q, K, V: Vv, heads, cat, attn, x1, h2, up, act, down, x2, hf, logits, probs };
  }

  // ---------- drawing helpers ----------
  const f = (v) => (v === -Infinity ? "−∞" : (v < 0 ? "−" : "") + Math.abs(v).toFixed(2));
  const k = (v) => (v < 0 ? "(" + f(v) + ")" : f(v));
  const pc = (v) => (v * 100).toFixed(v < 0.1 ? 1 : 0) + "%";
  const cellBg = (v, scale) => { if (v === -Infinity) return "#3b3b3b"; const a = Math.min(1, Math.abs(v) / scale); return v >= 0 ? `rgba(47,109,181,${0.12 + a * 0.6})` : `rgba(217,98,43,${0.12 + a * 0.6})`; };
  // a matrix as a coloured grid: blue = positive, orange = negative
  function mat(M, o = {}) {
    const scale = o.scale || Math.max(0.5, ...M.flat().filter((v) => v > -Infinity).map(Math.abs));
    let h = `<div class="gv-m">${o.title ? `<div class="gv-mt">${o.title}</div>` : ""}<table>`;
    if (o.cols) h += `<tr><td></td>${o.cols.map((c, j) => `<th class="${o.hiCol === j ? "hc" : ""}" style="${o.colColor ? "color:" + o.colColor(j) : ""}">${c}</th>`).join("")}</tr>`;
    M.forEach((r, i) => {
      h += `<tr>${o.rows ? `<th class="rl${o.hiRow === i ? " hc" : ""}">${o.rows[i]}</th>` : ""}`;
      r.forEach((v, j) => {
        const hi = (o.hiRow === i && o.hiCol === undefined) || (o.hiCol === j && o.hiRow === undefined) || (o.hiRow === i && o.hiCol === j);
        const line = o.hiRow === i && o.hiCol !== undefined && o.hiCol !== j ? false : hi;
        h += `<td class="${line ? "hi" : ""}${o.dimRow !== undefined && o.dimRow !== i ? " dim" : ""}" style="background:${cellBg(v, scale)};${o.colColor ? "border-top:3px solid " + o.colColor(j) : ""}">${o.pct ? pc(v) : f(v)}</td>`;
      });
      h += "</tr>";
    });
    return h + `</table>${o.note ? `<div class="gv-mn">${o.note}</div>` : ""}</div>`;
  }
  const op = (s) => `<div class="gv-op">${s}</div>`;
  const row = (...parts) => `<div class="gv-row">${parts.join("")}</div>`;
  const bars = (vals, labels, color, fmt = pc) => { const mx = Math.max(...vals.map(Math.abs), 1e-9); return `<div class="gv-bars">${vals.map((v, i) => `<div class="gv-bar"><span class="gv-bl">${labels[i]}</span><span class="gv-bt"><span style="width:${(Math.abs(v) / mx) * 100}%;background:${typeof color === "function" ? color(v, i) : color}"></span></span><span class="gv-bv">${fmt(v)}</span></div>`).join("")}</div>`; };
  const HC = (j) => (j < 2 ? "#7a4fb5" : "#2a9d8f");   // head 1 columns purple, head 2 teal

  // ---------- the steps ----------
  let sent = "the dog drinks", R, stage = 0, cyc = 0, cycTimer = null;
  const words = () => sent.split(" ");
  const STEPS = [
    ["The model", "", () => {
      const rows = [["vocabulary (different tokens)", "8", "8,192"], ["width n_embd (numbers per token)", "4", "768"], ["context window block_size", "3", "256"], ["attention heads × head size", "2 × 2", "12 × 64"], ["Transformer blocks n_layer", "1", "13"], ["feed-forward middle (4 × width)", "16", "3,072"], ["parameters", "292", "98,610,176"]];
      return {
        text: `This is a <b>tiny copy of my GPT</b>. It's the same code (<code>GPTLanguageModel</code> from model.py, with GELU and weight tying), just shrunk so every number fits on screen. I trained it for 100 steps on four sentences: <i>${TINY.sentences.join(", ")}</i>. Now we give it <b>"${sent}"</b> and follow every number until it predicts the next word. Notice that "drinks" alone isn't enough: after "dog drinks" comes "water", but after "cat drinks" comes "milk". So the last word has to <b>look back</b> at the animal. That's the job of attention.`,
        vis: `<table class="gv-cmp"><tr><th></th><th>this example</th><th>my GPT</th></tr>${rows.map((r) => `<tr><td>${r[0]}</td><td><b>${r[1]}</b></td><td><b>${r[2]}</b></td></tr>`).join("")}</table>`,
        mine: "Everything below happens in exactly the same order in my real model. The only difference is the size, and that my model repeats the block 13 times.",
      };
    }],
    ["Tokens", "", () => ({
      text: `<b>Step 1: text → token IDs.</b> The model can't read letters. The tokenizer cuts the text into tokens and looks each one up in the vocabulary. Here the vocabulary has only 8 words, so each word is one token:`,
      vis: `<div class="gv-toks">${words().map((w, i) => `<span><b>${w}</b><small>ID ${R.ids[i]} · position ${i}</small></span>`).join("")}</div><div class="gv-mn">vocabulary: ${VOC.map((v, i) => `${i} = ${v}`).join(", ")}</div>`,
      mine: `My real tokenizer (byte-level BPE, 8,192 tokens) turns "${sent}" into <b>${REAL[sent].map((t) => `"${t[0]}" (${t[1]})`).join(", ")}</b>. "${words()[2]}" isn't common enough to be one token, so it's split into two pieces. The input shape is (B, T): 64 sequences × 256 tokens per batch.`,
    })],
    ["Token embedding", "", () => ({
      text: `<b>Step 2: token embedding.</b> Each ID picks its <b>row</b> from the token embedding table. Each row is that word's list of learned numbers (its "meaning"). Here a row has 4 numbers; the highlighted rows are the ones we use.`,
      vis: row(mat(W.token_embedding, { title: "token_embedding (8 × 4)", rows: VOC.map((v, i) => `${i} ${v}`), cols: ["c0", "c1", "c2", "c3"], hiRows: R.ids, hiRow: R.ids[cyc % 3] }), op("→"), mat(R.tok, { title: "our 3 tokens (3 × 4)", rows: words(), hiRow: cyc % 3 })),
      calc: `Row ${R.ids[cyc % 3]} ("${words()[cyc % 3]}") = [${R.tok[cyc % 3].map(f).join(", ")}]. A lookup, no multiplication needed.`,
      mine: "My table is <b>8,192 × 768 = 6,291,456 numbers</b>. Each token becomes 768 numbers. Shape after this step: (64, 256, 768).",
      cycle: 3,
    })],
    ["Position embedding", "", () => ({
      text: `<b>Step 3: add the position.</b> Attention by itself can't tell word order ("dog bites man" = "man bites dog"). So each <b>position</b> also has a learned row of numbers, and it's simply <b>added</b> to the token's row.`,
      vis: row(mat(R.tok, { title: "token rows", rows: words(), hiRow: cyc % 3 }), op("+"), mat(R.pos, { title: "position rows 0–2", rows: ["pos 0", "pos 1", "pos 2"], hiRow: cyc % 3 }), op("="), mat(R.x0, { title: "x: the input (3 × 4)", rows: words(), hiRow: cyc % 3 })),
      calc: `"${words()[cyc % 3]}": [${R.tok[cyc % 3].map(f).join(", ")}] + [${R.pos[cyc % 3].map(f).join(", ")}] = [${R.x0[cyc % 3].map(f).join(", ")}]`,
      mine: "My position table is <b>256 × 768 = 196,608 numbers</b>, one row for each of the 256 slots in the window. <code>x = tok_emb + pos_emb</code> in GPTLanguageModel.forward.",
      cycle: 3,
    })],
    ["LayerNorm 1", "", () => {
      const i = cyc % 3, L = lnRow(R.x0[i], W["ln1.w"], W["ln1.b"]);
      return {
        text: `<b>Step 4: LayerNorm.</b> Before attention, each token's numbers are rescaled so they have average 0 and spread 1, then multiplied by learned γ (weight) and shifted by learned β (bias). This keeps numbers in a steady range so training stays stable. This is "pre-norm": normalise first, then the sub-layer.`,
        vis: row(mat(R.x0, { title: "x", rows: words(), hiRow: i }), op("LayerNorm →"), mat(R.h1, { title: "ln1(x)", rows: words(), hiRow: i })),
        calc: `"${words()[i]}": mean = ${f(L.m)}, variance = ${f(L.va)}<br>normalised = (x − ${f(L.m)}) / √${f(L.va)} = [${L.n.map(f).join(", ")}]<br>× γ [${W["ln1.w"].map(f).join(", ")}] + β [${W["ln1.b"].map(f).join(", ")}] = <b>[${L.y.map(f).join(", ")}]</b>`,
        mine: "Same formula, but over 768 numbers per token. γ and β have 768 numbers each, so 1,536 parameters per LayerNorm.",
        cycle: 3,
      };
    }],
    ["Q, K, V", "", () => {
      const i = Math.floor(cyc / 4) % 3, j = cyc % 4, Wq = T(W["sa.qkv.w"].slice(0, 4));
      return {
        text: `<b>Step 5: Query, Key, Value.</b> Every token makes three new vectors by multiplying with three learned matrices:<br>• <b>Query</b> = "what am I looking for?"<br>• <b>Key</b> = "what do I contain?"<br>• <b>Value</b> = "what will I pass on if someone looks at me?"<br>Each is then split between the <b>2 heads</b> (purple columns = head 1, teal = head 2).`,
        vis: row(mat(R.h1, { title: "ln1(x)", rows: words(), hiRow: i }), op("×"), mat(Wq, { title: "W_query (4 × 4)", hiCol: j, colColor: HC }), op("="), mat(R.Q, { title: "Q", rows: words(), hiRow: i, hiCol: j, colColor: HC }))
          + row(mat(R.K, { title: "K (same idea, W_key)", rows: words(), colColor: HC }), mat(R.V, { title: "V (same idea, W_value)", rows: words(), colColor: HC })),
        calc: `One number by hand: Q["${words()[i]}", ${j}] = row of ln1(x) · column ${j} of W_query<br>= ${R.h1[i].map((v, t) => `${k(v)}×${k(Wq[t][j])}`).join(" + ")} = <b>${f(R.Q[i][j])}</b>`,
        mine: "My <code>qkv = nn.Linear(768, 2304, bias=False)</code> makes Q, K and V in one go: 768 × 2,304 = <b>1,769,472 weights</b> per block. Each of Q, K, V is split into <b>12 heads × 64 numbers</b>.",
        cycle: 12,
      };
    }],
    ["Scores", "", () => {
      const hd = R.heads[0], i = Math.floor(cyc / 3) % 3, j = cyc % 3;
      return {
        text: `<b>Step 6: attention scores (head 1).</b> Each token's <b>query</b> is compared with every token's <b>key</b> using a dot product. Big score = "this is what I was looking for". The result is divided by √(head size) = √2 to keep the numbers from getting too big.`,
        vis: row(mat(hd.q, { title: "Q head 1", rows: words(), cols: ["q0", "q1"], hiRow: i }), op("×"), mat(T(hd.k), { title: "K head 1, flipped (Kᵀ)", cols: words(), hiCol: j }), op("÷ √2 ="), mat(hd.raw, { title: "scores (3 × 3)", rows: words().map((w) => w + " asks"), cols: words(), hiRow: i, hiCol: j })),
        calc: `score("${words()[i]}" → "${words()[j]}") = (${k(hd.q[i][0])}×${k(hd.k[j][0])} + ${k(hd.q[i][1])}×${k(hd.k[j][1])}) ÷ 1.41 = <b>${f(hd.raw[i][j])}</b>`,
        mine: "My heads are 64 numbers wide, so the dot product adds 64 products and divides by √64 = <b>8</b>. Each head makes a <b>256 × 256</b> table of scores (65,536 numbers), and there are 12 heads in each of 13 blocks.",
        cycle: 9,
      };
    }],
    ["Mask", "", () => ({
      text: `<b>Step 7: the causal mask.</b> A word may only look at itself and the words <b>before</b> it, never the future (otherwise, in training, it could just peek at the answer). Every score above the diagonal is set to <b>−∞</b>.`,
      vis: row(mat(R.heads[0].raw, { title: "scores", rows: words().map((w) => w + " asks"), cols: words() }), op("mask →"), mat(R.heads[0].masked, { title: "masked scores", rows: words().map((w) => w + " asks"), cols: words() })),
      calc: `"the" can only see "the". "${words()[1]}" can see "the" and "${words()[1]}". "${words()[2]}" can see all three.`,
      mine: "Same triangle, 256 × 256. In my code it's one argument: <code>F.scaled_dot_product_attention(q, k, v, is_causal=True)</code>.",
    })],
    ["Softmax", "", () => {
      const a1 = R.heads[0].att, a2 = R.heads[1].att, last = words()[2];
      const top = (a) => { let b = 0; a[2].forEach((v, j) => { if (v > a[2][b]) b = j; }); return b; };
      return {
        text: `<b>Step 8: softmax turns scores into attention weights.</b> In each row: e^score, then divide by the row total. Now each row is a set of percentages adding up to 100%: <b>how much each word listens to each other word</b>. −∞ becomes exactly 0%.`,
        vis: row(mat(a1, { title: "head 1 weights", rows: words().map((w) => w + " asks"), cols: words(), pct: true, scale: 1 }), mat(a2, { title: "head 2 weights", rows: words().map((w) => w + " asks"), cols: words(), pct: true, scale: 1 })),
        calc: `Look at the last row, the word we predict from: <b>"${last}"</b> puts <b>${pc(a1[2][1])}</b> of head 1's attention on "${words()[1]}" and ${pc(a2[2][1])} of head 2's.${a1[2][1] > 0.4 || a2[2][1] > 0.4 ? ` It has <b>learned to look back at the animal</b>, exactly what it needs to choose between water and milk.` : ""} (Biggest in head 1: "${words()[top(a1)]}", in head 2: "${words()[top(a2)]}".)`,
        mine: "Each of my 12 heads makes its own 256 × 256 table of weights, and each row adds up to 100%. Different heads learn to look for different things, like the previous word, the subject, or matching brackets.",
      };
    }],
    ["Weighted sum", "", () => {
      const hd = R.heads[0], i = cyc % 3;
      return {
        text: `<b>Step 9: collect the values.</b> Each word's output is a <b>mix of everyone's value vectors</b>, weighted by the attention percentages. A word that gets 70% of the attention contributes 70% of its value. Then the 2 heads' outputs are joined side by side.`,
        vis: row(mat(hd.att, { title: "head 1 weights", rows: words(), cols: words(), pct: true, scale: 1, hiRow: i }), op("×"), mat(hd.v, { title: "V head 1", rows: words(), cols: ["v0", "v1"] }), op("="), mat(hd.out, { title: "head 1 out", rows: words(), hiRow: i }))
          + row(mat(R.heads[1].out, { title: "head 2 out", rows: words() }), op("join →"), mat(R.cat, { title: "both heads (3 × 4)", rows: words(), colColor: HC })),
        calc: `head 1 output for "${words()[i]}" = ${hd.att[i].map((a, j) => `${pc(a)} × [${hd.v[j].map(f).join(", ")}]`).join(" + ")} = <b>[${hd.out[i].map(f).join(", ")}]</b>`,
        mine: "My 12 heads each give 64 numbers, and joining them gives 12 × 64 = <b>768</b> numbers per token again: <code>y.transpose(1, 2).view(B, T, C)</code>.",
        cycle: 3,
      };
    }],
    ["Projection", "", () => ({
      text: `<b>Step 10: output projection.</b> One more learned matrix (plus bias) mixes the heads' findings together and brings them back into the shape of the stream. This is the attention block's final answer.`,
      vis: row(mat(R.cat, { title: "both heads", rows: words(), colColor: HC }), op("× W_proj + b ="), mat(R.attn, { title: "attention output", rows: words() })),
      calc: `bias = [${W["sa.proj.b"].map(f).join(", ")}]. For "${words()[2]}": [${R.cat[2].map(f).join(", ")}] → <b>[${R.attn[2].map(f).join(", ")}]</b>`,
      mine: "<code>proj = nn.Linear(768, 768)</code>: 768 × 768 + 768 = <b>590,592</b> parameters per block.",
    })],
    ["Residual 1", "", () => ({
      text: `<b>Step 11: the residual connection.</b> The attention output is <b>added</b> to the original x rather than replacing it. The word keeps what it was and gains what it learned from the others. (This also gives the gradient a straight path back during training.)`,
      vis: row(mat(R.x0, { title: "x (from step 3)", rows: words() }), op("+"), mat(R.attn, { title: "attention output", rows: words() }), op("="), mat(R.x1, { title: "new x", rows: words() })),
      calc: `"${words()[2]}": [${R.x0[2].map(f).join(", ")}] + [${R.attn[2].map(f).join(", ")}] = <b>[${R.x1[2].map(f).join(", ")}]</b>`,
      mine: "In my Block.forward: <code>x = x + self.sa(self.ln1(x))</code>. Exactly this line.",
    })],
    ["LayerNorm 2", "", () => ({
      text: `<b>Step 12: LayerNorm again</b>, with its own γ and β, before the feed-forward network.`,
      vis: row(mat(R.x1, { title: "x", rows: words() }), op("LayerNorm →"), mat(R.h2, { title: "ln2(x)", rows: words() })),
      calc: `γ = [${W["ln2.w"].map(f).join(", ")}], β = [${W["ln2.b"].map(f).join(", ")}]`,
      mine: "ln2: another 1,536 parameters per block.",
    })],
    ["FF up", "", () => {
      const j = cyc % 16, Wu = W["ffwd.net.0.w"];
      return {
        text: `<b>Step 13: feed-forward, part 1 (expand).</b> Attention let the words <b>talk</b>. Now each word <b>thinks on its own</b>: its 4 numbers are multiplied up into <b>16</b> numbers (4× wider), giving it room to work things out. Each of the 16 is one neuron, a weighted sum plus a bias, like in chapter 1.`,
        vis: row(mat(R.h2, { title: "ln2(x) (3 × 4)", rows: words(), hiRow: 2 }), op("× W_up + b →"), mat(R.up, { title: "16 neurons (3 × 16)", rows: words(), hiRow: 2, hiCol: j })),
        calc: `Neuron ${j} for "${words()[2]}" = ${R.h2[2].map((v, t) => `${k(v)}×${k(Wu[j][t])}`).join(" + ")} + bias ${k(W["ffwd.net.0.b"][j])} = <b>${f(R.up[2][j])}</b>`,
        mine: "My feed-forward goes <b>768 → 3,072</b>: 768 × 3,072 + 3,072 = <b>2,362,368</b> parameters. That's 3,072 neurons for every token.",
        cycle: 16,
      };
    }],
    ["GELU", "", () => ({
      text: `<b>Step 14: GELU, the bend.</b> Each of the 16 numbers goes through GELU: positive numbers pass almost unchanged, negative ones are squashed towards 0 (but not exactly 0, unlike ReLU). Without this bend, the whole network would collapse into one straight-line function (chapter 1).`,
      vis: `<div class="gv-two"><div><div class="gv-mt">before GELU ("${words()[2]}")</div>${bars(R.up[2], R.up[2].map((_, i) => "n" + i), (v) => (v >= 0 ? "#2f6db5" : "#d9622b"), f)}</div><div><div class="gv-mt">after GELU</div>${bars(R.act[2], R.act[2].map((_, i) => "n" + i), (v) => (v >= 0 ? "#2f6db5" : "#d9622b"), f)}</div></div>`,
      calc: `e.g. GELU(${f(R.up[2][0])}) = ${f(R.act[2][0])}, GELU(${f(R.up[2][1])}) = ${f(R.act[2][1])}. Formula: GELU(x) = x · Φ(x), where Φ is the chance a standard normal value is below x.`,
      mine: "Same <code>nn.GELU()</code>, applied to 3,072 numbers per token.",
    })],
    ["FF down", "", () => ({
      text: `<b>Step 15: feed-forward, part 2 (shrink).</b> The 16 numbers are multiplied back down to 4, so the result fits the stream again.`,
      vis: row(mat(R.act, { title: "after GELU (3 × 16)", rows: words() }), op("× W_down + b →"), mat(R.down, { title: "feed-forward output (3 × 4)", rows: words() })),
      calc: `For "${words()[2]}": 16 numbers → <b>[${R.down[2].map(f).join(", ")}]</b>`,
      mine: "<b>3,072 → 768</b>: 3,072 × 768 + 768 = <b>2,360,064</b> parameters. Together, the feed-forward is two-thirds of each block.",
    })],
    ["Residual 2", "", () => ({
      text: `<b>Step 16: add again.</b> <code>x = x + feed_forward(ln2(x))</code>. That's the end of <b>one Transformer block</b>. Its output has exactly the same shape as its input (3 × 4), which is why blocks can be stacked.`,
      vis: row(mat(R.x1, { title: "x", rows: words() }), op("+"), mat(R.down, { title: "feed-forward output", rows: words() }), op("="), mat(R.x2, { title: "block output", rows: words() })),
      calc: `"${words()[2]}": <b>[${R.x2[2].map(f).join(", ")}]</b>`,
      mine: "My model does steps 4–16 <b>13 times</b>, each block with its own weights (7,085,568 parameters each). Block 2 gets block 1's output, and so on, up to block 13.",
    })],
    ["Final LayerNorm", "", () => ({
      text: `<b>Step 17: final LayerNorm.</b> One last normalisation (ln_f) before turning numbers into word scores.`,
      vis: row(mat(R.x2, { title: "block output", rows: words() }), op("ln_f →"), mat(R.hf, { title: "ready for output", rows: words(), hiRow: 2 })),
      calc: `γ = [${W["ln_f.w"].map(f).join(", ")}], β = [${W["ln_f.b"].map(f).join(", ")}]`,
      mine: "ln_f: 1,536 parameters, used once after block 13.",
    })],
    ["Scores (logits)", "", () => {
      const j = cyc % 8, E = W.token_embedding, h = R.hf[2];
      return {
        text: `<b>Step 18: score every word in the vocabulary.</b> The last word's 4 numbers are compared (dot product) with <b>every row of the token embedding table</b>, the same table from step 2. This is <b>weight tying</b>. Plus a bias per word. Result: one score (logit) per vocabulary word.`,
        vis: row(mat([h], { title: `"${words()[2]}" final vector`, rows: [words()[2]] }), op("· each row of"), mat(E, { title: "token_embedding (same table!)", rows: VOC, hiRow: j }), op("+ b ="), mat(T([R.logits[2]]), { title: "8 scores", rows: VOC, hiRow: j })),
        calc: `score("${VOC[j]}") = ${h.map((v, t) => `${k(v)}×${k(E[j][t])}`).join(" + ")} + bias ${k(W["lm_head.b"][j])} = <b>${f(R.logits[2][j])}</b>`,
        mine: "My output layer scores <b>8,192</b> tokens using the same 8,192 × 768 table (weight tying saves 6.3 M parameters), plus 8,192 biases. It gives scores at all 256 positions, but for writing only the last one is used.",
        cycle: 8,
      };
    }],
    ["Probabilities", "", () => {
      const p = R.probs[2], order = p.map((v, i) => i).sort((a, b) => p[b] - p[a]);
      return {
        text: `<b>Step 19: softmax → probabilities.</b> e^score for each word, divided by the total. The scores become percentages that add up to 100%. The model's answer for <b>"${sent} ___"</b>:`,
        vis: bars(order.map((i) => p[i]), order.map((i) => VOC[i]), (v, i) => (i === 0 ? "#1f4d3a" : "#9fb8aa")) + `<p class="gv-sent">${sent} <span>${VOC[order[0]]}</span></p>`,
        calc: `"${VOC[order[0]]}": e^${f(R.logits[2][order[0]])} ÷ (sum of e^score for all 8 words) = <b>${pc(p[order[0]])}</b>`,
        mine: "Softmax over <b>8,192</b> scores. <code>sample.py</code> then <i>samples</i> from these probabilities (temperature 0.8), adds the chosen token to the window, and runs the whole forward pass again for the next one.",
      };
    }],
    ["Loss", "", () => {
      const ans = { "the dog drinks": "water", "the cat drinks": "milk", "the dog eats": "food", "the cat eats": "food" }[sent], p = R.probs[2][VOC.indexOf(ans)];
      return {
        text: `<b>Step 20: in training, measure how wrong.</b> The correct next word was <b>"${ans}"</b>. The loss is <b>cross-entropy</b>: −ln(probability given to the correct word). Sure and right = loss near 0. Sure and wrong = big loss. Then backprop (chapter 1) sends the blame back through every step above, and all 292 numbers get nudged.`,
        vis: `<div class="gv-calcbig">loss = −ln(${pc(p)}) = −ln(${p.toFixed(3)}) = <b>${(-Math.log(p)).toFixed(3)}</b></div>`,
        calc: `A model that knew nothing would give each of the 8 words 12.5%: loss = −ln(1/8) = ln 8 = 2.079. Ours is much lower, so it has learned.`,
        mine: `A random start would give each of 8,192 tokens an equal chance: loss = ln(8,192) ≈ <b>9.01</b>. My training averaged this loss over 64 × 256 = 16,384 predictions per step, for 122,000 steps.`,
      };
    }],
  ];
  const LAST = STEPS.length - 1;

  function render(fade) {
    R = forward(words().map((w) => VOC.indexOf(w)));
    const s = STEPS[stage][2]();
    $("gv-text").innerHTML = s.text;
    $("gv-vis").innerHTML = s.vis;
    $("gv-calc").innerHTML = s.calc || "";
    $("gv-calc").style.display = s.calc ? "" : "none";
    $("gv-mine").innerHTML = s.mine;
    if (fade) { $("gv-vis").classList.remove("fade-in"); void $("gv-vis").offsetWidth; $("gv-vis").classList.add("fade-in"); }
    document.querySelectorAll(".gv-stop").forEach((b) => { b.classList.toggle("on", +b.dataset.i === stage); b.classList.toggle("done", +b.dataset.i < stage); });
    $("gv-prev").disabled = stage === 0;
    $("gv-next").disabled = stage === LAST;
    // matrix steps cycle through their numbers one by one, so you can watch each one being computed
    clearInterval(cycTimer);
    if (s.cycle) cycTimer = setInterval(() => { cyc = (cyc + 1) % s.cycle; render(false); }, 1500);
  }
  // ---------- what the narrator says at each step (real numbers, read aloud) ----------
  function narration() {
    R = forward(words().map((w) => VOC.indexOf(w)));
    const n = Narrator.say, P = Narrator.pct, w = words(), last = w[2], animal = w[1];
    const L1 = lnRow(R.x0[2], W["ln1.w"], W["ln1.b"]);
    const a1 = R.heads[0].att[2][1], a2 = R.heads[1].att[2][1], best = a1 >= a2 ? 1 : 2, bestA = Math.max(a1, a2);
    const pr = R.probs[2], order = pr.map((v, i) => i).sort((a, b) => pr[b] - pr[a]);
    const lg = R.logits[2];
    const ans = { "the dog drinks": "water", "the cat drinks": "milk", "the dog eats": "food", "the cat eats": "food" }[sent];
    const pa = pr[VOC.indexOf(ans)];
    const realPieces = REAL[sent].map((t) => t[0].trim());
    const N = [
      `This is a tiny copy of my GPT. It's built with exactly the same code, just shrunk so that every number fits on the screen. Each token gets 4 numbers instead of 768. There are 2 attention heads instead of 12, and 1 transformer block instead of 13. I trained it on four short sentences, like: the dog drinks water, and the cat drinks milk. Now we'll give it the words: ${sent}. And we'll follow every number until it guesses the next word. Here's the tricky part. The word ${last} alone isn't enough. After dog drinks comes water, but after cat drinks comes milk. So the last word has to look back at the animal. Let's see how it does that.`,
      `Step 1. The model can't read letters, so the tokenizer turns each word into a number, called its ID. The is ${R.ids[0]}. ${animal} is ${R.ids[1]}. And ${last} is ${R.ids[2]}. My real tokenizer has 8,192 tokens. It would actually cut ${last} into two pieces: ${realPieces[2]}, and ${realPieces[3]}.`,
      `Step 2, the token embedding. Each ID picks its own row from a table of learned numbers. Row ${R.ids[2]} is the vector for ${last}. Think of it as the word's meaning, written as numbers. Words used in similar ways end up with similar rows. Here each row has 4 numbers. In my GPT, the table has 8,192 rows, with 768 numbers in each row.`,
      `Step 3, the position. Attention on its own can't tell the order of words. Dog bites man would look the same as man bites dog. So each position also has its own learned row, and we simply add it to the token's row. The result is the input vector, the starting point of everything else. My model has 256 position rows, one for every slot in its window.`,
      `Step 4, layer norm. Before attention, each word's numbers are rescaled, so that their average is zero and their spread is one. Then they're stretched and shifted by two learned lists, called gamma and beta. For ${last}, the average was ${n(L1.m)}, and the variance was ${n(L1.va)}. This keeps the numbers in a steady range, so training doesn't blow up.`,
      `Step 5, queries, keys and values. Each word multiplies its numbers by three learned matrices, to make three new vectors. The query says: what am I looking for? The key says: what do I contain? And the value says: what will I pass on, if someone looks at me? Watch the highlighted cell. Each number in Q is one row times one column: four multiplications, added up. The purple columns belong to head 1, and the teal columns to head 2. In my GPT, one layer makes all three at once: 2,304 numbers per token, split into 12 heads of 64.`,
      `Step 6, the attention scores, for head 1. Each word's query is compared with every word's key, using a dot product. That means: multiply the matching numbers, and add them up. A big score means: this is what I was looking for. Then we divide by the square root of the head size, here the square root of 2, to keep the numbers calm. The score for ${last} looking at ${animal} is ${n(R.heads[0].raw[2][1])}. My heads are 64 numbers wide, so they divide by 8. And each head makes a table of 256 by 256 scores.`,
      `Step 7, the causal mask. A word may only look at itself, and the words before it. Never the future. Otherwise, during training, it could simply peek at the answer. So every score above the diagonal becomes minus infinity. My model uses the same triangle, just 256 wide.`,
      `Step 8, softmax. Each row of scores becomes a set of percentages that add up to 100. Minus infinity becomes exactly zero. Now look at the last row. ${last} puts ${P(bestA)} of head ${best}'s attention on ${animal}. ${bestA > 0.4 ? "It has learned to look back at the animal, which is exactly the clue it needs." : "That's how much the animal matters here."} In my model, each of the 12 heads learns to look for its own kind of pattern.`,
      `Step 9, collecting the values. Each word's output is a mix of everyone's value vectors, weighted by those attention percentages. So information about the ${animal} now flows into the word ${last}. Then the two heads' outputs are joined side by side, back to 4 numbers. In my GPT, 12 heads of 64 join back into 768.`,
      `Step 10, the output projection. One more learned matrix, plus a bias, mixes together what the heads found, and brings it back into the shape of the stream. That's the end of the attention part. In my GPT, this layer has 590 thousand parameters per block.`,
      `Step 11, the residual connection. The attention result is added to the original input, instead of replacing it. So each word keeps what it was, and gains what it learned from the others. In my code, that's the line: x equals x, plus attention of layer norm of x.`,
      `Step 12, another layer norm, with its own gamma and beta, to get ready for the feed-forward network.`,
      `Step 13, the feed-forward network. Attention let the words talk to each other. Now each word thinks on its own. Its 4 numbers are multiplied up into 16, four times wider, to give it room to work things out. Each of the 16 is one neuron: a weighted sum plus a bias, just like in chapter 1. In my GPT, this goes from 768 up to 3,072 for every token.`,
      `Step 14, GELU, the bend. Positive numbers pass through almost unchanged. Negative numbers get squashed close to zero. Without this bend, the whole network would collapse into one straight line, no matter how many layers it had.`,
      `Step 15. The 16 numbers are multiplied back down to 4, so they fit the stream again. In my GPT, that's from 3,072 back down to 768. These two feed-forward layers hold about two thirds of each block's parameters.`,
      `Step 16. We add again: x equals x, plus the feed-forward output. And that's one complete transformer block. Its output has exactly the same shape as its input, which is why blocks can be stacked. My GPT runs steps 4 to 16 thirteen times, and each block has its own 7 million parameters.`,
      `Step 17, a final layer norm, just before turning the numbers into word scores.`,
      `Step 18, scoring every word. The last word's 4 numbers are compared, with a dot product, against every row of the token embedding table. That's the same table from step 2, reused. This trick is called weight tying. Then a bias is added for each word. ${VOC[order[0]]} gets the highest score, ${n(lg[order[0]])}, and ${VOC[order[1]]} comes next, with ${n(lg[order[1]])}. My GPT scores all 8,192 tokens this way.`,
      `Step 19, softmax again. The scores become probabilities. The model says: ${VOC[order[0]]}, with ${P(pr[order[0]])}. So, ${sent}, ${VOC[order[0]]}. When my GPT writes, it picks a token at random using these probabilities, adds it to its window, and runs this whole journey again for the next word.`,
      `Last step: during training, we measure how wrong it was. The correct word was ${ans}. The loss is minus the log of the probability it gave to that word. Here that's ${String(+(-Math.log(pa)).toFixed(3))}. A model that knew nothing would score about 2.08 here. My GPT started near 9, the log of 8,192, and backpropagation from chapter 1 pushed that down, over 122 thousand training steps.`,
    ];
    return N[stage];
  }

  const go = (i) => { stage = Math.max(0, Math.min(LAST, i)); cyc = 0; render(true); };
  $("gv-rail").innerHTML = STEPS.map((st, i) => `<button class="gv-stop${i >= 4 && i <= 16 ? " blk" : ""}" data-i="${i}">${i ? i + ". " : ""}${st[0]}</button>`).join("");
  const PL = Narrator.player({ last: LAST, stage: () => stage, show: go, text: narration, play: $("gv-play"), voice: $("gv-voice"), caption: $("gv-cap"), seconds: () => +$("gv-speed").value });
  $("gv-rail").onclick = (ev) => { const b = ev.target.closest(".gv-stop"); if (b) PL.go(+b.dataset.i); };
  $("gv-prev").onclick = () => PL.go(stage - 1);
  $("gv-next").onclick = () => PL.go(stage + 1);
  $("gv-sent").innerHTML = Object.keys(REAL).map((s) => `<option>${s}</option>`).join("");
  $("gv-sent").onchange = (ev) => { sent = ev.target.value; PL.go(stage); };
  // only run the cycling while the widget is on screen
  new IntersectionObserver((en) => { if (!en[0].isIntersecting) clearInterval(cycTimer); else render(false); }).observe(root);
  render(true);
})();
