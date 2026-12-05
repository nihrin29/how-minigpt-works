// Shared code for every page: the sidebar, previous/next links, and simple code colouring.

const PAGES = [
  { group: "Start here" },
  { file: "index.html", num: "", title: "The big picture" },
  { group: "Part 1 · My GPT from scratch" },
  { file: "01-neural-networks.html", num: "1", title: "Neural networks basics" },
  { file: "02-tokens.html", num: "2", title: "Tokens and my BPE tokenizer" },
  { file: "03-transformer.html", num: "3", title: "Inside my Transformer" },
  { file: "04-attention.html", num: "4", title: "Attention, step by step" },
  { file: "05-training.html", num: "5", title: "Pretraining my base model" },
  { file: "06-generation.html", num: "6", title: "How it writes (generation)" },
  { group: "Part 2 · Making it a pet assistant" },
  { file: "07-finetuning.html", num: "7", title: "Fine-tuning and loss masking" },
  { file: "08-rag.html", num: "8", title: "RAG: search + read + answer" },
  { file: "09-embeddings.html", num: "9", title: "My embedding model" },
  { file: "10-grpo.html", num: "10", title: "GRPO reinforcement learning" },
  { file: "11-results.html", num: "11", title: "Tests and results" },
  { group: "Part 3 · The Boop app" },
  { file: "12-app.html", num: "12", title: "The app and its code" },
  { file: "13-database.html", num: "13", title: "The database" },
  { file: "14-deployment.html", num: "14", title: "Deployment: GitHub, Hugging Face, Codespaces" },
  { group: "Extra" },
  { file: "glossary.html", num: "A–Z", title: "Glossary of every term" },
  { file: "quiz.html", num: "?", title: "Practice quiz: MCQs + viva questions" },
];

(function buildPage() {
  const here = location.pathname.split("/").pop() || "index.html";
  const main = document.querySelector("main");
  const layout = document.createElement("div");
  layout.className = "layout";
  const side = document.createElement("nav");
  side.className = "side";
  side.innerHTML = `<a class="brand" href="index.html">MiniGPT Explained</a>
    <div class="brand-sub">My GPT from scratch → Boop, a pet-care assistant</div>`;
  PAGES.forEach((p) => {
    if (p.group) { side.insertAdjacentHTML("beforeend", `<div class="group">${p.group}</div>`); return; }
    const a = document.createElement("a");
    a.className = "nav" + (p.file === here ? " on" : "");
    a.href = p.file;
    a.innerHTML = `<span class="num">${p.num}</span><span>${p.title}</span>`;
    side.append(a);
  });
  main.parentNode.insertBefore(layout, main);
  layout.append(side, main);

  // menu button for phones
  const btn = document.createElement("button");
  btn.className = "menu-btn"; btn.textContent = "☰";
  btn.onclick = () => side.classList.toggle("open");
  document.body.append(btn);

  // previous / next
  const files = PAGES.filter((p) => p.file);
  const i = files.findIndex((p) => p.file === here);
  if (i >= 0) {
    const pager = document.createElement("div");
    pager.className = "pager";
    const prev = files[i - 1], next = files[i + 1];
    pager.innerHTML = (prev ? `<a href="${prev.file}"><span>← Previous</span>${prev.title}</a>` : "<div></div>")
      + (next ? `<a href="${next.file}" style="text-align:right"><span>Next →</span>${next.title}</a>` : "<div></div>");
    main.append(pager);
  }

  // colour the code blocks (Python / JavaScript / shell): comments, strings, keywords, numbers
  const KW = /\b(def|class|return|if|elif|else|for|while|in|import|from|as|with|try|except|raise|not|and|or|is|None|True|False|self|lambda|yield|const|let|var|function|async|await|new|null|true|false)\b/;
  document.querySelectorAll("pre.code").forEach((pre) => {
    const src = pre.textContent;
    const esc = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;").replace(/>/g, "&gt;");
    const token = /(#[^\n]*|\/\/[^\n]*)|("""[\s\S]*?"""|"(?:\\.|[^"\\\n])*"|'(?:\\.|[^'\\\n])*'|`[^`]*`)|\b(\d+(?:\.\d+)?(?:e-?\d+)?)\b|\b([A-Za-z_]\w*)\b/g;
    let out = "", last = 0, m;
    while ((m = token.exec(src))) {
      out += esc(src.slice(last, m.index));
      if (m[1]) out += `<span class="c">${esc(m[1])}</span>`;
      else if (m[2]) out += `<span class="s">${esc(m[2])}</span>`;
      else if (m[3]) out += `<span class="n">${esc(m[3])}</span>`;
      else if (KW.test(m[4]) && m[4].match(KW)[0] === m[4]) out += `<span class="k">${m[4]}</span>`;
      else out += esc(m[4]);
      last = token.lastIndex;
    }
    pre.innerHTML = out + esc(src.slice(last));
  });
})();

// small helpers used by the interactive widgets
const $ = (sel, root = document) => root.querySelector(sel);
const svgEl = (tag, attrs = {}) => {
  const e = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  return e;
};
const softmax = (xs, t = 1) => {
  const m = Math.max(...xs.map((x) => x / t));
  const ex = xs.map((x) => Math.exp(x / t - m));
  const s = ex.reduce((a, b) => a + b, 0);
  return ex.map((e) => e / s);
};
const fmt = (n) => n.toLocaleString("en-US");
