// A narrator for the step-by-step "videos": reads each step aloud with the browser's built-in voice
// (the Web Speech API, so no audio files and no internet needed) and shows the sentence as a subtitle.
window.Narrator = (function () {
  const synth = window.speechSynthesis;
  let voice = null, token = 0;

  // pick the nicest English voice the computer has ("Natural"/"Online" voices sound the most human)
  function pickVoice() {
    if (!synth) return;
    const vs = synth.getVoices().filter((v) => v.lang.startsWith("en"));
    const score = (v) => (/natural|online/i.test(v.name) ? 4 : 0) + (/google/i.test(v.name) ? 2 : 0) + (/aria|jenny|zira|samantha|libby|sonia/i.test(v.name) ? 1 : 0);
    voice = vs.sort((a, b) => score(b) - score(a))[0] || null;
  }
  if (synth) { pickVoice(); synth.onvoiceschanged = pickVoice; }

  function stop() { token++; if (synth) synth.cancel(); }

  // speak a text sentence by sentence (long single utterances get cut off in Chrome)
  function speak(text, onEnd, onSentence) {
    stop();
    if (!synth) { onEnd && onEnd(); return; }
    const my = token, parts = text.split(/(?<=[.!?])\s+/).map((s) => s.trim()).filter(Boolean);   // split at ". " only, so 0.5 stays whole
    let i = 0;
    const next = () => {
      if (my !== token) return;   // a newer step started: drop this one
      if (i >= parts.length) { onSentence && onSentence(""); onEnd && onEnd(); return; }
      const u = new SpeechSynthesisUtterance(parts[i]);
      if (voice) u.voice = voice;
      u.rate = 0.98;
      u.onstart = () => my === token && onSentence && onSentence(parts[i]);
      u.onend = () => { i++; next(); };
      u.onerror = () => { i++; next(); };
      synth.speak(u);
    };
    next();
  }

  // a play / pause / voice controller shared by the videos
  // cfg: { last, stage(), show(i), text(), play, voice, caption, seconds() }
  function player(cfg) {
    let playing = false, voiceOn = !!synth, wait = null;
    const label = () => { cfg.play.textContent = playing ? "❚❚ Pause" : "▶ Play"; cfg.voice.textContent = voiceOn ? "🔊 Voice on" : "🔇 Voice off"; };
    const caption = (s) => { cfg.caption.textContent = s; cfg.caption.style.visibility = s ? "visible" : "hidden"; };
    const advance = () => { if (!playing) return; if (cfg.stage() >= cfg.last) { pause(); return; } go(cfg.stage() + 1, true); };
    function narrate() {
      clearTimeout(wait);
      if (voiceOn) speak(cfg.text(), () => { if (playing) wait = setTimeout(advance, 900); }, caption);
      else { stop(); caption(""); if (playing) wait = setTimeout(advance, cfg.seconds() * 1000); }
    }
    function go(i, auto) {
      if (!auto) playing = false;   // clicking a step yourself pauses the video (but it still reads that step)
      cfg.show(Math.max(0, Math.min(cfg.last, i)));
      label();
      narrate();
    }
    function pause() { playing = false; clearTimeout(wait); stop(); caption(""); label(); }
    cfg.play.onclick = () => {
      if (playing) return pause();
      playing = true;
      go(cfg.stage() >= cfg.last ? 0 : cfg.stage(), true);
    };
    cfg.voice.onclick = () => { voiceOn = !voiceOn && !!synth; if (!voiceOn) { stop(); caption(""); } narrate(); label(); };
    if (!synth) cfg.voice.disabled = true;
    label(); caption("");
    return { go, pause };
  }

  // numbers the way a person would say them: -0.30 -> "minus 0.3"
  const say = (v) => (v < 0 ? "minus " : "") + String(+Math.abs(v).toFixed(2));
  const pct = (v) => (v < 0.1 ? (v * 100).toFixed(1) : Math.round(v * 100)) + " percent";
  return { speak, stop, player, say, pct };
})();
