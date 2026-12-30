/* Playback, side panel and the Streamlit component protocol. All text is set with textContent. */
(function () {
  "use strict";

  const BASE_DWELL = 1.8; // seconds a scene stays after everyone has arrived
  const DWELL_PER_CHAR = 0.03;
  const SPEEDS = [1, 2, 0.5];
  const DRAG_THRESHOLD = 5;
  const ASK_PLACES = ["konsultasi", "perjalanan"]; // where the mother can type a complaint
  const EMPTY = {
    agent: "Belum ada pasien", title: "Puskesmas siap", tone: "netral", lines: [],
    speech: "Isi data pemeriksaan lalu jalankan skrining. Perjalanan Ibu akan diputar di sini.",
  };

  const $ = (id) => document.getElementById(id);
  const calm = window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  const state = { runId: null, scenes: [], index: 0, playing: false, waited: 0, speed: 1, asked: null };
  const labels = {};
  let world = null;

  function send(type, data) {
    window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, "*");
  }

  function showPanel(info) {
    $("app").dataset.tone = info.tone;
    $("agent").textContent = info.agent;
    $("title").textContent = info.title;
    $("speech").textContent = info.speech;
    $("lines").replaceChildren(...info.lines.flatMap(([label, text]) => {
      const term = document.createElement("dt");
      const detail = document.createElement("dd");
      term.textContent = label;
      detail.textContent = text;
      return [term, detail];
    }));
    const sources = info.sources || [];
    $("sources").hidden = sources.length === 0;
    $("sources").querySelector("ul").replaceChildren(...sources.map((source) => {
      const item = document.createElement("li");
      item.textContent = source;
      return item;
    }));
    $("panel").scrollTop = 0;
  }

  function showAsk(step) {
    const open = Boolean(step && ASK_PLACES.includes(step.place));
    $("ask").hidden = !open;
    $("app").classList.toggle("asking", open);
  }

  function setBusy(busy) {
    $("send").disabled = $("question").readOnly = busy;
    $("send").textContent = busy ? "Menjawab..." : "Tanya";
  }

  function setPlaying(playing) {
    state.playing = playing;
    $("play").textContent = playing ? "Jeda" : state.index >= state.scenes.length - 1 && state.scenes.length ? "Ulangi" : "Putar";
  }

  function goTo(index, instant) {
    const step = state.scenes[index];
    state.index = index;
    state.waited = 0;
    showPanel(step || EMPTY);
    showAsk(step);
    if (world) world.setScene(step, instant || calm);
    $("bubble").hidden = true; // comes back once everyone has arrived
    $("bubble").textContent = step ? step.speech : "";
    Object.entries(labels).forEach(([key, button]) => {
      button.classList.toggle("active", Boolean(step && step.active.includes(key)));
      button.classList.toggle("skipped", state.scenes.length > 0 && lastSceneOf(key) < 0);
    });
    [...$("steps").children].forEach((button, i) => {
      button.classList.toggle("done", i < index);
      button.classList.toggle("current", i === index);
      if (i === index) button.setAttribute("aria-current", "step");
      else button.removeAttribute("aria-current");
    });
    $("prev").disabled = index <= 0;
    $("next").disabled = index >= state.scenes.length - 1;
    $("play").disabled = state.scenes.length === 0;
    setPlaying(state.playing);
  }

  const lastSceneOf = (key) => state.scenes.map((s) => s.active.includes(key)).lastIndexOf(true);

  function jump(index) {
    setPlaying(false);
    goTo(index, true);
  }

  function inspect(key) {
    const index = lastSceneOf(key);
    if (index >= 0) { jump(index); return; }
    setPlaying(false);
    showPanel({
      agent: Puskesmas.STATIONS[key].label, title: state.scenes.length ? "Tidak dilewati" : "Belum ada pasien", tone: "netral", lines: [],
      speech: state.scenes.length ? "Bagian ini tidak dijalankan pada kasus ini." : EMPTY.speech,
    });
  }

  function load({ scenes, run_id: runId, answered, max_chars: maxChars }) {
    $("question").maxLength = maxChars;
    if (state.asked && answered === state.asked) { // the answer is in these scenes
      state.asked = null;
      $("question").value = "";
      setBusy(false);
    }
    const isSameRun = runId === state.runId;
    if (isSameRun && JSON.stringify(scenes) === JSON.stringify(state.scenes)) return; // plain Streamlit rerun
    state.runId = runId;
    state.scenes = scenes;
    $("steps").replaceChildren(...scenes.map((step, i) => {
      const button = document.createElement("button");
      button.type = "button";
      button.title = step.title;
      button.setAttribute("aria-label", `Langkah ${i + 1}: ${step.title}`);
      button.addEventListener("click", () => jump(i));
      return button;
    }));
    if (isSameRun) { jump(scenes.length - 1); return; } // only the consultation answer changed
    state.playing = scenes.length > 0 && !calm;
    goTo(0, true);
  }

  function placeOverlay() {
    const { clientWidth: w } = $("stage");
    Object.entries(labels).forEach(([key, button]) => {
      const [x, y] = world.headOf(key);
      button.style.transform = `translate(${x}px, ${y}px) translate(-50%, -50%)`;
    });
    const bubble = $("bubble");
    const step = state.scenes[state.index];
    bubble.hidden = !step || !world.isSettled();
    if (bubble.hidden) return;
    // One quiet spot at the lower left, so the words never cover the desks or their labels.
    bubble.style.transform = `translate(${Math.round(w * 0.05)}px, ${$("stage").clientHeight - bubble.offsetHeight - 24}px)`;
  }

  function advance(dt) {
    if (!state.playing || (world && !world.isSettled())) return;
    state.waited += dt;
    if (state.waited < BASE_DWELL + state.scenes[state.index].speech.length * DWELL_PER_CHAR) return;
    if (state.index < state.scenes.length - 1) goTo(state.index + 1, false);
    else setPlaying(false);
  }

  let last = performance.now();
  function frame(now) {
    const real = Math.min((now - last) / 1000, 0.25); // a hidden tab must not skip scenes
    last = now;
    if (!$("stage").clientWidth) { requestAnimationFrame(frame); return; } // its tab is closed
    const dt = real * state.speed;
    if (world) {
      world.update(state.playing ? dt : 0, now / 1000, calm);
      placeOverlay();
    }
    advance(dt);
    requestAnimationFrame(frame);
  }

  function bindStage() {
    const canvas = $("canvas");
    let drag = null;
    canvas.addEventListener("pointerdown", (e) => {
      drag = { x: e.clientX, y: e.clientY, moved: 0 };
      canvas.setPointerCapture(e.pointerId);
    });
    canvas.addEventListener("pointermove", (e) => {
      if (!drag) return;
      const dx = e.clientX - drag.x;
      const dy = e.clientY - drag.y;
      drag = { x: e.clientX, y: e.clientY, moved: drag.moved + Math.abs(dx) + Math.abs(dy) };
      world.orbit(dx, dy);
    });
    canvas.addEventListener("pointerup", (e) => {
      const key = drag && drag.moved < DRAG_THRESHOLD && world.stationAt(e.offsetX, e.offsetY);
      drag = null;
      if (key) inspect(key);
    });
    canvas.addEventListener("pointercancel", () => { drag = null; });
    canvas.addEventListener("wheel", (e) => {
      if (!e.ctrlKey) return; // plain wheel keeps scrolling the page
      e.preventDefault();
      world.orbit(0, 0, e.deltaY < 0 ? 1.08 : 0.93);
    }, { passive: false });
    new ResizeObserver(world.resize).observe($("stage"));
  }

  Object.entries(Puskesmas.STATIONS).forEach(([key, { label }]) => {
    const button = document.createElement("button");
    button.type = "button";
    button.textContent = label;
    button.addEventListener("click", () => inspect(key));
    $("labels").append(button);
    labels[key] = button;
  });
  try {
    world = Puskesmas.createWorld($("canvas"));
    bindStage();
  } catch (error) { // no WebGL: the panel and controls still tell the whole story
    console.error(error);
    $("labels").hidden = true;
    const note = document.createElement("p");
    note.style.padding = "16px";
    note.textContent = "Browser ini tidak bisa menampilkan 3D. Langkahnya tetap bisa dibaca di panel.";
    $("stage").replaceChildren(note, $("labels"), $("bubble"));
  }

  $("prev").addEventListener("click", () => jump(state.index - 1));
  $("next").addEventListener("click", () => jump(state.index + 1));
  $("play").addEventListener("click", () => {
    const atEnd = state.index >= state.scenes.length - 1;
    const start = !state.playing;
    if (start && atEnd) goTo(0, true);
    else showPanel(state.scenes[state.index]); // the panel may still show a skipped station
    setPlaying(start);
  });
  $("ask").addEventListener("submit", (event) => {
    event.preventDefault();
    const text = $("question").value.trim();
    if (!text || state.asked) return;
    state.asked = `${Date.now()}-${Math.random()}`; // Streamlit repeats the value, the id makes it count once
    setBusy(true);
    send("streamlit:setComponentValue", { value: { id: state.asked, text }, dataType: "json" });
  });
  $("speed").addEventListener("click", () => {
    state.speed = SPEEDS[(SPEEDS.indexOf(state.speed) + 1) % SPEEDS.length];
    $("speed").textContent = `${state.speed}x`.replace(".", ",");
    $("speed").setAttribute("aria-label", `Kecepatan ${state.speed} kali`);
  });

  window.addEventListener("message", (event) => {
    if (event.source === window.parent && event.data.type === "streamlit:render") load(event.data.args);
  });
  new ResizeObserver(() => {
    const height = $("app").offsetHeight;
    if (height) send("streamlit:setFrameHeight", { height: height + 4 });
  }).observe($("app"));
  goTo(0, true);
  requestAnimationFrame(frame);
  send("streamlit:componentReady", { apiVersion: 1 });
})();
