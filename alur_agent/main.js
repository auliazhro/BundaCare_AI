/* Shows the diagram made by frontend/flow.py; a click on a box shows what that agent produced. */
(function () {
  "use strict";
  const $ = (id) => document.getElementById(id);
  let shown = null;
  let details = {};

  function send(type, data) {
    window.parent.postMessage({ isStreamlitMessage: true, type, ...data }, "*");
  }

  function pick(name) {
    const detail = details[name];
    if (!detail) return;
    document.querySelectorAll(".node").forEach((node) => node.classList.toggle("picked", node.dataset.node === name));
    $("title").textContent = detail.title;
    $("intro").textContent = detail.intro;
    $("lines").replaceChildren(...detail.lines.flatMap(([label, text]) => {
      const term = document.createElement("dt");
      const value = document.createElement("dd");
      term.textContent = label;
      value.textContent = text;
      return [term, value];
    }));
  }

  function load({ svg, details: next, start }) {
    const key = JSON.stringify([svg, next]);
    if (key === shown) return; // plain Streamlit rerun
    shown = key;
    details = next;
    $("diagram").innerHTML = svg; // built by flow.py, which escapes every text
    document.querySelectorAll(".node.on").forEach((node) => {
      node.setAttribute("tabindex", "0");
      node.setAttribute("role", "button");
      node.addEventListener("click", () => pick(node.dataset.node));
      node.addEventListener("keydown", (event) => {
        if (event.key !== "Enter" && event.key !== " ") return;
        event.preventDefault();
        pick(node.dataset.node);
      });
    });
    pick(start);
  }

  window.addEventListener("message", (event) => {
    if (event.source === window.parent && event.data.type === "streamlit:render") load(event.data.args);
  });
  new ResizeObserver(() => {
    const height = $("app").offsetHeight;
    if (height) send("streamlit:setFrameHeight", { height: height + 4 });
  }).observe($("app"));
  send("streamlit:componentReady", { apiVersion: 1 });
})();
