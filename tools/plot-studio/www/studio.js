(() => {
  "use strict";

  const ids = ["code", "title", "base_size", "width", "height",
    "palette", "categorical_palette", "diverging_palette", "sequential_palette"];
  const byId = id => document.getElementById(id);
  const cache = new Map();
  const studio = byId("studio");
  const picker = byId("figure");
  const editor = byId("code");
  const exportButton = byId("export");
  const source = byId("source-highlight");
  const gutter = byId("line-numbers");
  const storageKey = key => "scdecode.plot-studio.v1/" + location.pathname + "/" + key;
  let active = null;
  let applying = false;
  let generation = 0;
  let lastDraft = null;

  function setPhase(phase, message) {
    studio.dataset.phase = phase;
    byId("draft-status").textContent = message;
    const enabled = phase === "ready";
    exportButton.setAttribute("aria-disabled", String(!enabled));
    exportButton.tabIndex = enabled ? 0 : -1;
  }

  function scrollOverlay() {
    gutter.scrollTop = editor.scrollTop;
    source.scrollTop = editor.scrollTop;
    source.scrollLeft = editor.scrollLeft;
  }

  function highlight() {
    const code = editor.value;
    const fragment = document.createDocumentFragment();
    const tokens = /(?<comment>#[^\n]*)|(?<string>"(?:\\.|[^"\\])*"?|'(?:\\.|[^'\\])*'?|`[^`\n]*`?)|(?<keyword>\b(?:function|if|else|for|in|while|next|return|TRUE|FALSE|NULL|NA)\b)|(?<number>\b\d+(?:\.\d+)?L?\b)/g;
    let end = 0;
    for (const match of code.matchAll(tokens)) {
      fragment.append(code.slice(end, match.index));
      const token = document.createElement("span");
      token.className = "r-" + Object.keys(match.groups).find(key => match.groups[key] !== undefined);
      token.textContent = match[0];
      fragment.append(token);
      end = match.index + match[0].length;
    }
    fragment.append(code.slice(end) + "\n");
    source.replaceChildren(fragment);
    const lines = code.split("\n").length;
    if (Number(gutter.dataset.lines) !== lines) {
      gutter.textContent = Array.from({length: lines}, (_, i) => String(i + 1)).join("\n") + "\n";
      gutter.dataset.lines = String(lines);
    }
    document.querySelector(".source-editor").classList.add("highlighted");
    scrollOverlay();
  }

  const fieldStrings = () => Object.fromEntries(ids.map(id => [id, byId(id).value]));

  function readDraft(figure) {
    if (cache.has(figure)) return cache.get(figure);
    try { return JSON.parse(sessionStorage.getItem(storageKey(figure))); }
    catch { return null; }
  }

  function keepDraft(fields) {
    const draft = {baseline: active.baseline, fields};
    cache.set(active.figure, draft);
    try {
      if (JSON.stringify(fields) === active.baseline) sessionStorage.removeItem(storageKey(active.figure));
      else sessionStorage.setItem(storageKey(active.figure), JSON.stringify(draft));
    } catch { /* The in-memory draft remains available while the tab is open. */ }
  }

  function emit(force = false) {
    if (applying || !active || picker.value !== active.figure) return;
    const fields = fieldStrings();
    const signature = JSON.stringify(fields);
    if (signature === lastDraft && !force) return;
    lastDraft = signature;
    byId("restore").disabled = signature === active.baseline;
    keepDraft(fields);
    generation += 1;
    setPhase("pending", "正在更新…");
    Shiny.setInputValue("draft", {
      ...fields,
      base_size: fields.base_size === "" ? null : Number(fields.base_size),
      width: fields.width === "" ? null : Number(fields.width),
      height: fields.height === "" ? null : Number(fields.height),
      figure: active.figure, revision: active.revision, generation
    }, {priority: "event"});
  }

  function enableEditor(enabled) {
    for (const id of ids) byId(id).disabled = !enabled;
    byId("run").disabled = !enabled;
    if (!enabled) byId("restore").disabled = true;
  }

  function switchFigure() {
    // Ignore an update for a selection the user has already left.
    if (active && active.figure === picker.value) return;
    active = null;
    lastDraft = null;
    enableEditor(false);
    studio.dataset.empty = "true";
    setPhase("loading", "正在载入图形…");
  }

  Shiny.addCustomMessageHandler("studio-load", msg => {
    if (msg.figure !== picker.value) return;
    applying = true;
    const defaults = Object.fromEntries(ids.map(id => {
      const value = String(msg[id] ?? "");
      const options = byId(id).options;
      if (!options) return [id, value];
      const option = Array.from(options).find(item => item.value.toLowerCase() === value.trim().toLowerCase());
      return [id, option?.value ?? ""];
    }));
    const baseline = JSON.stringify(defaults);
    const stored = readDraft(msg.figure);
    const fields = stored && stored.baseline === baseline ? stored.fields : defaults;
    active = {figure: msg.figure, revision: msg.revision, baseline};
    generation = 0;
    lastDraft = null;
    for (const id of ids) {
      const el = byId(id);
      el.value = fields[id] ?? defaults[id];
      el.dispatchEvent(new Event("change", {bubbles: true}));
    }
    editor.scrollTop = 0;
    editor.scrollLeft = 0;
    highlight();
    enableEditor(true);
    applying = false;
    emit();
  });

  Shiny.addCustomMessageHandler("studio-state", msg => {
    if (!active || msg.figure !== picker.value || msg.revision !== active.revision ||
        Number(msg.generation) !== generation) return;
    if (msg.ok) studio.dataset.empty = "false";
    if (!msg.ok && studio.dataset.empty === "true") {
      document.querySelector(".canvas-placeholder").textContent = "当前函数尚未生成预览";
    }
    setPhase(msg.ok ? "ready" : "error", msg.message || (msg.ok ? "预览已更新" : "无法绘图"));
  });

  Shiny.addCustomMessageHandler("studio-load-error", msg => {
    if (msg.figure !== picker.value) return;
    document.querySelector(".canvas-placeholder").textContent = "当前图形无法载入";
    setPhase("error", msg.message);
  });

  picker.addEventListener("change", () => {
    document.querySelector(".canvas-placeholder").textContent = "正在载入图形…";
    switchFigure();
  });
  for (const id of ids) {
    const update = () => {
      if (applying) return;
      if (id === "code") highlight();
      emit();
    };
    byId(id).addEventListener("input", update);
    byId(id).addEventListener("change", update);
  }
  // Keep selections and the caret aligned with the painted code as the textarea scrolls.
  editor.addEventListener("scroll", scrollOverlay);
  byId("restore").addEventListener("click", () => {
    if (!active || !window.confirm("还原当前图形的函数和参数？本页对这张图的修改将被替换。")) return;
    const defaults = JSON.parse(active.baseline);
    for (const id of ids) byId(id).value = defaults[id];
    highlight();
    emit();
  });
  byId("run").addEventListener("click", () => emit(true));
  document.addEventListener("keydown", event => {
    if ((event.metaKey || event.ctrlKey) && event.key === "Enter" && !event.isComposing) {
      event.preventDefault();
      if (!byId("run").disabled) byId("run").click();
    }
  });
  exportButton.addEventListener("click", event => {
    if (studio.dataset.phase !== "ready") {
      event.preventDefault();
      event.stopImmediatePropagation();
    }
  }, true);
  byId("modifier-key").textContent = /Mac|iP(hone|ad|od)/.test(navigator.platform) ? "⌘" : "Ctrl";
  switchFigure();
})();
