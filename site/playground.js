// The bayesq playground: the library runs in the browser under Pyodide.
"use strict";

const PYODIDE_URL = "https://cdn.jsdelivr.net/pyodide/v0.28.0/full/";
const SVGNS = "http://www.w3.org/2000/svg";

const $ = (id) => document.getElementById(id);
const S = {
  py: null,            // the playground Python module
  info: null,          // {variables, states, parents}
  beliefs: null,       // {variable: [p, ...]}
  other: null,         // the beliefs with seen and set swapped, for comparison
  evidence: {},        // {variable: state index}
  doing: {},           // {variable: state index}
  mode: "observe",
  focus: null,
  focusState: {},      // {variable: state index} chosen for explain/sensitivity
  pathTo: null,
  path: null,
  pos: {},             // {variable: {x, y}} top-left corners
  scale: 1,            // the drawing's zoom
  size: {},            // {variable: {w, h}}
  example: null,       // name of the loaded example, if unchanged
  text: "",
};

// Python

function call(name, ...args) {
  const out = JSON.parse(S.py[name](...args.map((a) => JSON.stringify(a))));
  return out;
}

async function boot() {
  try {
    await loadScript(PYODIDE_URL + "pyodide.js");
    $("loading-text").textContent = "Loading Python and numpy…";
    const pyodide = await loadPyodide({ indexURL: PYODIDE_URL });
    await pyodide.loadPackage("numpy");
    const fetchText = async (file) => {
      const response = await fetch(file);
      if (!response.ok) throw new Error(`could not fetch ${file} (${response.status})`);
      return response.text();
    };
    const modules = JSON.parse(await fetchText("bayesq/files.json"));
    const files = ["playground.py", ...modules.map((m) => `bayesq/${m}`)];
    const texts = await Promise.all(files.map(fetchText));
    pyodide.FS.mkdirTree("bayesq");
    files.forEach((file, i) => pyodide.FS.writeFile(file, texts[i]));
    S.py = pyodide.pyimport("playground");
    $("loading").hidden = true;
    await openFromHash();
  } catch (error) {
    $("loading-text").textContent = "Could not start Python: " + error.message;
    document.querySelector(".spinner").hidden = true;
  }
}

function loadScript(src) {
  return new Promise((resolve, reject) => {
    const s = document.createElement("script");
    s.src = src;
    s.onload = resolve;
    s.onerror = () => reject(new Error("could not load " + src));
    document.head.appendChild(s);
  });
}

// Models

async function fetchExample(name) {
  const response = await fetch(`models/${name}.bn`);
  if (!response.ok) throw new Error(`no example called ${name}`);
  return response.text();
}

async function openExample(name) {
  const text = await fetchExample(name);
  $("editor").value = text;
  loadModel(text, name, {}, {}, null);
}

function loadModel(text, example, evidence, doing, focus) {
  const result = call("load", text);
  if (result.error) {
    setStatus(result.error, true);
    return false;
  }
  const old = S.info;
  S.info = result.ok;
  S.text = text;
  S.example = example;
  $("examples").value = example || "";
  $("custom-option").textContent = example ? "Your network" : "Your network (edited)";
  if (!example) $("examples").value = "";
  const sameGraph = old && JSON.stringify(old.parents) === JSON.stringify(S.info.parents)
    && JSON.stringify(old.states) === JSON.stringify(S.info.states);
  if (!sameGraph) { S.pos = {}; S.pathTo = null; S.path = null; }
  const valid = (assignment) => Object.fromEntries(Object.entries(assignment)
    .filter(([v, i]) => v in S.info.states && i < S.info.states[v].length));
  S.evidence = valid(evidence);
  S.doing = valid(doing);
  S.focus = focus && focus in S.info.states ? focus : (sameGraph ? S.focus : null);
  setStatus(`${S.info.variables.length} variables`, false);
  layout();
  if (!update()) { S.evidence = {}; S.doing = {}; update(); }
  return true;
}

function setStatus(message, isError) {
  $("status").textContent = message;
  $("status").classList.toggle("error", !!isError);
}

// Beliefs

function update() {
  const result = call("beliefs", S.evidence, S.doing);
  if (result.error) {
    setStatus(result.error, true);
    return false;
  }
  S.beliefs = result.ok;
  // The same clicks with seen and set swapped: drawn as dashed outlines, so
  // the difference between seeing and doing is visible on every node.
  S.other = null;
  if (Object.keys(S.evidence).length + Object.keys(S.doing).length) {
    const swapped = call("beliefs", S.doing, S.evidence);
    if (!swapped.error) S.other = swapped.ok;
  }
  renderModeNote();
  if (S.pathTo) {
    const p = call("active_path", S.focus, S.pathTo, Object.keys(S.evidence));
    S.path = p.ok || null;
  }
  setStatus(`${S.info.variables.length} variables`, false);
  render();
  renderPanel();
  renderChips();
  return true;
}

function toggle(variable, index) {
  const before = [{ ...S.evidence }, { ...S.doing }];
  const target = S.mode === "do" ? S.doing : S.evidence;
  const other = S.mode === "do" ? S.evidence : S.doing;
  delete other[variable];
  if (target[variable] === index) delete target[variable];
  else target[variable] = index;
  if (!update()) {
    const message = $("status").textContent;
    [S.evidence, S.doing] = before;
    update();
    setStatus(message + " — that click was undone.", true);
  }
}

// Layout: layers by longest path from a root, ordered to reduce crossings.

const ROW = 19, HEAD = 28, PAD = 8, GAP_X = 36, GAP_Y = 64;
const NUMBERS = 92;   // room for "35.8% (20.0%)": the belief and, when it differs, the other mode's

function layout() {
  const { variables, parents, states } = S.info;
  const children = Object.fromEntries(variables.map((v) => [v, []]));
  for (const v of variables) for (const p of parents[v]) children[p].push(v);

  const depth = {};
  const visit = (v) => {
    if (v in depth) return depth[v];
    depth[v] = 0;
    depth[v] = parents[v].length ? 1 + Math.max(...parents[v].map(visit)) : 0;
    return depth[v];
  };
  variables.forEach(visit);

  const ctx = document.createElement("canvas").getContext("2d");
  ctx.font = "12px system-ui, sans-serif";
  const textWidth = (t) => ctx.measureText(t).width;
  for (const v of variables) {
    ctx.font = "650 13px system-ui, sans-serif";
    const title = textWidth(v) + 2 * PAD + 8;
    ctx.font = "12px system-ui, sans-serif";
    const label = Math.max(...states[v].map(textWidth));
    S.size[v] = {
      w: Math.ceil(Math.max(title, label + 80 + NUMBERS + 3 * PAD)),
      h: HEAD + ROW * states[v].length + PAD,
      label: Math.ceil(label),
    };
  }
  if (variables.every((v) => v in S.pos)) return;

  const layers = [];
  for (const v of variables) (layers[depth[v]] ||= []).push(v);
  const order = {};
  const place = () => layers.forEach((layer) => layer.forEach((v, i) => { order[v] = i; }));
  place();
  const mean = (xs) => xs.length ? xs.reduce((a, b) => a + b, 0) / xs.length : null;
  for (let sweep = 0; sweep < 6; sweep++) {
    const down = sweep % 2 === 0;
    for (const layer of down ? layers : [...layers].reverse()) {
      const key = {};
      layer.forEach((v, i) => {
        const m = mean((down ? parents[v] : children[v]).map((u) => order[u]));
        key[v] = m === null ? i : m;
      });
      layer.sort((a, b) => key[a] - key[b]);
      place();
    }
  }

  const widths = layers.map((layer) => layer.reduce((s, v) => s + S.size[v].w, 0) + GAP_X * (layer.length - 1));
  const widest = Math.max(...widths);
  let y = 16;
  layers.forEach((layer, k) => {
    let x = 30 + (widest - widths[k]) / 2;
    for (const v of layer) {
      S.pos[v] = { x, y };
      x += S.size[v].w + GAP_X;
    }
    y += Math.max(...layer.map((v) => S.size[v].h)) + GAP_Y;
  });
}

// Drawing

function el(name, attrs = {}, parent = null) {
  const e = document.createElementNS(SVGNS, name);
  for (const [k, v] of Object.entries(attrs)) e.setAttribute(k, v);
  if (parent) parent.appendChild(e);
  return e;
}

function edgePath(p, c, slot, slots) {
  const a = S.pos[p], b = S.pos[c], sa = S.size[p], sb = S.size[c];
  const x1 = a.x + sa.w / 2, y1 = a.y + sa.h;
  const x2 = b.x + sb.w * (slot + 1) / (slots + 1), y2 = b.y - 2;
  const dy = Math.max(30, Math.abs(y2 - y1) / 2);
  // Boxes between the two ends that a direct curve would cross: go around them.
  const lo = Math.min(x1, x2) - 12, hi = Math.max(x1, x2) + 12;
  const blockers = S.info.variables.filter((v) => v !== p && v !== c
    && S.pos[v].y < Math.max(y1, y2) && S.pos[v].y + S.size[v].h > Math.min(y1, y2)
    && S.pos[v].x < hi && S.pos[v].x + S.size[v].w > lo);
  if (blockers.length) {
    const right = Math.max(...blockers.map((v) => S.pos[v].x + S.size[v].w)) + 26;
    const ym = (y1 + y2) / 2;
    return `M${x1},${y1} C${x1},${y1 + 40} ${right},${y1 + 20} ${right},${ym} S${x2},${y2 - 40} ${x2},${y2}`;
  }
  return `M${x1},${y1} C${x1},${y1 + dy} ${x2},${y2 - dy} ${x2},${y2}`;
}

function onPath(a, b) {
  if (!S.path) return false;
  for (let i = 0; i + 1 < S.path.length; i++) {
    if ((S.path[i] === a && S.path[i + 1] === b) || (S.path[i] === b && S.path[i + 1] === a)) return true;
  }
  return false;
}

function render() {
  const svg = $("graph");
  svg.replaceChildren();
  const { variables, parents, states } = S.info;
  const defs = el("defs", {}, svg);
  const marker = el("marker", { id: "arrow", viewBox: "0 0 10 10", refX: 9, refY: 5, markerWidth: 7, markerHeight: 7, orient: "auto-start-reverse" }, defs);
  el("path", { d: "M0,0 L10,5 L0,10 z" }, marker);

  let maxX = 0, maxY = 0;
  for (const v of variables) {
    maxX = Math.max(maxX, S.pos[v].x + S.size[v].w);
    maxY = Math.max(maxY, S.pos[v].y + S.size[v].h);
  }
  // Zoom out to fit the canvas, but not so far that text gets unreadable.
  const room = $("canvas").clientWidth - 10;
  S.scale = Math.max(0.85, Math.min(1, room / (maxX + 40)));
  svg.setAttribute("viewBox", `0 0 ${maxX + 40} ${maxY + 40}`);
  svg.setAttribute("width", (maxX + 40) * S.scale);
  svg.setAttribute("height", (maxY + 40) * S.scale);

  const edges = el("g", {}, svg);
  for (const c of variables) {
    const ps = parents[c];
    ps.forEach((p, slot) => {
      const cls = ["edge"];
      if (c in S.doing) cls.push("cut");
      if (onPath(p, c)) cls.push("path");
      const path = el("path", { d: edgePath(p, c, slot, ps.length), class: cls.join(" "), "marker-end": "url(#arrow)" }, edges);
      if (c in S.doing) {   // mark the cut arrow in its middle
        const mid = path.getPointAtLength(path.getTotalLength() / 2);
        const cross = el("text", { class: "cross", x: mid.x, y: mid.y + 4, "text-anchor": "middle" }, edges);
        cross.textContent = "✕";
        el("title", {}, cross).textContent = `Cut: setting ${c} means ${p} no longer decides it.`;
      }
    });
  }

  for (const v of variables) {
    const { x, y } = S.pos[v];
    const { w, h, label } = S.size[v];
    const cls = ["node"];
    if (v === S.focus) cls.push("focus");
    if (v in S.evidence) cls.push("observed");
    if (v in S.doing) cls.push("intervened");
    if (S.path && S.path.includes(v)) cls.push("onpath");
    const g = el("g", { class: cls.join(" "), transform: `translate(${x},${y})`, "data-var": v }, svg);
    el("rect", { class: "box", width: w, height: h, rx: 9 }, g);
    const title = el("text", { class: "title", x: PAD + 2, y: 19 }, g);
    title.textContent = v + (v in S.doing ? "  (set)" : "");
    title.addEventListener("pointerdown", (e) => startDrag(e, v));

    const barX = PAD + label + 10, barW = w - barX - NUMBERS - PAD;
    states[v].forEach((s, i) => {
      const p = S.beliefs[v][i];
      const fixed = (S.evidence[v] === i) || (S.doing[v] === i);
      const row = el("g", { class: "state" + (fixed ? " set" : ""), transform: `translate(0,${HEAD + i * ROW})` }, g);
      el("rect", { class: "hit", x: 2, y: -1, width: w - 4, height: ROW, rx: 4 }, row);
      const t = el("text", { x: PAD + 2, y: 13 }, row);
      t.textContent = s;
      el("rect", { class: "track", x: barX, y: 4, width: barW, height: 10, rx: 2 }, row);
      el("rect", { class: "bar", x: barX, y: 4, width: Math.max(0, barW * p), height: 10, rx: 2 }, row);
      const q = S.other && !(v in S.evidence) && !(v in S.doing) ? S.other[v][i] : null;
      if (q !== null && Math.abs(q - p) > 0.0005) {
        el("rect", { class: "ghost " + otherKind(), x: barX, y: 3, width: Math.max(1, barW * q), height: 12, rx: 2 }, row);
      }
      const pct = el("text", { class: "pct", x: w - PAD, y: 13, "text-anchor": "end" }, row);
      pct.textContent = formatPct(p);
      if (q !== null && Math.abs(q - p) > 0.0005) {
        const alt = el("tspan", { class: "alt " + otherKind() }, pct);
        alt.textContent = ` (${formatPct(q)})`;
      }
      row.addEventListener("click", () => toggle(v, i));
      const tip = el("title", {}, row);
      tip.textContent = `P(${v}=${s}${conditionsText()}) = ${p.toPrecision(6)}`
        + (q !== null && Math.abs(q - p) > 0.0005 ? `\n${otherLabel()}: ${formatPct(q)}` : "")
        + `\nClick to ${fixed ? "clear" : (S.mode === "do" ? "set by intervention" : "observe")}.`;
    });
  }
}

function formatPct(p) {
  if (p === 0) return "0%";
  if (p === 1) return "100%";
  if (p < 0.001) return "<0.1%";
  if (p > 0.999) return ">99.9%";
  return (100 * p).toFixed(1) + "%";
}

function conditionsText() {
  const parts = [];
  const doing = Object.entries(S.doing).map(([v, i]) => `${v}=${S.info.states[v][i]}`);
  if (doing.length) parts.push(`do(${doing.join(", ")})`);
  for (const [v, i] of Object.entries(S.evidence)) parts.push(`${v}=${S.info.states[v][i]}`);
  return parts.length ? " | " + parts.join(", ") : "";
}

let drag = null;
function startDrag(event, v) {
  event.preventDefault();
  drag = { v, x0: event.clientX, y0: event.clientY, start: { ...S.pos[v] }, moved: false };
  window.addEventListener("pointermove", onDrag);
  window.addEventListener("pointerup", endDrag, { once: true });
}
function onDrag(event) {
  const dx = (event.clientX - drag.x0) / S.scale, dy = (event.clientY - drag.y0) / S.scale;
  if (!drag.moved && Math.hypot(dx, dy) < 4) return;
  drag.moved = true;
  S.pos[drag.v] = { x: Math.max(0, drag.start.x + dx), y: Math.max(0, drag.start.y + dy) };
  render();
}
function endDrag() {
  window.removeEventListener("pointermove", onDrag);
  if (!drag.moved) setFocus(drag.v);
  drag = null;
}

function setFocus(v) {
  S.focus = S.focus === v ? null : v;
  S.pathTo = null;
  S.path = null;
  render();
  renderPanel();
}

function renderChips() {
  const box = $("chips");
  box.replaceChildren();
  const add = (v, i, isDo) => {
    const chip = document.createElement("span");
    chip.className = "chip" + (isDo ? " do" : "");
    chip.textContent = isDo ? `do(${v}=${S.info.states[v][i]})` : `${v}=${S.info.states[v][i]}`;
    chip.title = isDo ? "Intervened. Click to observe it instead." : "Observed. Click to intervene instead.";
    chip.onclick = () => flip(v, isDo);
    const x = document.createElement("button");
    x.textContent = "×";
    x.title = "Remove";
    x.onclick = (e) => { e.stopPropagation(); delete (isDo ? S.doing : S.evidence)[v]; update(); };
    chip.appendChild(x);
    box.appendChild(chip);
  };
  for (const [v, i] of Object.entries(S.doing)) add(v, i, true);
  for (const [v, i] of Object.entries(S.evidence)) add(v, i, false);
  $("clear").hidden = !Object.keys(S.evidence).length && !Object.keys(S.doing).length;
}

// The side panel

function h(tag, attrs = {}, ...children) {
  const e = document.createElement(tag);
  for (const [k, v] of Object.entries(attrs)) {
    if (k.startsWith("on")) e.addEventListener(k.slice(2), v);
    else if (k === "class") e.className = v;
    else e.setAttribute(k, v);
  }
  for (const c of children.flat()) if (c != null) e.append(c);
  return e;
}

function barRows(rows, { diverging = false, format = (x) => x.toFixed(3), max = null } = {}) {
  const m = max ?? Math.max(1e-12, ...rows.map(([, x]) => Math.abs(x)));
  const box = h("div", { class: "bars" + (diverging ? " diverging" : "") });
  for (const [name, x] of rows) {
    const fill = h("div", { class: "fill" + (diverging ? (x < 0 ? " neg" : " pos") : "") });
    const frac = Math.min(1, Math.abs(x) / m);
    if (diverging) {
      fill.style.width = `${50 * frac}%`;
      fill.style.left = x < 0 ? `${50 - 50 * frac}%` : "50%";
    } else {
      fill.style.width = `${100 * frac}%`;
    }
    box.append(h("div", { class: "name", title: name }, name), h("div", { class: "track" }, fill), h("div", { class: "num" }, format(x)));
  }
  return box;
}

function renderPanel() {
  const panel = $("panel");
  panel.replaceChildren();
  if (!S.info) return;
  const v = S.focus;
  if (!v) {
    panel.append(
      h("h3", {}, "Start here"),
      h("p", {}, "Click a ", h("b", {}, "state"), " to say you saw it. Then press ", h("b", {}, "Intervene"), " to compare with making it so yourself: watch which bars move."),
      h("p", {}, "Click a node's ", h("b", {}, "name"), " to see why its belief changed, what to check next and which numbers matter. Drag names to move nodes."),
    );
  } else {
    const states = S.info.states[v];
    const chosen = Math.min(S.focusState[v] ?? defaultState(v), states.length - 1);
    const fixed = v in S.evidence || v in S.doing;
    panel.append(h("h3", { class: "query" }, `P(${v}${conditionsText()})`));
    panel.append(barRows(states.map((s, i) => [s, S.beliefs[v][i]]), { max: 1, format: formatPct }));

    if (fixed) {
      panel.append(h("p", { class: "hint" }, `${v} is ${v in S.doing ? "set by intervention" : "observed"}. Clear it to ask about it.`));
    } else {
      const select = h("select", { onchange: (e) => { S.focusState[v] = +e.target.value; renderPanel(); } },
        states.map((s, i) => { const o = h("option", { value: i }, `${v}=${s}`); if (i === chosen) o.selected = true; return o; }));
      panel.append(h("div", { class: "row", style: "margin-top:10px" }, h("label", { class: "small" }, "Focus on "), select));
      const state = states[chosen];

      panel.append(h("h3", {}, "Why did it change?"));
      if (!Object.keys(S.evidence).length) {
        panel.append(h("p", { class: "hint" }, "Observe something to see how each observation moved this belief."));
      } else {
        const ex = call("explain", v, chosen, S.evidence, S.doing);
        if (ex.error) panel.append(h("p", { class: "hint" }, ex.error));
        else {
          const e = ex.ok;
          const bits = e.unit === "bits";
          const amount = (x) => (x >= 0 ? "+" : "") + (bits ? x.toFixed(2) : (100 * x).toFixed(1));
          const unit = bits ? "bits of evidence" : "percentage points";
          panel.append(h("p", {}, `${v}=${state} went from ${formatPct(e.prior)} to ${formatPct(e.posterior)}: ${amount(e.total)} ${unit}, shared out as:`));
          panel.append(barRows(e.contributions, { diverging: true, format: amount }));
          panel.append(h("p", { class: "hint" }, (bits ? "In bits: each bit doubles the odds. " : "Now certain, so in plain percentage points. ")
            + "The shares add up to the total" + (e.sampled ? ", estimated from sampled orders." : ".")));
        }
      }

      panel.append(h("h3", {}, "What should I check next?"));
      const r = call("rank", v, S.evidence, S.doing);
      if (r.error) panel.append(h("p", { class: "hint" }, r.error));
      else if (!r.ok.length) panel.append(h("p", { class: "hint" }, "Nothing left to observe."));
      else {
        panel.append(barRows(r.ok.slice(0, 6), { format: (x) => x.toFixed(3) + " bits" }));
        panel.append(h("p", { class: "hint" }, `Expected information about ${v} from observing each variable.`));
      }

      panel.append(h("h3", {}, "Which numbers matter?"));
      const sens = call("sensitivity", v, chosen, S.evidence, S.doing);
      if (sens.error) panel.append(h("p", { class: "hint" }, sens.error));
      else {
        panel.append(barRows(sens.ok.slice(0, 8), { diverging: true, format: (x) => (x >= 0 ? "+" : "") + x.toFixed(3) }));
        panel.append(h("p", { class: "hint" }, `How much P(${v}=${state}) moves per unit change in each CPT entry.`));
      }
    }

    panel.append(h("h3", {}, "Is it connected to…"));
    const others = S.info.variables.filter((u) => u !== v && !(u in S.evidence));
    const pick = h("select", { onchange: (e) => { S.pathTo = e.target.value || null; update(); } },
      h("option", { value: "" }, "choose a variable"),
      others.map((u) => { const o = h("option", { value: u }, u); if (u === S.pathTo) o.selected = true; return o; }));
    panel.append(pick);
    if (S.pathTo) {
      panel.append(S.path
        ? h("p", {}, "Yes, given the observations, through ", h("b", {}, arrows(S.path)), ".")
        : h("p", {}, `No: given the observations, the graph makes ${v} and ${S.pathTo} independent.`));
    }
  }

  panel.append(h("h3", {}, "Ask"));
  const out = h("pre", { hidden: true });
  const input = h("input", { type: "text", placeholder: "Rain=yes | GrassWet=wet", style: "width:100%", onkeydown: (e) => { if (e.key === "Enter") ask(input.value, out); } });
  panel.append(input, out);

  panel.append(h("h3", {}, "Python"));
  const code = h("textarea", { spellcheck: "false" });
  code.value = 'net.P("' + (S.info.variables[0]) + '=' + S.info.states[S.info.variables[0]][0] + '")';
  const result = h("pre", { hidden: true });
  const run = () => { result.hidden = false; result.textContent = S.py.run(code.value) || "(no output)"; };
  code.addEventListener("keydown", (e) => { if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); run(); } });
  panel.append(h("div", { class: "console" }, code, h("div", { class: "row" }, h("button", { class: "button small", onclick: run }, "Run"), h("span", { class: "hint" }, "Ctrl+Enter · ", h("code", {}, "net"), " is the network")), result));
}

// The state to explain when none was chosen: the second of two ("yes",
// "positive", "on"), otherwise the most likely one; never a certain one,
// which has no finite log-odds.
function defaultState(v) {
  const p = S.beliefs[v];
  const open = p.map((x, i) => i).filter((i) => p[i] > 0 && p[i] < 1);
  if (!open.length) return 0;
  if (p.length === 2) return open.includes(1) ? 1 : open[0];
  return open.reduce((a, b) => (p[b] > p[a] ? b : a));
}

function arrows(path) {
  let text = path[0];
  for (let i = 1; i < path.length; i++) {
    const forward = S.info.parents[path[i]].includes(path[i - 1]);
    text += (forward ? " → " : " ← ") + path[i];
  }
  return text;
}

function ask(text, out) {
  out.hidden = false;
  const r = call("ask", text);
  if (r.error) { out.textContent = r.error; return; }
  out.textContent = typeof r.ok === "number"
    ? r.ok.toPrecision(6)
    : r.ok.map(([label, p]) => `${label.padEnd(16)} ${p.toPrecision(6)}`).join("\n");
}

// Sharing: the URL hash holds the model (an example name or the text) and the evidence.

function encodeText(text) {
  const bytes = new TextEncoder().encode(text);
  let binary = "";
  bytes.forEach((b) => { binary += String.fromCharCode(b); });
  return btoa(binary).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}
function decodeText(data) {
  const binary = atob(data.replace(/-/g, "+").replace(/_/g, "/"));
  return new TextDecoder().decode(Uint8Array.from(binary, (c) => c.charCodeAt(0)));
}
function encodeAssignment(a) {
  return Object.entries(a).map(([v, i]) => `${encodeURIComponent(v)}:${i}`).join(",");
}
function decodeAssignment(s) {
  const out = {};
  if (!s) return out;
  for (const part of s.split(",")) {
    const k = part.lastIndexOf(":");
    if (k > 0) out[decodeURIComponent(part.slice(0, k))] = +part.slice(k + 1);
  }
  return out;
}

function shareLink() {
  const params = new URLSearchParams();
  if (S.example && S.text === $("editor").value) params.set("model", S.example);
  else params.set("bn", encodeText(S.text));
  if (Object.keys(S.evidence).length) params.set("e", encodeAssignment(S.evidence));
  if (Object.keys(S.doing).length) params.set("do", encodeAssignment(S.doing));
  if (S.focus) params.set("focus", S.focus);
  return location.href.split("#")[0] + "#" + params.toString();
}

async function openFromHash() {
  const params = new URLSearchParams(location.hash.slice(1));
  const evidence = decodeAssignment(params.get("e"));
  const doing = decodeAssignment(params.get("do"));
  const focus = params.get("focus");
  let text, example = null;
  try {
    if (params.get("bn")) text = decodeText(params.get("bn"));
    else { example = params.get("model") || "sprinkler"; text = await fetchExample(example); }
  } catch (error) {
    setStatus("Could not open the link: " + error.message, true);
    example = "sprinkler";
    text = await fetchExample(example);
  }
  $("editor").value = text;
  loadModel(text, example, evidence, doing, focus);
}

// Wiring

$("examples").addEventListener("change", (e) => { if (e.target.value) openExample(e.target.value); });
$("apply").addEventListener("click", () => loadModel($("editor").value, null, S.evidence, S.doing, S.focus));
$("editor").addEventListener("keydown", (e) => {
  if (e.key === "Enter" && (e.ctrlKey || e.metaKey)) { e.preventDefault(); $("apply").click(); }
});
$("mode-observe").addEventListener("click", () => setMode("observe"));
$("mode-do").addEventListener("click", () => setMode("do"));
$("clear").addEventListener("click", () => { S.evidence = {}; S.doing = {}; update(); });
$("download").addEventListener("click", () => {
  const a = document.createElement("a");
  a.href = URL.createObjectURL(new Blob([$("editor").value], { type: "text/plain" }));
  a.download = (S.example || "network") + ".bn";
  a.click();
});
$("share").addEventListener("click", async () => {
  const link = shareLink();
  history.replaceState(null, "", link);
  try { await navigator.clipboard.writeText(link); setStatus("Link copied: it holds the network and the evidence.", false); }
  catch { setStatus("The link is in the address bar.", false); }
});
$("file").addEventListener("change", async (e) => {
  const file = e.target.files[0];
  if (!file) return;
  let text = await file.text();
  if (file.name.toLowerCase().endsWith(".bif")) {
    const r = call("bif_to_bn", text);
    if (r.error) { setStatus(r.error, true); return; }
    text = r.ok;
  }
  $("editor").value = text;
  loadModel(text, null, {}, {}, null);
  e.target.value = "";
});

let resizeTimer = null;
window.addEventListener("resize", () => {
  clearTimeout(resizeTimer);
  resizeTimer = setTimeout(() => { if (S.info && S.beliefs) render(); }, 100);
});

const MODE_NOTES = {
  observe: "Observe: you saw it, so everything it tells you about updates.",
  do: "Intervene: you made it so. Only what it causes changes; its causes don't.",
};

// What the dashed outlines show: the clicks with seen and set swapped.
function otherKind() {
  const seen = Object.keys(S.evidence).length, set = Object.keys(S.doing).length;
  return seen && !set ? "as-do" : set && !seen ? "as-seen" : "swapped";
}
function otherLabel() {
  return { "as-do": "if intervened instead", "as-seen": "if observed instead", swapped: "with seen and set swapped" }[otherKind()];
}

function renderModeNote() {
  const note = $("mode-note");
  const clicked = [...Object.keys(S.evidence), ...Object.keys(S.doing)];
  if (!clicked.length || !S.beliefs) {
    note.textContent = MODE_NOTES[S.mode] + " Click a state to try it.";
    return;
  }
  if (!S.other) {
    note.textContent = MODE_NOTES[S.mode] + " (The other mode would be impossible here, so there is nothing to compare.)";
    return;
  }
  const differs = S.info.variables.some((v) => S.beliefs[v].some((p, i) => Math.abs(p - S.other[v][i]) > 0.0005));
  if (differs) {
    const legend = { "as-do": "Dashed outlines: what Intervene would show.", "as-seen": "Dashed outlines: what Observe would show.",
                     swapped: "Dashed outlines: with seen and set swapped." }[otherKind()];
    note.textContent = MODE_NOTES[S.mode] + " " + legend;
    return;
  }
  const roots = clicked.filter((v) => !S.info.parents[v].length);
  note.textContent = roots.length === clicked.length
    ? `Same answer either way: ${roots.join(" and ")} ${roots.length > 1 ? "have" : "has"} no causes in this network, so seeing and setting agree. Try a variable with arrows into it.`
    : "Same answer either way here: what causes the clicked variables doesn't affect anything else shown.";
}

// Switching the mode also switches what is already clicked, so one click
// compares seeing with setting.
function setMode(mode) {
  if (S.info && S.beliefs && mode !== S.mode) {
    const before = [S.evidence, S.doing];
    const all = { ...S.evidence, ...S.doing };
    [S.evidence, S.doing] = mode === "do" ? [{}, all] : [all, {}];
    if (!update()) {
      const message = $("status").textContent;
      [S.evidence, S.doing] = before;
      update();
      setStatus(message + " — so the clicks stay as they were.", true);
    }
  }
  S.mode = mode;
  $("mode-observe").classList.toggle("on", mode === "observe");
  $("mode-do").classList.toggle("on", mode === "do");
  $("mode-do").classList.toggle("do", mode === "do");
  renderModeNote();
  if (S.info && S.beliefs) render();
}

// Flip one clicked variable between seen and set.
function flip(v, isDo) {
  const before = [{ ...S.evidence }, { ...S.doing }];
  const [from, to] = isDo ? [S.doing, S.evidence] : [S.evidence, S.doing];
  to[v] = from[v];
  delete from[v];
  if (!update()) {
    const message = $("status").textContent;
    [S.evidence, S.doing] = before;
    update();
    setStatus(message + " — that click was undone.", true);
  }
}
renderModeNote();

boot();
