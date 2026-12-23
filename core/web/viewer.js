"use strict";

const $ = id => document.getElementById(id);
const canvas = $("graph");
const context = canvas.getContext("2d");
const fields = ["bridge_type", "component", "material", "defect", "condition", "repair_plan"];
const labels = ["Bridge type", "Component", "Material", "Defect", "Condition", "Repair plan"];
const colors = ["#845ec2", "#d65db1", "#ff6f91", "#ff9671", "#ffc75f", "#f9f871"];
const links = ["", "has", "uses", "risk", "level", "plan"];
let cards = [], english = {}, filtered = [], selection = [], nodes = [];
let current = 0, hovered;
let zoom = 1, fit = 1, offsetX = 0, offsetY = 0;

function element(tag, text, className) {
  const el = document.createElement(tag);
  if (className) el.className = className;
  el.textContent = text;
  return el;
}

function display(value) {
  const title = value.split("\n")[0].trim();
  return english[value] || english[title] || title;
}

function sources(card) {
  return [card.source, ...(card.source.evidence || [])];
}

labels.forEach((name, i) => {
  const item = element("span", name);
  item.style.setProperty("--dot", colors[i]);
  $("legend").append(item);
});

// Only merge identical prefixes. Equal materials on different components must stay separate.
function layout() {
  nodes = [];
  const aspect = Math.max(1, Math.min(1.85, canvas.clientWidth / canvas.clientHeight));
  function branch(rows, depth, angle, span, parent) {
    const title = display(rows[0][fields[depth]]);
    const active = rows.includes(selection[current]);
    let radius = Math.min(60, 22 + Math.sqrt(rows.length) * 6);
    if (active) radius = 72;
    if (!depth) radius = 100;

    // Start high-fanout branches closer to the bridge, leaving space for their leaves.
    let distance = rows.length > 2 ? 110 + depth * 135 : 270 + depth * 111;
    distance += Math.sin(nodes.length * 39.2) * 15;
    const x = depth ? distance * Math.cos(angle) * aspect : 0;
    const y = depth ? distance * Math.sin(angle) : 0;
    const node = {rows, depth, parent, title, active, radius, x, y, anchorX: x, anchorY: y};
    nodes.push(node);
    if (depth === fields.length - 1) return;

    const groups = new Map();
    for (const card of rows) {
      const key = depth >= 3 ? card.id : card[fields[depth + 1]];
      if (!groups.has(key)) groups.set(key, []);
      groups.get(key).push(card);
    }
    let branches = [...groups.values()];
    const weight = group => group.length ** 0.8;
    if (!depth) {
      // Distribute the largest components around the centre rather than stacking them together.
      const sectors = [[], [], [], []];
      const loads = [0, 0, 0, 0];
      for (const group of branches.sort((a, b) => b.length - a.length)) {
        const index = loads.indexOf(Math.min(...loads));
        loads[index] += weight(group);
        sectors[index].push(group);
      }
      branches = [...sectors[0], ...sectors[2], ...sectors[1], ...sectors[3]];
    }
    const unit = span / branches.reduce((sum, group) => sum + weight(group), 0);
    let left = depth ? angle - span / 2 : -unit * weight(branches[0]) / 2;
    for (const group of branches) {
      const width = unit * weight(group);
      branch(group, depth + 1, left + width / 2, Math.min(width, Math.PI * 0.76), node);
      left += width;
    }
  }
  if (!filtered.length) return;
  branch(filtered, 0, 0, 2 * Math.PI, null);

  // Resolve collisions around the radial anchors, including the enlarged selected path.
  for (let pass = 0; pass < 55; pass++) {
    // Keep the selected arrows clear by moving nearby circles perpendicular to each edge.
    for (const node of nodes) {
      const start = node.parent;
      if (!node.active || !start) continue;
      const dx = node.x - start.x, dy = node.y - start.y;
      const length = Math.hypot(dx, dy);
      for (const other of nodes) {
        if (other.active) continue;
        const x = other.x - start.x, y = other.y - start.y;
        const along = (dx * x + dy * y) / length;
        if (along <= 0 || along >= length) continue;
        const across = (dx * y - dy * x) / length;
        const space = other.radius + 13 - Math.abs(across);
        if (space <= 0) continue;
        const push = (across < 0 ? -space : space) / length;
        other.x -= dy * push;
        other.y += dx * push;
      }
    }
    for (let i = 1; i < nodes.length; i++) {
      const node = nodes[i];
      node.x += (node.anchorX - node.x) * 0.02;
      node.y += (node.anchorY - node.y) * 0.02;
      for (let j = 0; j < i; j++) {
        const other = nodes[j];
        const dx = node.x - other.x, dy = node.y - other.y;
        const squared = dx * dx + dy * dy;
        const gap = node.radius + other.radius + 14;
        if (squared > gap * gap || !squared) continue;
        const shift = (gap / Math.sqrt(squared) - 1) / 2;
        node.x += dx * shift;
        node.y += dy * shift;
        other.x -= dx * shift;
        other.y -= dy * shift;
      }
    }
  }
}

function fitView() {
  zoom = 1;
  if (nodes.length) {
    const bounds = axis => [
      Math.min(...nodes.map(n => n[axis] - n.radius)),
      Math.max(...nodes.map(n => n[axis] + n.radius)),
    ];
    const [left, right] = bounds("x");
    const [top, bottom] = bounds("y");
    const width = Math.max(1, canvas.clientWidth - 36);
    const height = Math.max(1, canvas.clientHeight - 30);
    fit = Math.min(width / (right - left), height / (bottom - top));
    offsetX = (canvas.clientWidth - (left + right) * fit) / 2;
    offsetY = (canvas.clientHeight - (top + bottom) * fit) / 2;
  }
  draw();
}

function edge(node) {
  const {parent, active} = node;
  const angle = Math.atan2(node.y - parent.y, node.x - parent.x);
  const length = Math.hypot(node.x - parent.x, node.y - parent.y) - node.radius;
  const scale = fit * zoom;
  const width = Math.max(0.85 / scale, 0.8) * (active ? 2 : 1);
  const arrow = Math.min(length - parent.radius, Math.max(6, (active ? 6 : 4) / scale));
  context.save();
  context.translate(parent.x, parent.y);
  context.rotate(angle);
  context.fillStyle = active ? "#492b77" : "#8391a3";
  context.fillRect(parent.radius, -width / 2, length - parent.radius - arrow * 0.75, width);
  context.beginPath();
  context.moveTo(length, 0);
  context.lineTo(length - arrow, -arrow * 0.55);
  context.lineTo(length - arrow, arrow * 0.55);
  context.fill();
  const available = (length - parent.radius - arrow) * scale;
  if ((active || scale > 1) && available > 38) {
    context.translate((length + parent.radius) / 2, 0);
    if (Math.cos(angle) < 0) context.rotate(Math.PI);
    if (scale < 1) context.scale(1 / scale, 1 / scale);
    context.font = "11px Georgia, serif";
    const label = links[node.depth];
    const textWidth = context.measureText(label).width + 6;
    context.fillStyle = "#f8fbfc";
    context.fillRect(-textWidth / 2, -7, textWidth, 14);
    context.fillStyle = active ? "#492b77" : "#49596e";
    context.fillText(label, 0, 0);
  }
  context.restore();
}

function caption(node) {
  const {x, y, title, depth, radius} = node;
  if (depth && !node.active && radius * zoom * fit < 8) return;
  const size = radius * (depth ? 0.41 : 0.33);
  context.font = (depth ? "" : "bold ") + size + "px 'Times New Roman', serif";
  context.fillStyle = depth ? "#15121a" : "white";
  const lines = [""];
  for (const word of title.split(/\s+/)) {
    const i = lines.length - 1;
    const text = (lines[i] + " " + word).trim();
    if (lines[i] && context.measureText(text).width > radius * 1.73) lines.push(word);
    else lines[i] = text;
  }
  const shown = lines.slice(0, 3);
  if (lines.length > shown.length) shown[2] += "…";
  shown.forEach((line, i) => {
    const text = line.length > 13 ? line.slice(0, 12) + "…" : line;
    context.fillText(text, x, y + (i - (shown.length - 1) / 2) * size, radius * 1.72);
  });
}

function draw() {
  $("fit").textContent = "Fit · " + Math.round(zoom * 100) + "%";
  context.setTransform(1, 0, 0, 1, 0, 0);
  context.clearRect(0, 0, canvas.width, canvas.height);
  context.scale(devicePixelRatio, devicePixelRatio);
  context.translate(offsetX, offsetY);
  context.scale(zoom * fit, zoom * fit);
  context.textAlign = "center";
  context.textBaseline = "middle";
  for (const node of nodes) if (node.parent && !node.active) edge(node);
  for (const node of nodes) if (node.parent && node.active) edge(node);
  for (const node of nodes) {
    context.beginPath();
    context.arc(node.x, node.y, node.radius, 0, Math.PI * 2);
    context.fillStyle = colors[node.depth];
    context.fill();
    if (node === hovered || (node.depth && node.active)) {
      context.lineWidth = 2 / (fit * zoom);
      context.strokeStyle = "#33224d";
      context.stroke();
    }
    caption(node);
  }
}

function showCard(index, reset = false) {
  current = index;
  const card = selection[index];
  const detail = $("detail");
  detail.replaceChildren();
  $("card").scrollTop = 0;
  $("page").textContent = card ? (index + 1) + " / " + selection.length : "";
  $("all").hidden = selection.length === filtered.length;
  $("previous").disabled = !index;
  $("next").disabled = index + 1 >= selection.length;
  if (card) {
    const path = element("div", "");
    fields.forEach((field, i) => {
      const item = element("div", "", "field");
      item.style.setProperty("--dot", colors[i]);
      item.append(element("small", labels[i]), display(card[field]));
      path.append(item);
    });
    detail.append(path);
    sources(card).forEach((source, i) => {
      const evidence = element("details", "");
      evidence.open = i === 0;
      const type = source.kind === "implemented_case" ? "Historical repair" : "Report recommendation";
      const location = source.file ? "p. " + source.page : card.id;
      evidence.append(element("summary", type + " · " + location));
      if (!i) evidence.append(element("p", card.condition + "\n" + card.repair_plan));
      if (source.file) {
        const link = element("a", "Open source PDF ↗");
        link.href = "/api/pdf?id=" + encodeURIComponent(card.id) + "&source=" + i + "#page=" + source.page;
        link.target = "_blank";
        link.rel = "noopener";
        evidence.append(element("blockquote", source.quote), link, element("small", source.file));
      }
      detail.append(evidence);
    });
  }
  layout();
  if (reset || zoom === 1) fitView();
  else draw();
}

function filterCards() {
  const search = $("search").value.toLowerCase().trim();
  filtered = cards.filter(card => card.bridge_type === $("bridge").value && (
    !search || fields.some(key => (card[key] + " " + display(card[key])).toLowerCase().includes(search)) ||
    card.id.toLowerCase().includes(search) ||
    sources(card).some(source => [source.file, source.quote].join(" ").toLowerCase().includes(search))
  ));
  $("message").textContent = search ? "No matching cards. Try a different search." : "No decision cards available.";
  $("message").hidden = filtered.length > 0;
  $("count").textContent = filtered.length + (filtered.length === 1 ? " decision card" : " decision cards");
  selection = filtered;
  showCard(0, true);
}

function magnify(factor, x = canvas.clientWidth / 2, y = canvas.clientHeight / 2) {
  const next = Math.max(0.65, Math.min(12, zoom * factor));
  offsetX = x - (x - offsetX) * next / zoom;
  offsetY = y - (y - offsetY) * next / zoom;
  zoom = next;
  $("tooltip").hidden = true;
  draw();
}

function hit(event) {
  const x = (event.offsetX - offsetX) / (zoom * fit);
  const y = (event.offsetY - offsetY) / (zoom * fit);
  return nodes.find(n => Math.hypot(n.x - x, n.y - y) <= n.radius);
}

let drag;
canvas.onpointerdown = event => {
  canvas.setPointerCapture(event.pointerId);
  drag = {x: event.clientX, y: event.clientY, left: offsetX, top: offsetY};
  $("tooltip").hidden = true;
};
canvas.onpointermove = event => {
  if (drag) {
    offsetX = drag.left + event.clientX - drag.x;
    offsetY = drag.top + event.clientY - drag.y;
    draw();
    return;
  }
  hovered = hit(event);
  const tip = $("tooltip");
  tip.hidden = !hovered;
  canvas.style.cursor = hovered ? "pointer" : "grab";
  if (hovered) {
    tip.style.left = "0px";
    tip.textContent = labels[hovered.depth] + " · " + hovered.title;
    tip.style.left = Math.min(canvas.clientWidth - tip.offsetWidth - 6, event.offsetX + 14) + "px";
    tip.style.top = Math.max(3, event.offsetY - tip.offsetHeight - 14) + "px";
  }
  draw();
};
canvas.onpointerup = event => {
  if (drag && Math.hypot(event.clientX - drag.x, event.clientY - drag.y) < 5) {
    const node = hit(event);
    if (node) {
      selection = node.rows;
      showCard(0);
      panel(false);
      if (matchMedia("(max-width: 850px)").matches) $("card").scrollIntoView({block: "start"});
    }
  }
  drag = null;
};
canvas.onpointercancel = () => { drag = null; };
canvas.onpointerleave = () => {
  $("tooltip").hidden = true;
  hovered = null;
  draw();
};
canvas.onwheel = event => {
  event.preventDefault();
  magnify(event.deltaY > 0 ? 1 / 1.15 : 1.15, event.offsetX, event.offsetY);
};
canvas.onkeydown = event => {
  if (event.key === "Home") fitView();
  else if (event.key === "+" || event.key === "=") magnify(1.3);
  else if (event.key === "-") magnify(1 / 1.3);
  else if (event.key === "ArrowUp") offsetY += 40;
  else if (event.key === "ArrowDown") offsetY -= 40;
  else if (event.key === "ArrowLeft") offsetX += 40;
  else if (event.key === "ArrowRight") offsetX -= 40;
  else return;
  event.preventDefault();
  draw();
};
$("fit").onclick = fitView;
$("in").onclick = () => magnify(1.4);
$("out").onclick = () => magnify(1 / 1.4);
$("bridge").onchange = filterCards;
$("search").oninput = filterCards;
$("previous").onclick = () => showCard(current - 1);
$("next").onclick = () => showCard(current + 1);
$("all").onclick = () => {
  const index = filtered.indexOf(selection[current]);
  selection = filtered;
  showCard(index);
};
new ResizeObserver(() => {
  canvas.width = Math.round(canvas.clientWidth * devicePixelRatio);
  canvas.height = Math.round(canvas.clientHeight * devicePixelRatio);
  layout();
  fitView();
}).observe(canvas);

function panel(ask, navigate = true) {
  $("ask").hidden = !ask;
  $("card").hidden = ask;
  document.body.classList.toggle("consulting", ask);
  $(ask ? "show-card" : "show-ask").removeAttribute("aria-current");
  $(ask ? "show-ask" : "show-card").setAttribute("aria-current", "page");
  const path = ask ? "/maintenance" : "/";
  if (navigate && location.pathname !== path) history.pushState(null, "", path);
}
for (const id of ["show-ask", "show-card"]) {
  $(id).onclick = event => {
    event.preventDefault();
    panel(id === "show-ask");
    if (id === "show-ask") $("question").focus();
  };
}
window.onpopstate = () => panel(location.pathname === "/maintenance", false);
window.onpopstate();

async function request(path, options) {
  const response = await fetch(path, options);
  const data = await response.json();
  if (!response.ok || data.error) throw new Error(data.error || response.statusText);
  return data;
}

$("consult").onsubmit = async event => {
  event.preventDefault();
  const question = $("question").value.trim();
  if (!question) return $("question").focus();
  const button = $("consult").querySelector("button");
  const answer = $("answer");
  button.disabled = true;
  $("question").readOnly = true;
  answer.textContent = "Checking decision cards…";
  try {
    const data = await request("/api/ask", {
      method: "POST",
      headers: {"Content-Type": "application/json"},
      body: JSON.stringify({question}),
    });
    answer.replaceChildren();
    for (const line of data.answer.split("\n").filter(Boolean)) {
      const tag = line.startsWith("### ") ? "h3" : line.startsWith("## ") ? "h2" : "p";
      answer.append(element(tag, line.replace(/^#{2,3} /, "").replaceAll("**", "")));
    }
  } catch (error) {
    answer.textContent = error.message;
  } finally {
    button.disabled = false;
    $("question").readOnly = false;
  }
};

request("/api/cards").then(data => {
  cards = data.cards;
  english = data.english;
  const bridges = [...new Set(cards.map(c => c.bridge_type))];
  for (const type of bridges) $("bridge").add(new Option(display(type), type));
  const cable = bridges.find(type => type === "斜拉桥" || /cable.stayed/i.test(display(type)));
  if (cable) $("bridge").value = cable;
  $("bridge").disabled = $("search").disabled = !cards.length;
  filterCards();
}).catch(error => {
  $("message").textContent = error.message;
  $("message").hidden = false;
});
