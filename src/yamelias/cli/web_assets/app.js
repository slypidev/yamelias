// Web monitor. Every value that comes from a file is written as text, never as HTML.

const $ = (id) => document.getElementById(id);
const FINAL = new Set(["ok", "failed", "cancelled", "unreadable", "awaiting_handover"]);
const STATE_WORDS = {
  ok: "Done", cached: "Reused", running: "Running", failed: "Failed", cancelled: "Cancelled",
  queued: "Queued", pending: "Starting", skipped: "Skipped", waiting: "Not started", unreadable: "Unreadable",
  awaiting_handover: "Waiting for Colab",
};
const NODE = { width: 212, height: 56 };
const GAP = { rank: 112, lane: 22, frame: 14, title: 28 };
const ARROW = { length: 9, width: 8, stub: 14 };

const state = {
  overview: null, selected: null, run: null, graph: null, job: null, tab: "job",
  log: "stdout", collapsed: new Set(), view: { x: 0, y: 0, k: 1 }, stream: null, moved: false, busy: false,
  yamlStamp: null, knownRuns: new Set(), mode: "monitor",
};

// Small helpers

function build(namespace, tag, props, children) {
  const node = namespace ? document.createElementNS(namespace, tag) : document.createElement(tag);
  for (const [name, value] of Object.entries(props || {})) {
    if (value === null || value === undefined || value === false) continue;
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else node.setAttribute(name, value === true ? "" : value);
  }
  node.append(...children.flat().filter((child) => child !== null && child !== undefined));
  return node;
}
const h = (tag, props, ...children) => build(null, tag, props, children);
const s = (tag, props, ...children) => build("http://www.w3.org/2000/svg", tag, props, children);

const word = (status) => STATE_WORDS[status] || status;
const badge = (status) => h("span", { class: `state is-${status}` }, word(status));
const when = (text) => (text ? new Date(text).toLocaleString() : "Not yet");
const plural = (count, name) => `${count} ${name}${count === 1 ? "" : "s"}`;

function duration(seconds) {
  if (seconds === null || seconds === undefined) return "";
  if (seconds < 60) return `${Number(seconds).toFixed(1)} s`;
  const minutes = Math.floor(seconds / 60);
  return minutes < 60 ? `${minutes} min ${Math.round(seconds % 60)} s` : `${Math.floor(minutes / 60)} h ${minutes % 60} min`;
}

function fileSize(bytes) {
  return bytes < 1e6 ? `${Math.max(1, Math.round(bytes / 1e3))} kB` : `${(bytes / 1e6).toFixed(1)} MB`;
}

function cut(text, length) {
  return text.length > length ? `${text.slice(0, length - 1)}\u2026` : text;
}

/** Replace the content of a container, keeping the keyboard focus on the same control. */
function refill(container, children) {
  const active = document.activeElement;
  const key = container.contains(active) ? active.getAttribute("data-key") : null;
  container.replaceChildren(...children.flat().filter(Boolean));
  if (key) container.querySelector(`[data-key="${CSS.escape(key)}"]`)?.focus({ preventScroll: true });
}

// Talking to the server

class ApiError extends Error {
  constructor(status, error) {
    super([error.cause, error.hint].filter(Boolean).join(" "));
    this.status = status;
    this.code = error.code;
    this.detail = error;
  }
}

/** Send a file as it is, or anything else as JSON. */
async function api(path, body) {
  const file = body instanceof Blob;
  const options = body === undefined
    ? {}
    : { method: "POST", headers: { "Content-Type": file ? "application/octet-stream" : "application/json" }, body: file ? body : JSON.stringify(body) };
  let reply;
  try {
    reply = await fetch(path, options);
  } catch {
    throw new ApiError(0, { cause: "The server does not answer.", hint: "Check that it is still running." });
  }
  const data = await reply.json();
  if (!reply.ok) {
    if (reply.status === 401 && path !== "/api/auth/login") showSignIn();
    throw new ApiError(reply.status, data.error);
  }
  return data;
}

const runPath = ({ workflow, run_id: run }) => `/api/runs/${encodeURIComponent(workflow)}/${encodeURIComponent(run)}`;
const isSelected = (selection) => state.selected === selection;

function complain(error) {
  if (error.status === 401) return;
  $("message-text").textContent = error.message;
  $("message").hidden = false;
}

function connection(text) {
  if ($("connection").textContent !== text) $("connection").textContent = text;
}

// Sign in

function showSignIn() {
  closeStream();
  state.overview = null;
  $("workspace").hidden = true;
  $("editor").hidden = true;
  $("mode").hidden = true;
  $("picker").hidden = true;
  for (const id of ["run-button", "resume-button", "cancel-button"]) $(id).hidden = true;
  $("signin").hidden = false;
  connection("Signed out");
  $("token").focus();
}

$("signin-form").addEventListener("submit", async (event) => {
  event.preventDefault();
  $("signin-error").textContent = "";
  try {
    await api("/api/auth/login", { token: $("token").value.trim() });
    $("token").value = "";
    $("signin").hidden = true;
    await start();
  } catch (error) {
    $("signin-error").textContent = error.message;
  }
});

// Choosing what to watch

const allRuns = () => state.overview.workflows.flatMap((flow) => flow.runs.map((run) => ({ ...run, workflow: flow.name })));
const listed = () => allRuns().find((run) => run.workflow === state.selected?.workflow && run.run_id === state.selected?.run_id);

function firstChoice() {
  const [workflow, run] = location.hash.slice(1).split("/").map(decodeURIComponent);
  const runs = allRuns();
  const configured = state.overview.configured_workflow;
  if (configured && location.hash === "#yaml") return null;
  return runs.find((item) => item.workflow === workflow && item.run_id === run)
    || runs.find((item) => item.active)
    || (configured
      ? runs.find((item) => item.workflow === configured.name)
      : runs.sort((a, b) => (b.started_at || "").localeCompare(a.started_at || ""))[0])
    || null;
}

function renderPicker() {
  const { configured_workflow: configured, workflows } = state.overview;
  const groups = workflows.map((flow) => h("optgroup", { label: flow.name }, flow.runs.map((run) =>
    h("option", { value: JSON.stringify([flow.name, run.run_id]) }, `${run.run_id}  ${word(run.status)}`))));
  const options = configured ? [h("option", { value: "" }, `${configured.name}: workflow file`), ...groups] : groups;
  const select = $("run-select");
  const signature = options.map((option) => option.outerHTML).join();
  if (select.dataset.signature !== signature) {
    select.replaceChildren(...options);
    select.dataset.signature = signature;
  }
  select.value = state.selected ? JSON.stringify([state.selected.workflow, state.selected.run_id]) : "";
  $("picker").hidden = !options.length;
}

$("run-select").addEventListener("change", (event) => {
  const [workflow, run] = event.target.value ? JSON.parse(event.target.value) : [];
  choose(workflow ? { workflow, run_id: run } : null);
});

function rememberChoice() {
  const { selected } = state;
  history.replaceState(null, "", selected ? `#${encodeURIComponent(selected.workflow)}/${encodeURIComponent(selected.run_id)}` : "#yaml");
}

async function choose(selection) {
  closeStream();
  const selected = selection && { workflow: selection.workflow, run_id: selection.run_id };
  Object.assign(state, { selected, run: null, graph: null, job: null });
  if (state.mode === "monitor") rememberChoice();
  $("graph-empty").hidden = true;
  render();
  if (selected) openStream();
  await loadGraph();
}

async function loadGraph() {
  const { selected } = state;
  if (!selected && !state.overview.configured_workflow) {
    render();
    return;
  }
  if (!selected && state.mode === "editor") return; // the editor shows the file, and what is wrong with it
  const query = selected ? `?workflow=${encodeURIComponent(selected.workflow)}&run_id=${encodeURIComponent(selected.run_id)}` : "";
  try {
    const { workflow } = await api(`/api/workflow${query}`);
    if (!isSelected(selected)) return;
    const sig = (graph) => JSON.stringify([graph?.nodes, graph?.edges, graph?.needs, graph?.composite_groups]);
    const changed = sig(state.graph) !== sig(workflow);
    state.graph = workflow;
    $("message").hidden = true;
    render();
    if (changed) fit();
  } catch (error) {
    if (isSelected(selected)) complain(error);
  }
}

// Live updates

function closeStream() {
  state.stream?.close();
  state.stream = null;
}

function openStream() {
  closeStream();
  const { selected } = state;
  const stream = new EventSource(`${runPath(selected)}/stream`);
  let timer = null;
  let sawJobs = 0;
  const show = (run) => {
    if (state.stream !== stream && state.stream !== null) return;
    if (!isSelected(selected)) return;
    state.run = run;
    render();
    // A DAG rebuilt from events grows with them.
    const known = new Set(state.graph?.nodes.map((node) => node.job_id));
    const count = Object.keys(run.jobs).length;
    if (state.graph && count !== sawJobs && Object.keys(run.jobs).some((id) => !known.has(id))) loadGraph();
    sawJobs = count;
  };
  const refresh = async () => {
    timer = null;
    try {
      show((await api(runPath(selected))).run);
    } catch (error) {
      if (isSelected(selected)) complain(error);
    }
  };
  state.stream = stream;
  stream.addEventListener("open", () => connection("Live"));
  stream.addEventListener("snapshot", (event) => show(JSON.parse(event.data)));
  stream.addEventListener("run_event", () => { timer ??= setTimeout(refresh, 150); });
  stream.addEventListener("end", () => {
    clearTimeout(timer);
    stream.close();
    if (state.stream === stream) state.stream = null;
    connection("Connected");
    refresh();
    pollOverview();
  });
  stream.addEventListener("error", () => {
    if (state.stream !== stream) return;
    if (stream.readyState === EventSource.CLOSED) state.stream = null;
    connection("Reconnecting");
  });
}

async function pollOverview() {
  if (!$("signin").hidden) return;
  try {
    state.overview = await api("/api/overview");
    if (!state.stream) connection("Connected");
    const runs = allRuns();
    const freshActive = runs.find(
      (item) => (item.active || !FINAL.has(item.status)) && !state.knownRuns.has(`${item.workflow}/${item.run_id}`),
    );
    for (const item of runs) state.knownRuns.add(`${item.workflow}/${item.run_id}`);
    const current = listed();
    const watchingActive = Boolean(current && (current.active || !FINAL.has(current.status)));
    if (freshActive && !watchingActive) {
      await choose(freshActive);
      renderPicker();
      return;
    }
    // Somebody may have resumed this run from a terminal.
    if (current && !state.stream && (current.active || !FINAL.has(current.status))) openStream();
    const stamp = state.overview.configured_workflow?.stamp || null;
    if (stamp) editor?.fileTouched(stamp);
    if (!state.selected && stamp && stamp !== state.yamlStamp) {
      state.yamlStamp = stamp;
      await loadGraph();
    } else {
      state.yamlStamp = stamp;
    }
    renderPicker();
    renderHead();
  } catch (error) {
    if (error.status !== 401) connection("Not connected");
  }
}

// The visual editor. Its files are only loaded when somebody opens it, and it stays open behind the monitor.

let editor = null;
let editorFiles = null;

function loadEditorFiles() {
  editorFiles ??= new Promise((resolve, reject) => {
    const script = h("script", { src: "/assets/editor.js", onload: resolve, onerror: () => {
      editorFiles = null;
      script.remove();
      reject(new ApiError(0, { cause: "The editor could not be loaded.", hint: "Check that the server is still running." }));
    } });
    document.head.append(h("link", { rel: "stylesheet", href: "/assets/editor.css" }), script);
  });
  return editorFiles;
}

async function setMode(mode) {
  const isEditor = mode === "editor" && Boolean(state.overview?.configured_workflow);
  state.mode = isEditor ? "editor" : "monitor";
  document.body.dataset.mode = state.mode;
  for (const option of $("mode").querySelectorAll("input")) option.checked = option.value === state.mode;
  $("workspace").hidden = isEditor;
  $("editor").hidden = !isEditor;
  if (!isEditor) return;
  history.replaceState(null, "", "#editor");
  try {
    await loadEditorFiles();
    editor ??= window.YameliasEditor.mount($("editor"), { api });
  } catch (error) {
    complain(error);
    setMode("monitor");
  }
}

$("mode").addEventListener("change", (event) => {
  setMode(event.target.value);
  if (state.mode === "editor") return;
  rememberChoice();
  if (!state.selected) loadGraph();
});

// Actions

async function act(path, body) {
  state.busy = true;
  renderHead();
  try {
    $("message").hidden = true;
    return await api(path, body);
  } catch (error) {
    if (error.code === "YAM-RUN-018" && confirm(`${error.message}\n\nResume it anyway?`)) return await act(path, { force: true });
    complain(error);
    return null;
  } finally {
    state.busy = false;
    renderHead();
  }
}

$("run-button").addEventListener("click", async () => {
  if (editor?.isDirty() && !confirm("The editor has unsaved changes. Run the workflow as it is on disk?")) return;
  const run = await act("/api/workflows/run", {});
  if (!run) return;
  await pollOverview();
  setMode("monitor");
  await choose(run);
  renderPicker();
});
$("resume-button").addEventListener("click", async () => {
  const { selected } = state;
  if (await act(`${runPath(selected)}/resume`, {}) && isSelected(selected)) {
    openStream();
    await pollOverview();
  }
});
$("cancel-button").addEventListener("click", async () => {
  if (await act(`${runPath(state.selected)}/cancel`, {})) connection("Cancelling");
});
$("message-close").addEventListener("click", () => { $("message").hidden = true; });

// Header of the diagram

function renderHead() {
  if (!state.overview) return;
  const { run, selected, graph } = state;
  const configured = state.overview.configured_workflow;
  const active = Boolean(run?.active);
  $("run-button").hidden = !configured || Boolean(graph?.is_template);
  $("resume-button").hidden = !run || active;
  $("cancel-button").hidden = !active;
  for (const id of ["run-button", "resume-button", "cancel-button"]) $(id).disabled = state.busy;

  $("graph-title").textContent = selected?.workflow || configured?.name || "No workflow yet";
  const summary = $("graph-summary");
  if (run) {
    const detached = !active && ["running", "pending"].includes(run.status);
    const done = (run.counts.ok || 0) + (run.counts.cached || 0);
    const total = Math.max(graph?.nodes.length || 0, Object.keys(run.jobs).length);
    summary.replaceChildren(
      h("span", { class: `state is-${run.status}` }, detached ? "Running elsewhere, or interrupted" : word(run.status)),
      `, ${done} of ${plural(total, "job")} done. `,
      h("span", { class: "mono" }, run.run_id),
    );
  } else {
    summary.textContent = selected ? "Loading the run" : graph ? `${plural(graph.nodes.length, "job")}, not started` : "";
  }
  $("graph-notice").textContent = graph?.notice || "";
  $("graph-notice").hidden = !graph?.notice;
  const nothing = !selected && !configured;
  $("graph-empty").hidden = !nothing;
  $("legend").hidden = nothing;
  if (nothing) $("graph-empty").textContent = "There are no runs in this folder. Start one with yamelias run <workflow.yml>, or give this server a workflow file.";
}

// Diagram layout: each open group is laid out on its own and then placed as one box in its parent.

const statusOf = (job) => state.run?.jobs[job]?.status || (state.run && FINAL.has(state.run.status) ? "skipped" : "waiting");

function groupStatus(jobs) {
  const found = jobs.map(statusOf);
  for (const status of ["failed", "running", "cancelled", "awaiting_handover", "queued"]) if (found.includes(status)) return status;
  if (found.every((status) => status === "cached")) return "cached";
  if (found.every((status) => ["ok", "cached"].includes(status))) return "ok";
  if (found.some((status) => ["ok", "cached"].includes(status)) && !FINAL.has(state.run?.status)) return "running";
  return found.includes("skipped") ? "skipped" : "waiting";
}

/** Return the innermost group that contains every job of `jobs`, other than `self`. */
function parentGroup(jobs, groups, self) {
  let best = null;
  for (const [id, inside] of Object.entries(groups)) {
    if (id === self || (self && !self.startsWith(`${id}/`))) continue;
    if (jobs.every((job) => inside.includes(job)) && (!best || id.length > best.length)) best = id;
  }
  return best;
}

/** Give each item a rank after everything it depends on. Groups may depend on each other: the first one then wins. */
function rankItems(items, links) {
  const ranks = new Map();
  const left = new Set(items.map((item) => item.id));
  while (left.size) {
    let ready = [...left].filter((id) => !links.some(([from, to]) => to === id && left.has(from)));
    if (!ready.length) ready = [[...left][0]];
    for (const id of ready) {
      const before = links.filter(([from, to]) => to === id && ranks.has(from)).map(([from]) => ranks.get(from) + 1);
      ranks.set(id, Math.max(0, ...before));
    }
    ready.forEach((id) => left.delete(id));
  }
  return ranks;
}

/** Split the links that jump over ranks, adding empty lanes so that they do not pass behind other jobs. */
function addLanes(items, links, ranks) {
  const pairs = new Map(links.map((link) => [JSON.stringify(link), link]));
  return [...pairs].flatMap(([key, [from, to]]) => {
    const steps = [from];
    for (let rank = ranks.get(from) + 1; rank < ranks.get(to); rank += 1) {
      const lane = { id: `${key}#${rank}`, lane: key, width: 8, height: 8 };
      items.push(lane);
      ranks.set(lane.id, rank);
      steps.push(lane.id);
    }
    steps.push(to);
    return steps.slice(1).map((step, index) => [steps[index], step]);
  });
}

function placeItems(items, jumps, vertical) {
  const ranks = rankItems(items, jumps);
  const links = addLanes(items, jumps, ranks);
  const columns = [];
  for (const item of items) (columns[ranks.get(item.id)] ??= []).push(item);
  const deep = vertical ? "height" : "width";
  const wide = vertical ? "width" : "height";
  const breadth = (column) => column.reduce((sum, item) => sum + item[wide] + GAP.lane, -GAP.lane);
  const widest = Math.max(...columns.map(breadth));
  const centers = new Map();
  let depth = 0;
  columns.forEach((column) => {
    const pull = (item) => {
      const from = links.filter(([a, b]) => b === item.id && centers.has(a)).map(([a]) => centers.get(a));
      return from.length ? from.reduce((a, b) => a + b, 0) / from.length : 0;
    };
    const order = new Map(column.map((item) => [item, pull(item)]));
    column.sort((a, b) => order.get(a) - order.get(b));
    let along = (widest - breadth(column)) / 2;
    const size = Math.max(...column.map((item) => item[deep]));
    for (const item of column) {
      if (item.lane) item[deep] = size;
      const offset = depth + (size - item[deep]) / 2;
      [item.x, item.y] = vertical ? [along, offset] : [offset, along];
      item.column = { near: depth, far: depth + size };
      centers.set(item.id, along + item[wide] / 2);
      along += item[wide] + GAP.lane;
    }
    depth += size + GAP.rank;
  });
  depth -= GAP.rank;
  return vertical ? { width: widest, height: depth } : { width: depth, height: widest };
}

function layout(graph, vertical) {
  const groups = graph.composite_groups;
  const parents = new Map();
  for (const node of graph.nodes) parents.set(node.job_id, node.composite_parent);
  for (const [id, jobs] of Object.entries(groups)) parents.set(id, parentGroup(jobs, groups, id));
  const chain = (id) => {
    const path = [id];
    while (parents.get(path[0])) path.unshift(parents.get(path[0]));
    return path;
  };
  const all = [...graph.edges.map((edge) => [edge.from_job, edge.to_job]), ...graph.needs.map((edge) => [edge.from_job, edge.to_job])]
    .filter(([from, to]) => parents.has(from) && parents.has(to));

  const placeInside = (parent) => {
    const level = parent ? chain(parent).length : 0;
    const items = [...parents].filter(([, above]) => (above || null) === parent).map(([id]) => {
      const group = groups[id];
      if (!group || state.collapsed.has(id)) return { id, group, ...NODE };
      const inner = placeInside(id);
      return { id, group, open: true, inner: inner.items, width: inner.width + 2 * GAP.frame, height: inner.height + GAP.title + GAP.frame };
    });
    const names = new Set(items.map((item) => item.id));
    const links = all.map(([from, to]) => [chain(from)[level], chain(to)[level]])
      .filter(([from, to]) => from !== to && names.has(from) && names.has(to));
    return { items, ...placeItems(items, links, vertical) };
  };

  const boxes = new Map();
  const frames = [];
  const lanes = new Map();
  const columns = new Map();
  const settle = (items, dx, dy) => {
    for (const item of items) {
      const box = { ...item, x: item.x + dx, y: item.y + dy };
      const shift = vertical ? dy : dx;
      columns.set(item.id, { near: item.column.near + shift, far: item.column.far + shift });
      if (item.lane) lanes.set(item.lane, [...(lanes.get(item.lane) || []), box]);
      else if (item.open) {
        frames.push(box);
        settle(item.inner, box.x + GAP.frame, box.y + GAP.title);
      } else boxes.set(item.id, box);
    }
  };
  const root = placeInside(null);
  settle(root.items, 0, 0);
  const visible = (id) => chain(id).find((step) => boxes.has(step));
  /** Return the lanes and the columns between two boxes, which belong to the first ancestors that differ. */
  const between = (from, to) => {
    const [a, b] = [chain(from), chain(to)];
    const level = a.findIndex((id, index) => id !== b[index]);
    return {
      lanes: lanes.get(JSON.stringify([a[level], b[level]])) || [],
      leave: columns.get(a[level]).far,
      arrive: columns.get(b[level]).near,
    };
  };
  return { boxes, frames, visible, between, vertical, width: root.width, height: root.height };
}

/**
 * Draw a line from the middle of one box to the middle of another. It only bends in the space between columns,
 * so all the lines that share an end bend alike, and it is straight where it touches a box.
 */
function route(from, to, plan) {
  const { vertical } = plan;
  const point = (main, cross) => (vertical ? `${cross} ${main}` : `${main} ${cross}`);
  const side = (box) => (vertical
    ? { near: box.y, far: box.y + box.height, start: box.x, end: box.x + box.width }
    : { near: box.x, far: box.x + box.width, start: box.y, end: box.y + box.height });
  const middle = ({ start, end }) => (start + end) / 2;
  const boxes = [...plan.boxes.values()].map(side);
  const free = (near, far, cross) => !boxes.some((box) => box.near < far && box.far > near && box.start <= cross && box.end >= cross);
  const { lanes, leave, arrive } = plan.between(from, to);
  const [first, last] = [side(plan.boxes.get(from)), side(plan.boxes.get(to))];
  // Go straight to the edge of the column, unless another job of the same group is in the way.
  const out = free(first.far, leave, middle(first)) ? Math.max(leave, first.far + ARROW.stub) : first.far + ARROW.stub;
  const into = free(arrive, last.near, middle(last)) ? Math.min(arrive, last.near - ARROW.stub) : last.near - ARROW.stub;
  const stops = [...lanes.map(side), { ...last, near: into }];
  let [main, cross] = [out, middle(first)];
  let path = `M${point(first.far, cross)}L${point(main, cross)}`;
  for (const stop of stops) {
    const bend = Math.max(30, Math.abs(stop.near - main) / 2);
    const next = middle(stop);
    path += `C${point(main + bend, cross)} ${point(stop.near - bend, next)} ${point(stop.near, next)}`;
    // The arrowhead covers the rest of the way to the box.
    [main, cross] = [stop === stops.at(-1) ? last.near - ARROW.length + 1 : stop.far, next];
    path += `L${point(main, cross)}`;
  }
  return path;
}

const pressable = (work) => ({
  role: "button",
  tabindex: "0",
  onclick: () => { if (!state.moved) work(); },
  onkeydown: (event) => {
    if (event.key !== "Enter" && event.key !== " ") return;
    event.preventDefault();
    work();
  },
});

function toggleGroup(id) {
  if (!state.collapsed.delete(id)) state.collapsed.add(id);
  renderGraph();
  fit();
}

function drawNode(box, nodes) {
  const status = box.group ? groupStatus(box.group) : statusOf(box.id);
  const detail = box.group ? plural(box.group.length, "job") : nodes.get(box.id).step || "";
  const name = box.id.split("[")[0].split("/").pop() + (box.id.includes("[") ? box.id.slice(box.id.indexOf("[")) : "");
  const label = `${box.id}, ${detail}, ${word(status)}${box.group ? ", closed group" : ""}`;
  return s("g", {
    class: `node is-${status}${state.job === box.id ? " selected" : ""}`, transform: `translate(${box.x} ${box.y})`,
    "aria-label": label, "data-key": `node:${box.id}`,
    ...pressable(() => (box.group ? toggleGroup(box.id) : pickJob(box.id))),
  },
  s("title", {}, label),
  box.group && s("rect", { class: "stack", x: 5, y: 5, width: box.width, height: box.height, rx: 4 }),
  s("rect", { class: "box", width: box.width, height: box.height, rx: 4 }),
  s("circle", { class: "dot", cx: 15, cy: 19, r: 4 }),
  s("text", { class: "name", x: 27, y: 23 }, cut(box.group ? `+ ${name}` : name, 22)),
  s("text", { x: 27, y: 43 }, cut(detail, 14)),
  s("text", { class: "state", x: box.width - 10, y: 43, "text-anchor": "end" }, word(status)));
}

const drawFrame = ({ x, y, width, height }) => s("rect", { class: "frame", x, y, width, height, rx: 6 });

function drawFrameTitle(frame) {
  const name = cut(frame.id.split("/").pop(), Math.floor(frame.width / 8) - 4);
  return s("g", {
    class: "frame-title", transform: `translate(${frame.x} ${frame.y})`,
    "aria-expanded": "true", "aria-label": `${frame.id}, close this group`, "data-key": `node:${frame.id}`,
    ...pressable(() => toggleGroup(frame.id)),
  },
  s("rect", { width: frame.width, height: GAP.title, fill: "transparent" }),
  s("text", { class: "name", x: GAP.frame, y: 19 }, `- ${name}`));
}

function drawEdges(graph, plan, focus) {
  const drawn = new Map();
  const add = (edge, order) => {
    const from = plan.visible(edge.from_job);
    const to = plan.visible(edge.to_job);
    if (!from || !to || from === to) return;
    const key = JSON.stringify([from, to]);
    const known = drawn.get(key) || { from, to, order, labels: [] };
    if (!order) known.labels.push(edge.input ? `${edge.output} to ${edge.input}` : edge.output);
    known.order &&= order;
    drawn.set(key, known);
  };
  graph.edges.forEach((edge) => add(edge, false));
  graph.needs.forEach((edge) => add(edge, true));
  const draw = (near) => [...drawn.values()].filter(({ from, to }) => [from, to].includes(focus) === near)
    .map(({ from, to, order, labels }) => s("path", {
      class: `edge${order ? " order" : ""}${near ? " near" : ""}`,
      d: route(from, to, plan), "marker-end": near ? "url(#arrow-near)" : "url(#arrow)",
    }, s("title", {}, `${from} to ${to}: ${order ? "order only" : labels.join(", ")}`)));
  // Fade the other lines as one group: faded one by one, they add up where they overlap.
  return [s("g", { class: focus ? "faded" : null }, draw(false)), s("g", {}, draw(true))];
}

let plan = null;

function renderGraph() {
  const { graph } = state;
  const dag = $("dag");
  if (!graph?.nodes.length) {
    plan = null;
    dag.replaceChildren();
    return;
  }
  // Use the direction that needs less shrinking.
  const [across, down] = [layout(graph, false), layout(graph, true)];
  plan = scaleFor(down) > scaleFor(across) ? down : across;
  const nodes = new Map(graph.nodes.map((node) => [node.job_id, node]));
  const marker = (id, kind) => s("marker", {
    id, refX: 1, refY: ARROW.width / 2, markerWidth: ARROW.length, markerHeight: ARROW.width, markerUnits: "userSpaceOnUse", orient: "auto",
  }, s("path", { class: kind, d: `M0 0L${ARROW.length} ${ARROW.width / 2}L0 ${ARROW.width}Z` }));
  refill(dag, [
    s("defs", {}, marker("arrow", "arrow"), marker("arrow-near", "arrow near")),
    s("g", { id: "scene" }, plan.frames.map(drawFrame), drawEdges(graph, plan, state.job && plan.visible(state.job)), plan.frames.map(drawFrameTitle), [...plan.boxes.values()].map((box) => drawNode(box, nodes))),
  ]);
  applyView();
}

function applyView() {
  const { x, y, k } = state.view;
  $("scene")?.setAttribute("transform", `translate(${x} ${y}) scale(${k})`);
}

function scaleFor({ width, height }) {
  const margin = 40;
  return Math.max(0.05, Math.min(1, ($("dag").clientWidth - margin) / width, ($("dag").clientHeight - margin) / height));
}

function fit() {
  const { clientWidth: width, clientHeight: height } = $("dag");
  if (!plan || !width || !height) return;
  const k = scaleFor(plan);
  state.view = { k, x: (width - plan.width * k) / 2, y: (height - plan.height * k) / 2 };
  applyView();
}

function zoom(factor, x = $("dag").clientWidth / 2, y = $("dag").clientHeight / 2) {
  const { view } = state;
  const k = Math.min(2.5, Math.max(0.05, view.k * factor));
  state.view = { k, x: x - ((x - view.x) * k) / view.k, y: y - ((y - view.y) * k) / view.k };
  applyView();
}

function listenToCanvas() {
  const canvas = $("dag");
  let last = null;
  let start = null;
  $("zoom-in").addEventListener("click", () => zoom(1.25));
  $("zoom-out").addEventListener("click", () => zoom(0.8));
  $("zoom-fit").addEventListener("click", fit);
  canvas.addEventListener("wheel", (event) => {
    event.preventDefault();
    const box = canvas.getBoundingClientRect();
    zoom(Math.exp(-Math.max(-60, Math.min(60, event.deltaY)) / 250), event.clientX - box.left, event.clientY - box.top);
  }, { passive: false });
  canvas.addEventListener("pointerdown", (event) => {
    if (event.button) return;
    start = last = [event.clientX, event.clientY];
    state.moved = false;
  });
  window.addEventListener("pointermove", (event) => {
    if (!last) return;
    // A shaky click is still a click.
    if (!state.moved && Math.hypot(event.clientX - start[0], event.clientY - start[1]) < 5) return;
    state.moved = true;
    canvas.classList.add("panning");
    state.view.x += event.clientX - last[0];
    state.view.y += event.clientY - last[1];
    last = [event.clientX, event.clientY];
    applyView();
  });
  for (const name of ["pointerup", "pointercancel"]) {
    window.addEventListener(name, () => {
      last = null;
      canvas.classList.remove("panning");
    });
  }
  let size = "";
  new ResizeObserver(() => {
    const now = `${canvas.clientWidth}x${canvas.clientHeight}`;
    if (now === size) return;
    size = now;
    renderGraph();
    fit();
  }).observe(canvas);
}

// Inspector

function pickJob(job) {
  state.job = job;
  if (!["job", "logs"].includes(state.tab)) state.tab = "job";
  render();
  if (state.tab === "logs") loadLogs();
}

const jobLink = (job) => h("button", { class: "link mono", type: "button", "data-key": `job:${job}`, onclick: () => pickJob(job) }, job);
const empty = (text) => h("p", { class: "empty" }, text);

function table(columns, rows) {
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, columns.map((name) => h("th", { scope: "col" }, name)))),
    h("tbody", {}, rows.map((cells) => h("tr", {}, cells.map((cell) => h("td", {}, cell)))))));
}

function facts(pairs) {
  return h("dl", { class: "facts" }, pairs.filter(([, value]) => value !== null && value !== undefined && value !== "")
    .flatMap(([name, value]) => [h("dt", {}, name), h("dd", {}, value)]));
}

function problem(error) {
  return h("section", { class: "problem" },
    h("h3", {}, h("code", {}, error.code || "Error"), error.origin ? ` at ${error.origin}` : ""),
    h("p", {}, error.cause || ""),
    error.hint && h("p", {}, h("strong", {}, "What to do: "), error.hint));
}

function outputText(value) {
  return typeof value === "string" ? value : JSON.stringify(value);
}

function allJobsPanel() {
  const { run, graph } = state;
  const ids = [...new Set([...(graph?.nodes.map((node) => node.job_id) || []), ...Object.keys(run?.jobs || {})])];
  if (!ids.length) return [empty(state.selected ? "Loading the jobs." : "Choose a run to see its jobs.")];
  const steps = new Map(graph?.nodes.map((node) => [node.job_id, node.step]));
  const general = (run?.errors || []).filter((error) => !error.job_id);
  const saves = Object.entries(graph?.save_targets || {});
  return [
    general.map(problem),
    table(["Job", "Step", "State", "Time"], ids.map((id) => {
      const job = run?.jobs[id];
      return [jobLink(id), job?.step || steps.get(id) || "", badge(statusOf(id)), duration(job?.duration_seconds)];
    })),
    saves.length ? h("h2", {}, "Saved results") : null,
    saves.length ? table(["Name", "From", "Storage"], saves.map(([name, rule]) => [name, `${rule.from_job}, ${rule.output}`, rule.to])) : null,
  ];
}

// Colab free: a person carries the bundle there and the results back. The chosen file survives a redraw of the panel.
const handover = { key: null, file: null, sending: false };

async function uploadResults() {
  const { selected, job } = state;
  handover.sending = true;
  renderPanel();
  const reply = await act(`${runPath(selected)}/jobs/${encodeURIComponent(job)}/colab-results`, handover.file);
  Object.assign(handover, { sending: false, file: reply ? null : handover.file });
  if (isSelected(selected)) openStream();
}

function colabPanel(job) {
  const key = JSON.stringify([state.selected, state.job]);
  if (handover.key !== key && !handover.sending) Object.assign(handover, { key, file: null });
  const { file, sending } = handover;
  const send = h("button", { type: "button", "data-key": "colab-upload", disabled: !file || sending, onclick: uploadResults },
    sending ? "Uploading" : "Upload Colab results");
  return h("section", {},
    h("h3", {}, "Run it on Colab"),
    h("p", {}, "Extract ", h("code", {}, job.colab_notebook), " from the bundle, open it in Google Colab and choose Run all. Then upload its results here, and resume the run."),
    h("p", {}, h("a", { href: `${runPath(state.selected)}/jobs/${encodeURIComponent(state.job)}/colab-bundle`, download: "colab_bundle.tar.gz", "data-key": "colab-bundle" }, "Download Colab bundle")),
    h("p", {}, h("label", {}, "Results file ", h("input", {
      type: "file", accept: ".gz,.zip", "data-key": "colab-file", disabled: sending,
      onchange: (event) => { handover.file = event.target.files[0] || null; renderPanel(); },
    }))),
    file && h("p", {}, `Chosen: ${file.name} (${fileSize(file.size)})`),
    send);
}

function jobPanel() {
  const { run, graph, job: id } = state;
  if (!id) return allJobsPanel();
  const node = graph?.nodes.find((item) => item.job_id === id);
  const job = run?.jobs[id];
  const outputs = Object.entries(job?.outputs || {});
  const linked = (edges, own, other, text) => edges.filter((edge) => edge[own] === id)
    .map((edge) => h("div", {}, jobLink(edge[other]), text(edge)));
  const from = [
    ...linked(graph?.edges || [], "to_job", "from_job", (edge) => ` ${edge.output}`),
    ...linked(graph?.needs || [], "to_job", "from_job", () => " order only"),
  ];
  return [
    h("button", { class: "link", type: "button", "data-key": "all-jobs", onclick: () => { state.job = null; render(); } }, "All jobs"),
    h("h2", { class: "mono" }, id),
    job?.error && problem(job.error),
    job?.colab_bundle_available && colabPanel(job),
    facts([
      ["State", badge(statusOf(id))],
      ["Step", job?.step || node?.step],
      ["Runs on", node?.runs_on],
      ["Attempt", job?.attempt || null],
      ["Started", job?.started_at && when(job.started_at)],
      ["Finished", job?.finished_at && when(job.finished_at)],
      ["Time", duration(job?.duration_seconds)],
      ["Reason", job?.reason],
      ["Private data", node?.tainted ? (node.private ? "Reads private files" : "Receives private data from another job") : node?.tainted === false ? "No" : null],
      ["Samples", node?.redact_samples ? "Hidden in its reports" : null],
      ["Waits for", from.length ? from : null],
      ["Cache key", job?.cache_key && h("code", {}, job.cache_key)],
    ]),
    outputs.length ? h("h3", {}, "Outputs") : null,
    outputs.length ? facts(outputs.map(([name, value]) => [name, h("code", {}, outputText(value))])) : null,
    job && h("button", { type: "button", "data-key": "see-logs", onclick: () => showTab("logs") }, "See its logs"),
  ];
}

function hash(text) {
  if (!text) return "Pending";
  const button = h("button", { class: "link mono", type: "button", title: text, "aria-label": `SHA-256 ${text}` }, text.slice(0, 12));
  button.addEventListener("click", () => { button.textContent = button.textContent.length > 12 ? text.slice(0, 12) : text; });
  return h("div", { class: "hash" }, button);
}

function transfersPanel() {
  const rows = state.run?.transfers || [];
  if (!rows.length) return [empty("Nothing has moved between jobs yet.")];
  const tainted = new Map(state.graph?.nodes.map((node) => [node.job_id, node.tainted]));
  const words = { transferring: "On its way", arrived_local: "Arrived", arrived: "Arrived", cache_hit: "Already there" };
  return [table(["Output", "To", "SHA-256", "Private", "State"], rows.map((row) => {
    const secret = row.tainted ?? tainted.get(row.from_job);
    return [
      h("div", {}, jobLink(row.from_job), h("div", {}, row.output)), jobLink(row.to_job), hash(row.sha256),
      secret === true ? "Yes" : secret === false ? "No" : "Unknown", words[row.status] || row.status,
    ];
  }))];
}

const logs = { key: null, data: null, error: null };

async function loadLogs() {
  const { selected, job } = state;
  if (!selected || !job || state.tab !== "logs") return;
  const key = JSON.stringify([selected, job]);
  let result;
  try {
    result = { key, data: await api(`${runPath(selected)}/jobs/${encodeURIComponent(job)}/logs`), error: null };
  } catch (error) {
    result = { key, data: null, error };
  }
  if (!isSelected(selected) || state.job !== job) return;
  Object.assign(logs, result);
  if (state.tab === "logs") renderPanel();
}

function logText() {
  if (logs.key !== JSON.stringify([state.selected, state.job])) return "Loading";
  if (logs.error) return logs.error.message;
  const other = state.log === "stdout" ? "stderr" : "stdout";
  return logs.data[state.log].text || `Nothing in ${state.log}.${logs.data[other].text ? ` ${other} has text.` : ""}`;
}

function logsPanel() {
  const ids = Object.keys(state.run?.jobs || {});
  if (!ids.length) return [empty("Logs appear here once a job starts.")];
  if (!ids.includes(state.job)) return [jobSelect(ids), empty("Choose a job to read its logs.")];
  const log = logs.key === JSON.stringify([state.selected, state.job]) ? logs.data?.[state.log] : null;
  return [
    h("div", { class: "log-controls" }, jobSelect(ids), h("fieldset", { class: "switch" }, h("legend", { class: "visually-hidden" }, "Log"),
      ["stdout", "stderr"].map((name) => h("label", {},
        h("input", { type: "radio", name: "log", value: name, checked: state.log === name, "data-key": `log:${name}`, onchange: () => { state.log = name; renderPanel(); } }),
        h("span", { class: "mono" }, name))))),
    log?.truncated && h("p", { class: "empty" }, `Showing the end of a ${fileSize(log.size)} file.`),
    h("pre", { class: "log" }, logText()),
  ];
}

function jobSelect(ids) {
  return h("select", {
    "aria-label": "Job", "data-key": "log-job",
    onchange: (event) => { state.job = event.target.value || null; render(); loadLogs(); },
  }, h("option", { value: "" }, "Choose a job"), ids.map((id) => h("option", { value: id, selected: id === state.job }, id)));
}

function leaderboardPanel() {
  const board = state.run?.leaderboard;
  if (!board?.rows.length) return [empty("Jobs that score models add their results here when the run ends.")];
  const columns = board.columns.filter((name) => board.rows.some((row) => row[name]));
  const cell = (name, value) => (name === "job_id" ? jobLink(value) : value !== "" && Number.isFinite(Number(value)) && String(value).includes(".") ? Number(value).toFixed(4) : value);
  return [
    table(columns.map((name) => cut(name.replaceAll("_", " ").replace(/^./, (letter) => letter.toUpperCase()), 40)), board.rows.map((row) => columns.map((name) => cell(name, row[name] ?? "")))),
    board.truncated && h("p", { class: "empty" }, `Showing the first ${board.rows.length} rows.`),
  ];
}

function reportsPanel() {
  const reports = state.run?.reports || [];
  if (!reports.length) return [empty("This run has no HTML reports yet.")];
  return [table(["Report", "Job", "Size"], reports.map((report) => {
    const filename = report.path.split("/").pop();
    const label = report.merged ? h("strong", {}, filename) : filename;
    return [
      h("button", { class: "link", type: "button", "data-key": `report:${report.path}`, onclick: () => openReport(report) }, label),
      report.job_id ? jobLink(report.job_id) : "",
      h("span", { class: "mono nowrap" }, fileSize(report.size)),
    ];
  }))];
}

function openReport(report) {
  const { workflow, run_id: run } = state.selected;
  $("report-title").textContent = report.path;
  $("report-frame").src = `/reports/${[workflow, run, ...report.path.split("/")].map(encodeURIComponent).join("/")}`;
  $("report").showModal();
}
$("report-close").addEventListener("click", () => $("report").close());
$("report").addEventListener("close", () => { $("report-frame").removeAttribute("src"); });

const PANELS = { job: jobPanel, transfers: transfersPanel, logs: logsPanel, leaderboard: leaderboardPanel, reports: reportsPanel };

function renderPanel() {
  const panel = $("panel");
  const atEnd = state.tab === "logs" && panel.scrollTop + panel.clientHeight >= panel.scrollHeight - 24;
  for (const tab of $("tabs").children) {
    const current = tab.dataset.tab === state.tab;
    tab.setAttribute("aria-selected", String(current));
    tab.tabIndex = current ? 0 : -1;
    if (current) panel.setAttribute("aria-labelledby", tab.id);
  }
  // Only the text of a growing log changes: replacing the rest would close an open list of jobs.
  const signature = JSON.stringify([state.tab, state.selected, state.job, state.log, Object.keys(state.run?.jobs || {}), logs.data?.[state.log]?.truncated]);
  const shown = panel.querySelector(".log");
  if (state.tab === "logs" && shown && panel.dataset.signature === signature) {
    const text = logText();
    if (shown.textContent !== text) shown.textContent = text;
  } else {
    refill(panel, PANELS[state.tab]());
  }
  panel.dataset.signature = signature;
  if (atEnd) panel.scrollTop = panel.scrollHeight;
}

function showTab(name) {
  state.tab = name;
  $("panel").scrollTop = 0;
  renderPanel();
  loadLogs();
}

$("tabs").addEventListener("click", (event) => {
  if (event.target.dataset.tab) showTab(event.target.dataset.tab);
});
$("tabs").addEventListener("keydown", (event) => {
  const tabs = [...$("tabs").children];
  const step = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  if (!step) return;
  const next = tabs[(tabs.indexOf(event.target) + step + tabs.length) % tabs.length];
  showTab(next.dataset.tab);
  next.focus();
});

function render() {
  renderHead();
  renderGraph();
  renderPanel();
}

// Theme

function applyTheme(theme) {
  const dark = theme ? theme === "dark" : matchMedia("(prefers-color-scheme: dark)").matches;
  if (theme) document.documentElement.dataset.theme = theme;
  $("theme-button").textContent = dark ? "Light" : "Dark";
  $("theme-button").setAttribute("aria-label", `Use the ${dark ? "light" : "dark"} theme`);
  return dark;
}

let dark = applyTheme(localStorage.getItem("yamelias-theme"));
$("theme-button").addEventListener("click", () => {
  const theme = dark ? "light" : "dark";
  localStorage.setItem("yamelias-theme", theme);
  dark = applyTheme(theme);
});

matchMedia("(prefers-color-scheme: dark)").addEventListener("change", () => {
  dark = applyTheme(localStorage.getItem("yamelias-theme"));
});

// Start

async function start() {
  try {
    state.overview = await api("/api/overview");
  } catch (error) {
    if (error.status !== 401) {
      connection("Not connected");
      complain(error);
    }
    return;
  }
  connection("Connected");
  state.yamlStamp = state.overview.configured_workflow?.stamp || null;
  state.knownRuns = new Set(allRuns().map((item) => `${item.workflow}/${item.run_id}`));
  const canEdit = Boolean(state.overview.configured_workflow);
  $("mode").hidden = false;
  $("mode-editor").querySelector("input").disabled = !canEdit;
  $("mode-editor").title = canEdit ? "" : "Start the server with a workflow file to edit it: yamelias serve workflow.yml";
  // After signing in again, the editor still has its unsaved changes.
  setMode(location.hash === "#editor" || state.mode === "editor" ? "editor" : "monitor");
  await choose(firstChoice());
  renderPicker();
}

if (new URLSearchParams(location.search).has("token")) {
  // Only a wrong token gets here: the server redirects the right one.
  history.replaceState(null, "", "/");
  $("signin-error").textContent = "That link has an old or wrong token.";
}
listenToCanvas();
setInterval(pollOverview, 1500);
setInterval(() => { if (state.run && (state.run.active || state.run.status === "running")) loadLogs(); }, 1500);
start();
