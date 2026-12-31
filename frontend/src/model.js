// The edited workflow as plain data. Nothing here knows about React or the network, so Node can test it alone.

export const JOB_FIELDS = [
  "step", "workflow", "needs", "inputs", "with_config", "matrix", "runs_on", "retries", "timeout_minutes",
  "continue_on_error", "private", "redact_samples",
];
// Inputs that also accept a producer of kind `file`. The server has the same rule in `core/workflow.py`.
export const FILE_COMPATIBLE = ["dataset", "settings", "html_report"];
const SAFE_ID = /^[A-Za-z0-9][A-Za-z0-9._-]*$/;
const NODE = { width: 248, gapX: 88, gapY: 36, header: 62, row: 26, child: 26 };

// Values

export const isObject = (value) => value !== null && typeof value === "object" && !Array.isArray(value);
export const asList = (value) => (value === null || value === undefined ? [] : Array.isArray(value) ? value : [value]);

/** Read a key that comes from a file: a job may be called `constructor`, which every object seems to have. */
export const own = (object, key) => (object && Object.hasOwn(object, key) ? object[key] : undefined);

export function same(a, b) {
  if (a === b) return true;
  if (Array.isArray(a) && Array.isArray(b)) return a.length === b.length && a.every((item, i) => same(item, b[i]));
  if (!isObject(a) || !isObject(b)) return false;
  const keys = Object.keys(a);
  return keys.length === Object.keys(b).length && keys.every((key) => Object.hasOwn(b, key) && same(a[key], b[key]));
}

/** JavaScript rounds whole numbers over 2^53, so sending one back would silently change it. */
function hasUnsafeNumber(value) {
  if (typeof value === "number") return Number.isInteger(value) && !Number.isSafeInteger(value);
  return value !== null && typeof value === "object" && Object.values(value).some(hasUnsafeNumber);
}

// References between jobs

export const isWire = (value) => isObject(value) && typeof value.from === "string" && typeof value.output === "string";
/** `train[lr=0.1]` is one cell of the matrix job `train`. */
export const jobOfRef = (ref) => ref.split("[")[0];

const renameRef = (ref, names) => {
  const job = jobOfRef(ref);
  return (names.get(job) ?? job) + ref.slice(job.length);
};
function renameWires(value, names) {
  if (Array.isArray(value)) return value.map((item) => renameWires(item, names));
  if (isWire(value)) return { ...value, from: renameRef(value.from, names) };
  return isObject(value) ? mapValues(value, (item) => renameWires(item, names)) : value;
}
const mapValues = (object, change) => Object.fromEntries(Object.entries(object).map(([key, value]) => [key, change(value)]));
const renameInJob = (job, names) => ({
  ...job, inputs: renameWires(job.inputs, names), needs: job.needs.map((need) => renameRef(need, names)),
});

// The model: {jobs, save, save_origins}. `uid` names a box while the page is open, so a rename does not lose its place.
// `save_origins` has the name in the file of each saved result, so that a renamed one keeps its place and its comments.

export function readModel(graph) {
  return {
    jobs: graph.nodes.map((node) => ({
      ...Object.fromEntries(JOB_FIELDS.map((field) => [field, node[field]])),
      uid: node.id, id: node.id, original_id: node.id, ports: node.ports,
    })),
    save: graph.save || {},
    save_origins: Object.fromEntries(Object.keys(graph.save || {}).map((name) => [name, name])),
  };
}

let created = 0;
export function newJob(id, kind) {
  created += 1;
  return {
    uid: `new:${created}`, id, original_id: null, ports: { inputs: [], outputs: [] }, step: null, workflow: null, needs: [], inputs: {},
    with_config: {}, matrix: {}, runs_on: "local", retries: 0, timeout_minutes: null, continue_on_error: false, private: false,
    redact_samples: false, ...kind,
  };
}

/** Say why a job cannot have this name, or return null. */
export function badJobId(jobs, id, uid) {
  if (!SAFE_ID.test(id) || id.includes("..")) return "Use letters, digits, dots, hyphens or underscores, starting with a letter or digit.";
  if (id === "workflow") return "\"workflow\" is reserved for the inputs of a template.";
  const other = jobs.find((job) => job.uid !== uid && job.id.toLowerCase() === id.toLowerCase());
  return other ? `There is already a job called ${other.id}.` : null;
}

export function freeJobId(jobs, wanted) {
  const base = wanted.replace(/[^A-Za-z0-9._-]+/g, "_").replace(/^[^A-Za-z0-9]+/, "").replace(/\.{2,}/g, ".") || "job";
  let id = base;
  for (let n = 2; badJobId(jobs, id, null); n += 1) id = `${base}_${n}`;
  return id;
}

export function changeJob(model, uid, change) {
  return { ...model, jobs: model.jobs.map((job) => (job.uid === uid ? { ...job, ...change } : job)) };
}

export function renameJob(model, uid, id) {
  const old = model.jobs.find((job) => job.uid === uid).id;
  const names = new Map([[old, id]]);
  return {
    ...model,
    jobs: model.jobs.map((job) => renameInJob(job.uid === uid ? { ...job, id } : job, names)),
    save: renameWires(model.save, names),
  };
}

/** Change the saved results. A new one never takes the origin of a removed one with its name. */
export function changeSave(model, save) {
  return { ...model, save, save_origins: Object.fromEntries(Object.entries(model.save_origins).filter(([name]) => Object.hasOwn(save, name))) };
}

export function renameSave(model, old, name) {
  const rename = (object) => Object.fromEntries(Object.entries(object).map(([key, value]) => [key === old ? name : key, value]));
  return { ...model, save: rename(model.save), save_origins: rename(model.save_origins) };
}

/** Remove a wire, or every wire that `drop` accepts, from the inputs of a job. */
function withoutWires(inputs, drop) {
  const kept = {};
  for (const [slot, value] of Object.entries(inputs)) {
    if (!asList(value).some((item) => isWire(item) && drop(slot, item))) kept[slot] = value;
    else if (Array.isArray(value)) {
      const rest = value.filter((item) => !(isWire(item) && drop(slot, item)));
      if (rest.length) kept[slot] = rest;
    }
  }
  return kept;
}

/** Remove a job with everything that used it. */
export function deleteJob(model, uid) {
  const { id } = model.jobs.find((job) => job.uid === uid);
  const uses = (ref) => jobOfRef(ref) === id;
  const jobs = model.jobs.filter((job) => job.uid !== uid).map((job) => ({
    ...job, inputs: withoutWires(job.inputs, (_, wire) => uses(wire.from)), needs: job.needs.filter((need) => !uses(need)),
  }));
  return changeSave({ ...model, jobs }, Object.fromEntries(Object.entries(model.save).filter(([, rule]) => !(isWire(rule) && uses(rule.from)))));
}

// Wires

/** One wire per reference. `source` and `target` are uids, and `ref` is what the YAML says. */
export function wiresOf(model) {
  const uids = new Map(model.jobs.map((job) => [job.id, job.uid]));
  const wires = new Map();
  const add = (wire) => { if (wire.source) wires.set(wire.id, wire); };
  for (const job of model.jobs) {
    for (const [slot, value] of Object.entries(job.inputs)) {
      for (const item of asList(value).filter(isWire)) {
        add({
          id: `data:${item.from}.${item.output}->${job.id}.${slot}`, kind: "data", ref: item.from, output: item.output, slot,
          source: uids.get(jobOfRef(item.from)), target: job.uid,
        });
      }
    }
    for (const need of job.needs) {
      add({ id: `order:${need}->${job.id}`, kind: "order", ref: need, source: uids.get(jobOfRef(need)), target: job.uid });
    }
  }
  return [...wires.values()];
}

export function deleteWire(model, wire) {
  const job = model.jobs.find((item) => item.uid === wire.target);
  if (!job) return model;
  return changeJob(model, wire.target, wire.kind === "order"
    ? { needs: job.needs.filter((need) => need !== wire.ref) }
    : { inputs: withoutWires(job.inputs, (slot, item) => slot === wire.slot && item.from === wire.ref && item.output === wire.output) });
}

export function isCompatible(produced, wanted, listKinds) {
  if (!produced || !wanted || produced === wanted) return true; // the server checks the kinds that are not known here
  if (listKinds[wanted]) return listKinds[wanted].includes(produced);
  return produced === "file" && FILE_COMPATIBLE.includes(wanted);
}

/** Return true when `from` already waits, directly or not, for `to`. */
function waitsFor(model, from, to) {
  const wires = wiresOf(model);
  const pending = [from];
  const seen = new Set();
  while (pending.length) {
    const uid = pending.pop();
    if (uid === to) return true;
    if (seen.has(uid)) continue;
    seen.add(uid);
    pending.push(...wires.filter((wire) => wire.target === uid).map((wire) => wire.source));
  }
  return false;
}

/** Say why two handles cannot be connected, or return null. Data uses `out:` and `in:`, order uses `done` and `needs`. */
export function whyNot(model, link, portsOf, listKinds) {
  const [source, target] = [link.source, link.target].map((uid) => model.jobs.find((job) => job.uid === uid));
  const { sourceHandle, targetHandle } = link;
  if (!source || !target || !sourceHandle || !targetHandle) return "Connect an output on the right of a job to an input on the left of another.";
  if (source === target) return "A job cannot wait for itself.";
  const isOrder = sourceHandle === "done";
  if (isOrder !== (targetHandle === "needs")) return "\"done\" only connects to \"needs\". Outputs connect to inputs.";
  if (isOrder) {
    if (target.needs.some((need) => jobOfRef(need) === source.id)) return `${target.id} already waits for ${source.id}.`;
  } else {
    const [output, slot] = [sourceHandle.slice(4), targetHandle.slice(3)];
    const [from, to] = [portsOf(source).outputs.find((port) => port.name === output), portsOf(target).inputs.find((port) => port.name === slot)];
    if (!isCompatible(from?.kind, to?.kind, listKinds)) return `${source.id}.${output} is "${from.kind}", but ${target.id}.${slot} needs "${to.kind}".`;
    const given = asList(own(target.inputs, slot));
    if (given.some((item) => isWire(item) && item.from === source.id && item.output === output)) return "They are already connected.";
    if (given.length && !listKinds[to?.kind]) return `${target.id}.${slot} takes a single value. Remove the current one first.`;
  }
  return waitsFor(model, source.uid, target.uid) ? `That would make a cycle: ${source.id} already waits for ${target.id}.` : null;
}

export function connect(model, link, portsOf, listKinds) {
  const [source, target] = [link.source, link.target].map((uid) => model.jobs.find((job) => job.uid === uid));
  if (link.sourceHandle === "done") return changeJob(model, target.uid, { needs: [...target.needs, source.id] });
  const slot = link.targetHandle.slice(3);
  const wire = { from: source.id, output: link.sourceHandle.slice(4) };
  const kind = portsOf(target).inputs.find((port) => port.name === slot)?.kind;
  const value = listKinds[kind] ? [...asList(own(target.inputs, slot)), wire] : wire;
  return changeJob(model, target.uid, { inputs: { ...target.inputs, [slot]: value } });
}

// What is sent to the server

/**
 * Return the graph to save, with only the fields that changed: the server keeps everything else as it is in the file.
 * `original_id` is always there, so that a renamed job keeps its place and its comments. `save_renames` does the same for saved results.
 */
export function graphToSend(model, baseline) {
  const names = new Map(model.jobs.filter((job) => job.original_id !== null).map((job) => [job.original_id, job.id]));
  const before = new Map(baseline.jobs.map((job) => [job.id, renameInJob(job, names)]));
  const graph = {
    nodes: model.jobs.map((job) => {
      const old = job.original_id === null ? null : before.get(job.original_id);
      const changed = JOB_FIELDS.filter((field) => !old || !same(old[field], job[field]));
      return { id: job.id, original_id: job.original_id, ...Object.fromEntries(changed.map((field) => [field, job[field]])) };
    }),
  };
  if (!same(renameWires(baseline.save, names), model.save)) {
    graph.save = model.save;
    const renames = Object.entries(model.save_origins).filter(([name, origin]) => name !== origin);
    if (renames.length) graph.save_renames = Object.fromEntries(renames);
  }
  if (hasUnsafeNumber(graph)) {
    throw new Error("A changed setting has a whole number that is too large for the browser. Change it in the YAML view.");
  }
  return graph;
}

export function isChanged(model, baseline) {
  if (model === baseline) return false;
  if (model.jobs.length !== baseline.jobs.length || !same(model.save, baseline.save)) return true;
  const before = new Map(baseline.jobs.map((job) => [job.id, job]));
  return model.jobs.some((job) => {
    const old = before.get(job.original_id);
    return !old || old.id !== job.id || JOB_FIELDS.some((field) => !same(old[field], job[field]));
  });
}

// Places

export function heightOf(job, ports, children) {
  const rows = Math.max(ports.inputs.length, ports.outputs.length) + 1;
  return NODE.header + rows * NODE.row + (children ? children * NODE.child + 34 : 0);
}

/** Keep the places that are known and find one for each other job: after what it waits for, and not over another box. */
export function placeJobs(model, known, sizeOf) {
  const wires = wiresOf(model);
  const ranks = new Map();
  const rankOf = (uid, path) => {
    if (ranks.has(uid)) return ranks.get(uid);
    if (path.has(uid)) return 0;
    const inside = new Set(path).add(uid);
    const rank = Math.max(-1, ...wires.filter((wire) => wire.target === uid).map((wire) => rankOf(wire.source, inside))) + 1;
    ranks.set(uid, rank);
    return rank;
  };
  const places = Object.fromEntries(model.jobs.filter((job) => own(known, job.uid)).map((job) => [job.uid, known[job.uid]]));
  const boxes = model.jobs.filter((job) => own(places, job.uid)).map((job) => ({ ...places[job.uid], height: sizeOf(job) }));
  for (const job of model.jobs.filter((item) => !own(places, item.uid))) {
    const [x, height] = [rankOf(job.uid, new Set()) * (NODE.width + NODE.gapX), sizeOf(job)];
    let y = 0;
    const blocker = () => boxes.find((box) => Math.abs(box.x - x) < NODE.width + 16 && y < box.y + box.height + NODE.gapY && box.y < y + height + NODE.gapY);
    for (let box = blocker(); box; box = blocker()) y = Math.round(box.y + box.height + NODE.gapY);
    places[job.uid] = { x, y };
    boxes.push({ x, y, height });
  }
  return places;
}

/**
 * Return the job that an error is about, from an origin such as `jobs.train.with.epochs`.
 * The settings of a built-in step only say `epochs`: then it is the job that has it, if there is a single one.
 */
export function jobOfOrigin(jobs, origin) {
  const found = jobs.filter((job) => {
    const start = `jobs.${job.id}`;
    return origin?.startsWith(start) && /^($|[.[/])/.test(origin.slice(start.length));
  });
  if (found.length) return found.sort((a, b) => b.id.length - a.id.length)[0];
  const path = origin?.split(".") || [];
  const holders = jobs.filter((job) => path.reduce((value, key) => value?.[key], job.with_config) !== undefined);
  return path.length && holders.length === 1 ? holders[0] : null;
}
