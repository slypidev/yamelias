// The editor of one workflow file: what is on disk, what was changed here, and what the server says about it.

import { useCallback, useEffect, useId, useImperativeHandle, useMemo, useRef, useState } from "react";

import { Canvas } from "./canvas.jsx";
import { CrashGuard } from "./crash.jsx";
import { Unfinished } from "./fields.jsx";
import { JobPanel, Problems, WirePanel, WorkflowPanel } from "./inspector.jsx";
import {
  badJobId, changeJob, changeSave, deleteJob, deleteWire, freeJobId, graphToSend, heightOf, isChanged, jobOfOrigin, newJob, own, placeJobs, readModel,
  renameJob, renameSave,
} from "./model.js";

const VALIDATE_AFTER = 350;
const LAYOUT_AFTER = 500;
const NO_PORTS = { inputs: [], outputs: [] };
/** Browsers only keep \n in a text box. The server puts the line endings of the file back. */
const browserText = (text) => text.replace(/\r\n?/g, "\n");
const asError = (error) => error.detail || { code: error.code || "Error", cause: error.message };
const count = (number, word) => `${number} ${word}${number === 1 ? "" : "s"}`;

/** Remember the ports of each template. A wrong workflow has outputs of unknown kind, so the last known one stays. */
function learnTemplates(known, graph) {
  const next = { ...known };
  for (const node of graph?.nodes || []) {
    if (node.kind !== "workflow") continue;
    const before = own(known, node.workflow)?.ports.outputs || [];
    const outputs = node.ports.outputs.map((port) => ({ ...port, kind: port.kind ?? before.find((old) => old.name === port.name)?.kind ?? null }));
    next[node.workflow] = { ports: { ...node.ports, outputs }, summary: node.composite_summary };
  }
  return next;
}

/** Everything that comes from one answer of the server about the file. */
function open(document) {
  const baseline = document.graph && readModel(document.graph);
  return {
    document, baseline, model: baseline, draft: null, text: browserText(document.yaml_text), preview: null, conflict: null,
    check: { valid: document.valid, errors: document.errors },
  };
}

function useEditor(api) {
  const [catalog, setCatalog] = useState(null);
  const [file, setFile] = useState(null);
  const [templates, setTemplates] = useState({});
  const [places, setPlaces] = useState({});
  const [collapsed, setCollapsed] = useState({});
  const [view, setView] = useState("canvas");
  const [epoch, setEpoch] = useState(0);
  const [chosen, setChosen] = useState(null);
  const [pick, setPick] = useState(null);
  const [busy, setBusy] = useState("Loading the workflow");
  const [isChecking, setChecking] = useState(false);
  const [notice, setNotice] = useState(null);
  const [unfinished, setUnfinished] = useState(() => new Set());

  const portsOf = useCallback((job) => (
    job.workflow === null ? catalog?.steps.find((step) => step.name === job.step) || job.ports : own(templates, job.workflow)?.ports || NO_PORTS
  ), [catalog, templates]);
  const summaryOf = useCallback((job) => own(templates, job.workflow)?.summary || null, [templates]);

  const isGraphChanged = Boolean(file?.model && isChanged(file.model, file.baseline));
  const isDirty = Boolean(file) && (file.draft !== null || isGraphChanged);
  // Timers and answers of the server need what is true when they arrive, not when they were started.
  const now = useRef({});
  now.current = { file, places, collapsed, isDirty, isGraphChanged, busy, templates };

  const reportUnfinished = useCallback((id, isOn) => setUnfinished((before) => {
    if (before.has(id) === isOn) return before;
    const after = new Set(before);
    if (isOn) after.add(id);
    else after.delete(id);
    return after;
  }), []);

  // Opening

  const show = (document, steps, before = null) => {
    const next = open(document);
    const known = learnTemplates(now.current.templates, document.graph);
    setTemplates(known);
    setFile(next);
    if (!next.model) return;
    const saved = document.layout.nodes;
    // After saving, each box stays where it was, also those that were new or had another name.
    const kept = before ? Object.fromEntries(before.model.jobs.map((job) => [job.id, { place: before.places[job.uid], isCollapsed: before.collapsed[job.uid] }])) : {};
    const folded = Object.fromEntries(next.model.jobs.map((job) => [job.uid, own(saved, job.id)?.collapsed ?? own(kept, job.id)?.isCollapsed ?? false]));
    const start = {};
    for (const job of next.model.jobs) {
      const box = own(saved, job.id);
      const place = box ? { x: box.x, y: box.y } : own(kept, job.id)?.place;
      if (place) start[job.uid] = place;
    }
    setCollapsed(folded);
    setPlaces(placeJobs(next.model, start, (job) => heightOf(
      job, job.workflow === null ? steps.steps.find((step) => step.name === job.step) || job.ports : own(known, job.workflow)?.ports || NO_PORTS,
      folded[job.uid] ? 0 : own(known, job.workflow)?.summary?.jobs.length,
    )));
  };

  const load = async () => {
    clearTimeout(layoutTimer.current);
    setBusy("Loading the workflow");
    try {
      const [steps, document] = await Promise.all([api("/api/editor/catalog"), api("/api/editor/workflow")]);
      setCatalog(steps);
      show(document, steps);
      setView((current) => (document.valid ? current : "yaml"));
      setEpoch((value) => value + 1);
      setChosen(null);
      setNotice(null);
    } catch (error) {
      setNotice({ tone: "failed", text: error.message, canRetry: true });
    } finally {
      setBusy(null);
    }
  };
  useEffect(() => { load(); }, []);

  // Checking what would be saved, a moment after each change

  useEffect(() => {
    if (!file || file.conflict) {
      setChecking(false);
      return undefined;
    }
    if (!isDirty) {
      setChecking(false);
      setFile((current) => ({ ...current, preview: null, draftGraph: null, check: { valid: current.document.valid, errors: current.document.errors } }));
      return undefined;
    }
    const { model, draft } = file;
    let isCurrent = true;
    setChecking(true);
    const timer = setTimeout(async () => {
      let check;
      let reply = {};
      try {
        reply = await api("/api/editor/validate", draft !== null ? { yaml_text: draft } : { graph: graphToSend(model, file.baseline) });
        check = { valid: reply.valid, errors: reply.errors };
      } catch (error) {
        check = { valid: false, errors: [asError(error)] };
      }
      if (!isCurrent) return;
      setChecking(false);
      setTemplates((known) => learnTemplates(known, reply.graph));
      const preview = draft === null && reply.yaml_preview ? { model, text: browserText(reply.yaml_preview) } : null;
      setFile((current) => ({ ...current, check, preview: draft === null ? preview : current.preview, draftGraph: draft === null ? null : reply.graph || null }));
    }, VALIDATE_AFTER);
    return () => {
      isCurrent = false;
      clearTimeout(timer);
    };
  }, [file?.model, file?.draft, file?.baseline, isDirty, file?.conflict]);

  // The layout goes to its own file, and never touches the YAML

  const layoutTimer = useRef(null);
  const layoutQueue = useRef(Promise.resolve());
  const hasLayout = useRef(false);

  const layoutOf = ({ file: { document, model }, places: at, collapsed: folded }, name) => {
    const nodes = { ...document.layout.nodes };
    for (const job of model.jobs) if (name(job)) nodes[name(job)] = { ...at[job.uid], collapsed: Boolean(folded[job.uid]) };
    return { ...document.layout, nodes };
  };
  const saveLayout = () => {
    hasLayout.current = true;
    clearTimeout(layoutTimer.current);
    layoutTimer.current = setTimeout(() => {
      // Until the YAML is saved, the file only knows the old names. One request at a time, so that the last one wins.
      const layout = layoutOf(now.current, (job) => job.original_id);
      layoutQueue.current = layoutQueue.current.then(async () => {
        try {
          await api("/api/editor/layout", { layout });
        } catch (error) {
          setNotice({ tone: "failed", text: `The places of the boxes were not saved. ${error.message}` });
        }
      });
    }, LAYOUT_AFTER);
  };

  // Saving

  const save = async () => {
    const { file: current, places: at, collapsed: folded } = now.current;
    clearTimeout(layoutTimer.current);
    setBusy("Saving");
    setNotice(null);
    try {
      await layoutQueue.current;
      const body = { base_revision: current.document.revision };
      if (current.draft !== null) body.yaml_text = current.draft;
      else {
        body.graph = graphToSend(current.model, current.baseline);
        if (hasLayout.current || Object.keys(current.document.layout.nodes).length) {
          const names = new Set(current.model.jobs.map((job) => job.id));
          const layout = layoutOf(now.current, (job) => job.id);
          body.layout = { ...layout, nodes: Object.fromEntries(Object.entries(layout.nodes).filter(([name]) => names.has(name))) };
        }
      }
      const document = await api("/api/editor/save", body);
      show(document, catalog, current.model && { model: current.model, places: at, collapsed: folded });
      setChosen((before) => {
        const job = before?.type === "job" && current.model?.jobs.find((item) => item.uid === before.uid);
        return job && document.graph?.nodes.some((node) => node.id === job.id) ? { type: "job", uid: job.id } : null;
      });
      setNotice({ tone: "ok", text: "Saved." });
    } catch (error) {
      if (error.status === 409) setFile((before) => ({ ...before, conflict: "refused" }));
      else {
        setFile((before) => ({ ...before, check: { valid: false, errors: [asError(error)] } }));
        setNotice({ tone: "failed", text: "Not saved. The file on disk is still the same." });
      }
    } finally {
      setBusy(null);
    }
  };

  const lastStamp = useRef(null);
  const fileTouched = async (stamp) => {
    const { file: current, busy: isBusy } = now.current;
    if (!current || isBusy || stamp === lastStamp.current) return;
    lastStamp.current = stamp;
    let isOther;
    try {
      isOther = (await api("/api/editor/workflow")).revision !== now.current.file.document.revision;
    } catch (error) {
      isOther = error.status !== 401 && error.status !== 0;
    }
    if (now.current.busy) lastStamp.current = null; // a save was going on: look again later
    else if (isOther) setFile((before) => ({ ...before, conflict: before.conflict || "noticed" }));
  };

  // Changing

  const setModel = (model) => setFile((current) => ({ ...current, model }));
  const update = (change) => setFile((current) => ({ ...current, model: change(current.model) }));
  const choose = (uid, isNew = false) => {
    setChosen(uid && { type: "job", uid });
    setPick({ uid, isNew });
  };
  const add = (kind, id) => {
    const job = newJob(id, kind);
    const model = { ...file.model, jobs: [...file.model.jobs, job] };
    setPlaces((known) => placeJobs(model, known, (item) => heightOf(item, portsOf(item), own(collapsed, item.uid) ? 0 : summaryOf(item)?.jobs.length)));
    setModel(model);
    hasLayout.current = true;
    choose(job.uid, true);
  };
  const remove = (uids, wires) => {
    const { model } = file;
    const names = model.jobs.filter((job) => uids.includes(job.uid)).map((job) => job.id);
    let next = wires.reduce(deleteWire, model);
    next = uids.reduce(deleteJob, next);
    const saves = Object.keys(model.save).length - Object.keys(next.save).length;
    setModel(next);
    setChosen(null);
    if (names.length) setNotice({ tone: "info", text: `Removed ${names.join(", ")} and its connections${saves ? `, and ${count(saves, "saved result")}` : ""}. The file changes when you save.` });
  };
  const move = (moved) => {
    setPlaces((known) => ({ ...known, ...moved }));
    saveLayout();
  };
  const toggle = (uid) => {
    setCollapsed((known) => ({ ...known, [uid]: !own(known, uid) }));
    saveLayout();
  };
  const discard = () => {
    if (!window.confirm("Discard your unsaved changes?")) return;
    setFile((current) => ({ ...open(current.document), conflict: current.conflict }));
    setEpoch((value) => value + 1);
    setChosen(null);
    setNotice(null);
  };
  /** What the YAML view shows, and what counts as not having touched it. */
  const shownText = file && (file.draft ?? (isGraphChanged ? file.preview?.text : file.text));
  const writeText = (text) => setFile((current) => {
    const untouched = isGraphChanged ? current.preview?.text : current.text;
    return { ...current, draft: text === untouched ? null : text };
  });

  return {
    catalog, file, places, collapsed, view, setView, epoch, chosen, setChosen, pick, choose, busy, isChecking, notice, setNotice, unfinished, reportUnfinished,
    portsOf, summaryOf, isDirty, isGraphChanged, load, save, fileTouched, update, setModel, add, remove, move, toggle, discard, shownText, writeText,
  };
}

function AddJob({ editor, onClose }) {
  const { catalog, file, add } = editor;
  const [kind, setKind] = useState(catalog.steps[0]?.name || "");
  const [template, setTemplate] = useState("");
  const [name, setName] = useState(null);
  const dialog = useRef(null);
  const id = useId();
  useEffect(() => dialog.current.showModal(), []);
  const isTemplate = kind === "";
  const suggested = freeJobId(file.model.jobs, isTemplate ? template.split(/[\\/]/).pop().replace(/\.ya?ml$/, "") || "nested" : kind);
  const wanted = name ?? suggested;
  const problem = badJobId(file.model.jobs, wanted, null);
  const kinds = (ports) => ports.map((port) => port.name).join(", ") || "nothing";
  const submit = (event) => {
    event.preventDefault();
    if (problem || (isTemplate && !template.trim())) return;
    add(isTemplate ? { workflow: template.trim() } : { step: kind }, wanted);
    dialog.current.close();
  };
  return (
    <dialog className="ye-dialog" ref={dialog} onClose={onClose} aria-labelledby={`${id}-title`}>
      <form onSubmit={submit}>
        <h2 id={`${id}-title`}>Add a job</h2>
        <fieldset className="ye-palette"><legend className="visually-hidden">What it does</legend>
          {catalog.steps.map((step) => (
            <label key={step.name}><input type="radio" name="kind" value={step.name} checked={kind === step.name} onChange={() => setKind(step.name)} />
              <span><strong className="mono">{step.name}</strong><span className="ye-muted">Takes {kinds(step.inputs)}. Gives {kinds(step.outputs)}.</span></span></label>
          ))}
          <label><input type="radio" name="kind" value="" checked={isTemplate} onChange={() => setKind("")} />
            <span><strong>Another workflow</strong><span className="ye-muted">Runs a template file as a single job.</span></span></label>
        </fieldset>
        {isTemplate && <div className="ye-field"><label htmlFor={`${id}-file`}>Template file, from the folder of this workflow</label>
          <input id={`${id}-file`} name="template" type="text" className="mono" required value={template} placeholder="templates/train.yml" onChange={(event) => setTemplate(event.target.value)} /></div>}
        <div className="ye-field"><label htmlFor={`${id}-name`}>Name of the job</label>
          <input id={`${id}-name`} name="job" type="text" className="mono" required value={wanted} aria-invalid={problem ? true : undefined} onChange={(event) => setName(event.target.value)} />
          {problem && <p className="ye-hint is-failed">{problem}</p>}</div>
        <div className="ye-row is-end"><button type="button" onClick={() => dialog.current.close()}>Cancel</button><button type="submit" className="primary">Add job</button></div>
      </form>
    </dialog>
  );
}

function Toolbar({ editor, onAdd }) {
  const { file, view, setView, isDirty, isChecking, busy, unfinished, save, discard, choose } = editor;
  const name = useId();
  const errors = file?.check.errors || [];
  const check = !file || file.conflict ? null : isChecking ? "Checking" : errors.length ? count(errors.length, "problem") : "Valid";
  return (
    <div className="ye-toolbar">
      <fieldset className="switch"><legend className="visually-hidden">View</legend>
        {[["canvas", "Canvas"], ["yaml", "YAML"]].map(([value, text]) => (
          <label key={value}><input type="radio" name={name} value={value} checked={view === value} onChange={() => setView(value)} /><span>{text}</span></label>
        ))}
      </fieldset>
      <button type="button" className="ye-add" disabled={!file?.model || file.draft !== null || view !== "canvas"} onClick={onAdd}>Add job</button>
      <p className="ye-status" role="status">
        <span className="ye-dirty" data-state={busy ? "busy" : isDirty ? "dirty" : "saved"}>{busy || (isDirty ? "Unsaved changes" : "Saved")}</span>
        {check && <span className={errors.length && !isChecking ? "is-failed" : check === "Valid" ? "is-ok" : "ye-muted"} data-check={isChecking ? "checking" : errors.length ? "invalid" : "valid"}>
          {errors.length && !isChecking ? <button type="button" className="link" onClick={() => choose(null)}>{check}</button> : check}</span>}
      </p>
      <div className="ye-row">
        {isDirty && <button type="button" onClick={discard} disabled={Boolean(busy)}>Discard</button>}
        <button type="button" className="primary ye-save" onClick={save} disabled={!isDirty || Boolean(busy) || unfinished.size > 0}
          title={unfinished.size ? "Finish the marked setting first." : undefined}>Save</button>
      </div>
    </div>
  );
}

function Conflict({ editor }) {
  const { file, isDirty, load } = editor;
  if (!file?.conflict) return null;
  const name = file.document.graph?.workflow_path.split(/[\\/]/).pop() || "The workflow file";
  return (
    <div className="ye-conflict" role="alert" data-conflict={file.conflict}>
      <div><strong>Disk conflict</strong>
        <p>{name} was changed on disk after you opened it, for example by an agent. {file.conflict === "refused" ? "Nothing was saved, and the changes on disk are safe. " : ""}
          {isDirty ? "Reloading discards your unsaved changes here." : "Reload to see the new version."}</p></div>
      <button type="button" className="primary" onClick={load}>Reload from disk</button>
    </div>
  );
}

function YamlView({ editor }) {
  const { file, shownText, writeText, isGraphChanged } = editor;
  const id = useId();
  const isStale = file.draft === null && isGraphChanged && file.preview?.model !== file.model;
  const cannotWrite = isStale && !editor.isChecking;
  return (
    <div className="ye-yaml">
      <label htmlFor={id}>{file.draft !== null ? "Your YAML, not saved yet" : isGraphChanged ? "The YAML that Save would write" : "The YAML on disk"}</label>
      {cannotWrite && <p className="ye-hint is-failed">The changes of the canvas cannot be written yet. Fix the problem there first.</p>}
      <textarea id={id} className="mono" spellCheck={false} wrap="off" readOnly={isStale} value={(shownText ?? file.text)} onChange={(event) => writeText(event.target.value)} />
    </div>
  );
}

/** The state lives here, outside of the guard, so that an error while drawing never loses unsaved changes. */
export function Editor({ api, ref }) {
  const editor = useEditor(api);
  const { isDirty, view, epoch } = editor;
  const latest = useRef(editor);
  latest.current = editor;
  useImperativeHandle(ref, () => ({ isDirty: () => latest.current.isDirty, fileTouched: (stamp) => latest.current.fileTouched(stamp) }), []);
  useEffect(() => {
    if (!isDirty) return undefined;
    const warn = (event) => event.preventDefault();
    window.addEventListener("beforeunload", warn);
    return () => window.removeEventListener("beforeunload", warn);
  }, [isDirty]);
  return (
    <CrashGuard resetKey={`${view}:${epoch}`} isDirty={isDirty} onYaml={() => editor.setView("yaml")} onReload={editor.load}>
      <Workspace editor={editor} />
    </CrashGuard>
  );
}

function Workspace({ editor }) {
  const { catalog, file, view, chosen, busy, notice, portsOf } = editor;
  const [isAdding, setAdding] = useState(false);
  const isReadOnly = Boolean(file && file.draft !== null);
  const draftGraph = file?.draftGraph;
  // With unsaved text, the canvas only shows it: the server writes a graph over the file, and not over that text.
  const model = useMemo(() => (isReadOnly ? draftGraph && readModel(draftGraph) : file?.model), [isReadOnly, draftGraph, file?.model]);
  const places = useMemo(() => (isReadOnly && model
    ? placeJobs(model, editor.places, (job) => heightOf(job, portsOf(job), own(editor.collapsed, job.uid) ? 0 : editor.summaryOf(job)?.jobs.length)) : editor.places), [isReadOnly, model, editor.places]);
  const job = chosen?.type === "job" && model?.jobs.find((item) => item.uid === chosen.uid);
  const errors = file?.check.errors || [];
  const problem = errors.map((error) => jobOfOrigin(model?.jobs || [], error.origin)).find(Boolean);
  const change = (next) => editor.update((current) => changeJob(current, job.uid, next));

  const panel = () => {
    if (view === "yaml" || !model || !catalog) return errors.length ? null : <p className="ye-muted">The workflow has no problems. Comments and spaces are saved as you write them.</p>;
    if (job) {
      return <JobPanel key={job.uid} {...{ job, model, catalog, portsOf, isReadOnly }} onChange={change} onRename={(id) => editor.update((current) => renameJob(current, job.uid, id))}
        onDelete={() => editor.remove([job.uid], [])} onBack={() => editor.choose(null)} />;
    }
    if (chosen?.type === "wire") return <WirePanel {...{ wire: chosen.wire, model, isReadOnly }} onDelete={() => editor.remove([], [chosen.wire])} onBack={() => editor.choose(null)} />;
    return <WorkflowPanel graph={draftGraph && isReadOnly ? draftGraph : file.document.graph} {...{ model, portsOf, isReadOnly }}
      onSave={(save) => editor.update((current) => changeSave(current, save))} onRenameSave={(old, name) => editor.update((current) => renameSave(current, old, name))} onPick={(uid) => editor.choose(uid)} />;
  };

  return (
    <Unfinished.Provider value={editor.reportUnfinished}>
      <Toolbar editor={editor} onAdd={() => setAdding(true)} />
      <Conflict editor={editor} />
      {notice && (
        <div className={`ye-notice is-${notice.tone}`} role={notice.tone === "failed" ? "alert" : "status"}>
          <p>{notice.text}</p>
          {notice.canRetry && <button type="button" onClick={editor.load}>Try again</button>}
          <button type="button" onClick={() => editor.setNotice(null)}>Dismiss</button>
        </div>
      )}
      {file && catalog && (
        // Nothing changes while the server writes the file.
        <div className="ye-body" inert={Boolean(busy)}>
          <section className="ye-main" aria-label={view === "canvas" ? "Diagram" : "YAML"}>
            {view === "yaml" ? <YamlView editor={editor} /> : model ? (
              <>
                {isReadOnly && <p className="ye-hint ye-readonly">This is your unsaved YAML. Save or discard it to change the diagram.</p>}
                <Canvas key={`${editor.epoch}:${isReadOnly}`} {...{ model, places, chosen, isReadOnly, portsOf }} collapsed={editor.collapsed} summaryOf={editor.summaryOf} problemUid={problem?.uid}
                  listKinds={catalog.list_port_item_kinds} pick={editor.pick} onChoose={editor.setChosen} onMove={editor.move} onToggle={editor.toggle} onChange={editor.setModel} onDelete={editor.remove} />
              </>
            ) : <p className="ye-empty">The diagram appears once the YAML has no errors. Fix them in the YAML view.</p>}
          </section>
          <aside className="ye-side" aria-label="Inspector" tabIndex={-1}>
            <Problems errors={errors} jobFor={(error) => view === "canvas" && jobOfOrigin(model?.jobs || [], error.origin)} onPick={(uid) => editor.choose(uid)} />
            {panel()}
          </aside>
        </div>
      )}
      {isAdding && <AddJob editor={editor} onClose={() => setAdding(false)} />}
    </Unfinished.Provider>
  );
}
