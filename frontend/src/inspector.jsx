// The panel next to the diagram: the settings of the chosen job, or those of the whole workflow.

import { useEffect, useId, useState } from "react";

import { Field, Fields, JsonInput, Switch, TagInput } from "./fields.jsx";
import { asList, badJobId, isObject, isWire, jobOfRef, own, whyNot } from "./model.js";
import { presetValues } from "./schema.js";

const EXECUTION = {
  runs_on: { type: "string", default: "local", description: "A machine or group of the inventory." },
  retries: { type: "integer", minimum: 0, maximum: 10, default: 0 },
  timeout_minutes: { type: "number", exclusiveMinimum: 0 },
  continue_on_error: { type: "boolean", default: false, description: "The other jobs go on if this one fails." },
  private: { type: "boolean", default: false, description: "Its data never goes to machines or folders that are not trusted." },
  redact_samples: { type: "boolean", default: false, description: "Its reports show no texts of the data." },
};
const without = (object, key) => Object.fromEntries(Object.entries(object).filter(([name]) => name !== key));

export function Problems({ errors, jobFor, onPick }) {
  if (!errors.length) return null;
  return (
    <section className="ye-problems" aria-label="Problems">
      {errors.map((error, i) => {
        const job = jobFor(error);
        return (
          <div className="problem" key={i}>
            <h3><code>{error.code || "Error"}</code>{error.origin ? ` at ${error.origin}` : ""}</h3>
            <p>{error.cause}</p>
            {error.hint && <p><strong>What to do: </strong>{error.hint}</p>}
            {job && <button type="button" className="link" onClick={() => onPick(job.uid)}>Show {job.id}</button>}
          </div>
        );
      })}
    </section>
  );
}

/** Text that is only used when the box is left or with Enter, such as a name that others refer to. */
function NameInput({ value, check, onCommit, ...rest }) {
  const [draft, setDraft] = useState(value);
  useEffect(() => setDraft(value), [value]);
  const problem = draft === value ? null : check(draft);
  const commit = () => {
    if (draft === value) return;
    if (problem) setDraft(value);
    else onCommit(draft);
  };
  return (
    <>
      <input {...rest} type="text" className="mono" value={draft} spellCheck={false} aria-invalid={problem ? true : undefined} onBlur={commit}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key === "Enter") commit();
          if (event.key === "Escape") setDraft(value);
        }} />
      {problem && <p className="ye-hint is-failed">{problem}</p>}
    </>
  );
}

function InputItem({ item, onChange, onRemove, label }) {
  if (isWire(item)) {
    return <div className="ye-item"><span>From <strong className="mono">{item.from}</strong>, <span className="mono">{item.output}</span></span><button type="button" onClick={onRemove} aria-label={`Disconnect ${item.from} ${item.output} from ${label}`}>Remove</button></div>;
  }
  const path = typeof item === "string" ? item : isObject(item) && typeof item.path === "string" ? item.path : null;
  if (path === null) {
    return (
      <div className="ye-item">
        {isObject(item) && item.from === "workflow" && typeof item.input === "string" ? <span>Input <span className="mono">{item.input}</span> of this template</span> : <JsonInput value={item} onChange={onChange} aria-label={label} />}
        <button type="button" onClick={onRemove}>Remove</button>
      </div>
    );
  }
  const isPrivate = isObject(item) && item.private === true;
  return (
    <div className="ye-item is-file">
      <input type="text" className="mono" value={path} aria-label={`File for ${label}`} placeholder="data/file.csv" spellCheck={false}
        onChange={(event) => onChange(isObject(item) ? { ...item, path: event.target.value } : event.target.value)} />
      <label className="ye-inline"><input type="checkbox" checked={isPrivate} onChange={(event) => onChange(event.target.checked ? { path, private: true } : path)} /> Private</label>
      <button type="button" onClick={onRemove} aria-label={`Remove this file from ${label}`}>Remove</button>
    </div>
  );
}

function Inputs({ job, model, portsOf, listKinds, onChange }) {
  const ports = portsOf(job).inputs;
  const extra = Object.keys(job.inputs).filter((slot) => !ports.some((port) => port.name === slot)).map((name) => ({ name, kind: null }));
  const setSlot = (slot, items, isList) => onChange({
    inputs: items.length ? { ...job.inputs, [slot]: isList ? items : items[0] } : without(job.inputs, slot),
  });
  return [...ports, ...extra].map((port) => {
    const items = asList(own(job.inputs, port.name));
    const isList = Array.isArray(own(job.inputs, port.name)) || Boolean(listKinds[port.kind]);
    const sources = model.jobs.flatMap((from) => portsOf(from).outputs.map((output) => ({ from: from.id, output: output.name, uid: from.uid })))
      .filter((source) => !whyNot(model, { source: source.uid, sourceHandle: `out:${source.output}`, target: job.uid, targetHandle: `in:${port.name}` }, portsOf, listKinds));
    return (
      <div className="ye-slot" key={port.name} data-slot={port.name}>
        <div className="ye-label"><span><span className="mono">{port.name}</span> <span className="ye-muted">{port.kind || "unknown"}{port.required ? ", required" : ""}</span></span></div>
        {items.map((item, i) => (
          <InputItem key={i} item={item} label={port.name} onRemove={() => setSlot(port.name, items.filter((_, j) => j !== i), isList)}
            onChange={(next) => setSlot(port.name, items.map((old, j) => (j === i ? next : old)), isList)} />
        ))}
        {(isList || !items.length) && (
          <div className="ye-row">
            {sources.length > 0 && (
              <select value="" aria-label={`Connect an output to ${port.name}`} onChange={(event) => setSlot(port.name, [...items, JSON.parse(event.target.value)], isList)}>
                <option value="" disabled>Connect an output</option>
                {sources.map(({ from, output }) => <option key={`${from}.${output}`} value={JSON.stringify({ from, output })}>{from}: {output}</option>)}
              </select>
            )}
            <button type="button" onClick={() => setSlot(port.name, [...items, ""], isList)}>Add a file</button>
          </div>
        )}
      </div>
    );
  });
}

function Needs({ job, model, portsOf, listKinds, onChange }) {
  const others = model.jobs.filter((other) => !whyNot(model, { source: other.uid, sourceHandle: "done", target: job.uid, targetHandle: "needs" }, portsOf, listKinds));
  return (
    <div className="ye-slot" data-slot="needs">
      <div className="ye-label"><span><span className="mono">needs</span> <span className="ye-muted">wait without using data</span></span></div>
      {job.needs.map((need) => (
        <div className="ye-item" key={need}><strong className="mono">{need}</strong>
          <button type="button" aria-label={`Stop waiting for ${need}`} onClick={() => onChange({ needs: job.needs.filter((item) => item !== need) })}>Remove</button></div>
      ))}
      {others.length > 0 && (
        <select value="" aria-label="Wait for another job" onChange={(event) => onChange({ needs: [...job.needs, event.target.value] })}>
          <option value="" disabled>Wait for a job</option>
          {others.map((other) => <option key={other.uid} value={other.id}>{other.id}</option>)}
        </select>
      )}
    </div>
  );
}

const parseScalar = (text) => {
  try {
    return JSON.parse(text);
  } catch {
    return text;
  }
};

function Matrix({ value, names, onChange }) {
  const [name, setName] = useState("");
  const id = useId();
  const add = () => {
    const key = name.trim();
    if (key && !Object.hasOwn(value, key)) onChange({ ...value, [key]: [] });
    setName("");
  };
  return (
    <div className="ye-slot" data-slot="matrix">
      <div className="ye-label"><span><span className="mono">matrix</span> <span className="ye-muted">run once for each combination</span></span></div>
      {Object.entries(value).map(([key, items]) => (
        <div key={key} className="ye-inner">
          <div className="ye-label"><span className="mono">{key}</span><button type="button" className="link" onClick={() => onChange(without(value, key))}>Remove</button></div>
          <TagInput label={key} value={asList(items)} parse={parseScalar} onChange={(next) => onChange({ ...value, [key]: next })} />
        </div>
      ))}
      <div className="ye-row">
        <label className="visually-hidden" htmlFor={id}>Setting to vary</label>
        <input id={id} type="text" className="mono" list={`${id}-names`} value={name} placeholder="Setting to vary" onChange={(event) => setName(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter") add(); }} />
        <datalist id={`${id}-names`}>{names.map((item) => <option key={item} value={item} />)}</datalist>
        <button type="button" onClick={add}>Add</button>
      </div>
    </div>
  );
}

function Presets({ presets, config, schema, onChange }) {
  const name = useId();
  const chosen = presets.filter((preset) => preset.name === config.preset).at(-1);
  const flat = (values, prefix = "") => Object.entries(values).flatMap(([key, value]) => (isObject(value) ? flat(value, `${prefix}${key}.`) : [[prefix + key, value]]));
  return (
    <fieldset className="ye-presets" data-setting="preset">
      <legend>Preset</legend>
      <p className="ye-hint">A preset only fills the settings that you leave out.</p>
      {[{ name: null, description: "Use the plain defaults of the step." }, ...presets].map((preset) => (
        <label key={preset.name ?? "none"}>
          <input type="radio" name={name} checked={(config.preset ?? null) === preset.name}
            onChange={() => onChange(preset.name === null ? without(without(config, "preset"), "preset_version") : { ...without(config, "preset_version"), preset: preset.name })} />
          <span><strong className={preset.name ? "mono" : ""}>{preset.name || "No preset"}</strong> {preset.description}</span>
        </label>
      ))}
      {chosen && (
        <details><summary>What {chosen.name} sets</summary>
          <dl className="facts">{flat(presetValues(presets, config)).flatMap(([key, value]) => [<dt key={key} className="mono">{key}</dt>, <dd key={`${key}=`}>{String(value)}</dd>])}</dl>
        </details>
      )}
      {config.preset_version && <Field name="preset_version" raw={schema.properties.preset_version} root={schema} value={config.preset_version}
        onChange={(next) => onChange({ ...config, preset_version: next })} onClear={() => onChange(without(config, "preset_version"))} />}
    </fieldset>
  );
}

function Settings({ job, step, presets, onChange }) {
  const [filter, setFilter] = useState("");
  const id = useId();
  const config = job.with_config;
  const change = (next) => onChange({ with_config: next });
  if (!step) {
    return job.workflow ? <p className="ye-muted">A template has its own settings. Edit them in {job.workflow}.</p> : <JsonInput value={config} onChange={change} accepts={isObject} expected="JSON object" aria-label="Settings" />;
  }
  const schema = step.config_schema;
  if (!schema.properties) return <JsonInput value={config} onChange={change} accepts={isObject} expected="JSON object" aria-label="Settings" />;
  const isLLM = job.step === "llm";
  return (
    <>
      {isLLM && <Presets presets={presets} config={config} schema={schema} onChange={change} />}
      {Object.keys(schema.properties).length > 8 && (
        <div className="ye-find"><label htmlFor={id}>Find a setting</label><input id={id} type="search" value={filter} onChange={(event) => setFilter(event.target.value)} /></div>
      )}
      <Fields schema={schema} root={schema} value={config} onChange={change} filter={filter.trim().toLowerCase()} fallback={isLLM ? presetValues(presets, config) : undefined}
        skip={isLLM ? ["preset", "preset_version"] : []} />
    </>
  );
}

export function JobPanel({ job, model, catalog, portsOf, isReadOnly, onChange, onRename, onDelete, onBack }) {
  const id = useId();
  const step = catalog.steps.find((item) => item.name === job.step);
  const listKinds = catalog.list_port_item_kinds;
  const shared = { job, model, portsOf, listKinds, onChange };
  return (
    <>
      <button type="button" className="link" onClick={onBack}>Whole workflow</button>
      <h2 className="mono">{job.id}</h2>
      <fieldset className="ye-plain" disabled={isReadOnly}>
        <section>
          <div className="ye-field"><div className="ye-label"><label htmlFor={id}>Name</label></div>
            <NameInput id={id} name="job-id" value={job.id} check={(next) => badJobId(model.jobs, next, job.uid)} onCommit={onRename} /></div>
          {job.workflow !== null
            ? <Field name="workflow" label="Template file" raw={{ type: "string" }} root={{}} value={job.workflow} onChange={(next) => onChange({ workflow: next })} onClear={() => onChange({ workflow: "" })} />
            : <p className="ye-muted">Step <span className="mono">{job.step}</span>{step?.is_plugin ? ", from a plugin" : ""}</p>}
        </section>
        <section><h3>Inputs</h3><Inputs {...shared} /><Needs {...shared} /></section>
        <section><h3>Settings</h3><Settings key={job.uid} job={job} step={step} presets={catalog.llm_presets} onChange={onChange} /></section>
        <section><h3>How it runs</h3>
          {Object.entries(EXECUTION).map(([name, raw]) => {
            const standard = raw.default ?? null;
            return <Field key={name} name={name} raw={raw} root={{}} value={job[name] === standard ? undefined : job[name]} onChange={(next) => onChange({ [name]: next })} onClear={() => onChange({ [name]: standard })} />;
          })}
          <Matrix value={job.matrix} names={Object.keys(step?.config_schema.properties || {})} onChange={(matrix) => onChange({ matrix })} />
        </section>
        <section><button type="button" className="ye-danger" onClick={onDelete}>Delete {job.id}</button></section>
      </fieldset>
    </>
  );
}

export function WirePanel({ wire, model, isReadOnly, onDelete, onBack }) {
  const target = model.jobs.find((job) => job.uid === wire.target);
  return (
    <>
      <button type="button" className="link" onClick={onBack}>Whole workflow</button>
      <h2>Connection</h2>
      <p>{wire.kind === "data"
        ? <><strong className="mono">{wire.ref}</strong> gives its <span className="mono">{wire.output}</span> to the <span className="mono">{wire.slot}</span> of <strong className="mono">{target?.id}</strong>.</>
        : <><strong className="mono">{target?.id}</strong> waits for <strong className="mono">{wire.ref}</strong>, without using its data.</>}</p>
      <button type="button" className="ye-danger" disabled={isReadOnly} onClick={onDelete}>Delete connection</button>
    </>
  );
}

function SaveRules({ model, portsOf, roots, onChange, onRename }) {
  const listId = useId();
  const rules = Object.entries(model.save);
  const outputs = model.jobs.flatMap((job) => portsOf(job).outputs.map((port) => ({ from: job.id, output: port.name })));
  const setRule = (name, rule) => onChange({ ...model.save, [name]: rule });
  const add = () => {
    const { from, output } = outputs[0];
    let name = `${from}_${output}`;
    for (let n = 2; Object.hasOwn(model.save, name); n += 1) name = `${from}_${output}_${n}`;
    onChange({ ...model.save, [name]: { from, output, to: roots[0] || "" } });
  };
  return (
    <section>
      <h3>Saved results</h3>
      <p className="ye-hint">Outputs that are copied to a lasting folder when the run ends.</p>
      {rules.map(([name, rule], i) => {
        const value = JSON.stringify([rule.from, rule.output]);
        const known = outputs.some((item) => item.from === rule.from && item.output === rule.output);
        return (
          <div className="ye-inner ye-rule" key={i} data-save={name}>
            <NameInput value={name} aria-label="Name of the saved result"
              check={(next) => (Object.hasOwn(model.save, next) ? "That name is taken." : /^[A-Za-z0-9][A-Za-z0-9._-]*$/.test(next) ? null : "Use letters, digits, dots, hyphens or underscores.")}
              onCommit={(next) => onRename(name, next)} />
            <select value={value} aria-label={`Output saved as ${name}`} onChange={(event) => { const [from, output] = JSON.parse(event.target.value); setRule(name, { ...rule, from, output }); }}>
              {!known && <option value={value}>{jobOfRef(rule.from || "")}: {rule.output}</option>}
              {outputs.map(({ from, output }) => <option key={`${from}.${output}`} value={JSON.stringify([from, output])}>{from}: {output}</option>)}
            </select>
            <input type="text" list={listId} value={rule.to ?? ""} placeholder="Storage" aria-label={`Storage for ${name}`} onChange={(event) => setRule(name, { ...rule, to: event.target.value })} />
            <label className="ye-inline"><Switch checked={rule.redact_samples === true} onChange={(on) => setRule(name, on ? { ...rule, redact_samples: true } : without(rule, "redact_samples"))} /> Without texts of the data</label>
            <button type="button" onClick={() => onChange(without(model.save, name))} aria-label={`Do not save ${name}`}>Remove</button>
          </div>
        );
      })}
      <datalist id={listId}>{roots.map((root) => <option key={root} value={root} />)}</datalist>
      {outputs.length > 0 && <button type="button" onClick={add}>Save an output</button>}
    </section>
  );
}

export function WorkflowPanel({ graph, model, portsOf, isReadOnly, onSave, onRenameSave, onPick }) {
  const { enabled = [], disabled = [], required = [], invalid } = graph.plugins;
  const list = (names) => (names.length ? names.join(", ") : "None");
  return (
    <>
      <h2>{graph.name}</h2>
      <fieldset className="ye-plain" disabled={isReadOnly}>
        <section><h3>Jobs</h3>
          <ul className="ye-jobs">{model.jobs.map((job) => (
            <li key={job.uid}><button type="button" className="link mono" onClick={() => onPick(job.uid)}>{job.id}</button> <span className="ye-muted">{job.step || job.workflow}</span></li>
          ))}</ul>
        </section>
        <SaveRules model={model} portsOf={portsOf} roots={Object.keys(graph.storage_roots)} onChange={onSave} onRename={onRenameSave} />
      </fieldset>
      <section data-section="plugins"><h3>Plugins</h3>
        <p className="ye-hint">Plugin allowlist is edited in YAML on disk only, because plugins run code on this computer.</p>
        {invalid !== undefined ? <p className="is-failed">This section is not valid.</p>
          : <dl className="facts"><dt>Enabled</dt><dd>{list(enabled)}</dd><dt>Disabled</dt><dd>{list(disabled)}</dd><dt>Required</dt><dd>{list(required)}</dd></dl>}
      </section>
    </>
  );
}
