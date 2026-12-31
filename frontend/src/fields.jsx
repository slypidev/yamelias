// Form controls made from the JSON schema of a step. A setting that is not written in the YAML shows its default.

import { createContext, useContext, useEffect, useId, useRef, useState } from "react";

import { isObject, same } from "./model.js";
import { boundsText, describe, emptyValue, fits, inBounds, optionOf } from "./schema.js";

/** Text that cannot be used yet, such as half-written JSON. Nothing is saved while there is some. */
export const Unfinished = createContext(() => {});
function useUnfinished(isUnfinished) {
  const report = useContext(Unfinished);
  const id = useId();
  useEffect(() => {
    report(id, isUnfinished);
    return () => report(id, false);
  }, [report, id, isUnfinished]);
}

const show = (value) => (typeof value === "string" ? value : JSON.stringify(value));
const LONG_TEXT = /prompt|template|instruction/;

/** Keep what is being typed. The text only follows the value when something else changes it. */
function useDraft(value, format) {
  const [draft, setDraft] = useState(() => format(value));
  const known = useRef(value);
  if (!same(known.current, value)) {
    known.current = value;
    setDraft(format(value));
  }
  return [draft, (text, next) => {
    setDraft(text);
    if (next !== undefined) known.current = next.value;
  }];
}

export function NumberInput({ value, onChange, onClear, schema, placeholder, ...rest }) {
  const [draft, setDraft] = useDraft(value, (number) => (number === undefined || number === null ? "" : String(number)));
  const [isBad, setBad] = useState(false);
  useUnfinished(isBad);
  const isOut = !isBad && typeof value === "number" && !inBounds(value, schema);
  return (
    <>
      <input
        {...rest} type="number" step={schema.type === "integer" ? 1 : "any"} min={schema.minimum ?? schema.exclusiveMinimum}
        max={schema.maximum ?? schema.exclusiveMaximum} value={draft} placeholder={placeholder} aria-invalid={isBad || isOut || undefined}
        onChange={(event) => {
          const { value: text, valueAsNumber: number, validity } = event.target;
          setBad(validity.badInput);
          if (validity.badInput) {
            setDraft(""); // as the browser says: with another value React would erase what was typed
            return;
          }
          setDraft(text, { value: text === "" ? undefined : number });
          if (text === "") onClear();
          else onChange(number);
        }}
      />
      {(isBad || isOut) && <p className="ye-hint is-failed">{boundsText(schema)}.</p>}
    </>
  );
}

export function JsonInput({ value, onChange, accepts = () => true, expected = "JSON", ...rest }) {
  const [draft, setDraft] = useDraft(value, (item) => (item === undefined ? "" : JSON.stringify(item, null, 2)));
  const [problem, setProblem] = useState(null);
  useUnfinished(problem !== null);
  const change = (text) => {
    try {
      const next = JSON.parse(text);
      if (!accepts(next)) throw new TypeError();
      setProblem(null);
      setDraft(text, { value: next });
      onChange(next);
    } catch {
      setDraft(text);
      setProblem(`Not used yet: this is not valid ${expected}.`);
    }
  };
  return (
    <>
      <textarea {...rest} className="mono" rows={Math.min(10, draft.split("\n").length + 1)} spellCheck={false} value={draft}
        aria-invalid={problem ? true : undefined} onChange={(event) => change(event.target.value)} />
      {problem && <p className="ye-hint is-failed">{problem}</p>}
    </>
  );
}

/** Edit a list of short values. Enter adds one, and so does leaving the box. */
export function TagInput({ value, onChange, parse, format = show, label, ...rest }) {
  const [draft, setDraft] = useState("");
  const [isBad, setBad] = useState(false);
  useUnfinished(isBad);
  const add = () => {
    if (!draft.trim()) {
      setBad(false);
      return;
    }
    const next = parse(draft);
    setBad(next === undefined);
    if (next === undefined) return;
    setDraft("");
    onChange([...value, next]);
  };
  return (
    <div className="ye-tags">
      {value.map((item, i) => (
        // The position is the only identity of a value in a list.
        <span className="ye-tag mono" key={i}>
          {format(item)}
          <button type="button" aria-label={`Remove ${format(item)}`} onClick={() => onChange(value.filter((_, j) => j !== i))}>×</button>
        </span>
      ))}
      <input {...rest} type="text" value={draft} aria-label={`Add to ${label}`} placeholder="Add a value" aria-invalid={isBad || undefined} onBlur={add}
        onChange={(event) => setDraft(event.target.value)}
        onKeyDown={(event) => {
          if (event.key !== "Enter") return;
          event.preventDefault();
          add();
        }} />
      {isBad && <p className="ye-hint is-failed">That value has the wrong type.</p>}
    </div>
  );
}

export function Switch({ checked, onChange, ...rest }) {
  return <input {...rest} className="ye-switch" type="checkbox" role="switch" checked={checked} onChange={(event) => onChange(event.target.checked)} />;
}

function EnumSelect({ value, onChange, onClear, options, nullable, fallback, ...rest }) {
  const known = options.some((option) => option === value) || value === undefined;
  return (
    <select {...rest} value={value === undefined ? "" : JSON.stringify(value)}
      onChange={(event) => (event.target.value === "" ? onClear() : onChange(JSON.parse(event.target.value)))}>
      <option value="">{fallback === undefined || fallback === null ? "Not set" : `Default: ${show(fallback)}`}</option>
      {nullable && (value === null || fallback) && <option value="null">None</option>}
      {options.map((option) => <option key={option} value={JSON.stringify(option)}>{show(option)}</option>)}
      {!known && value !== null && <option value={JSON.stringify(value)}>{show(value)}</option>}
    </select>
  );
}

const optionName = (option) => (option.type === "array" ? "A list" : option.type === "object" || option.properties ? "Custom settings" : `A ${option.type}`);

/** Choose between forms of one setting, such as `auto`, yes, no or a list. */
function UnionInput({ field, root, value, onChange, onClear, fallback, id, name }) {
  const { options, nullable } = field;
  const simple = options.flatMap((option) => (Object.hasOwn(option, "const") ? [option.const] : option.type === "boolean" ? [true, false] : []));
  const current = optionOf(value, options, root);
  const isSimple = simple.some((item) => item === value);
  const isComplex = value !== undefined && value !== null && !isSimple;
  const words = (item) => (item === true ? "Yes" : item === false ? "No" : show(item));
  const pick = (text) => {
    if (text === "") onClear();
    else if (text.startsWith("#")) onChange(emptyValue(options[Number(text.slice(1))]));
    else onChange(JSON.parse(text));
  };
  return (
    <>
      <select id={id} value={value === undefined ? "" : isComplex ? `#${current}` : JSON.stringify(value)} onChange={(event) => pick(event.target.value)}>
        <option value="">{fallback === undefined || fallback === null ? "Not set" : `Default: ${isObject(fallback) ? "custom" : words(fallback)}`}</option>
        {nullable && (value === null || fallback) && <option value="null">None</option>}
        {simple.map((item) => <option key={String(item)} value={JSON.stringify(item)}>{words(item)}</option>)}
        {options.map((option, i) => (Object.hasOwn(option, "const") || option.type === "boolean" ? null : <option key={i} value={`#${i}`}>{optionName(option)}</option>))}
        {isComplex && current < 0 && <option value="#-1">Other value</option>}
      </select>
      {isComplex && (current >= 0
        ? <div className="ye-inner"><Control field={describe(options[current], root)} root={root} value={value} name={name} fallback={fallback} onChange={onChange} onClear={onClear} /></div>
        : <JsonInput value={value} onChange={onChange} aria-label={name} />)}
    </>
  );
}

function ObjectList({ field, root, value, onChange, name, blank, titleOf }) {
  return (
    <div className="ye-items">
      {value.map((item, i) => (
        <details key={i} open={value.length === 1 || undefined}>
          <summary><span className="mono">{titleOf(item, i)}</span></summary>
          <Fields schema={field.item} root={root} value={item} onChange={(next) => onChange(value.map((old, j) => (j === i ? next : old)))} />
          <button type="button" onClick={() => onChange(value.filter((_, j) => j !== i))}>Remove this one</button>
        </details>
      ))}
      <button type="button" onClick={() => onChange([...value, blank()])}>Add to {name}</button>
    </div>
  );
}

const firstText = (item, i) => Object.values(item).find((value) => typeof value === "string") || `Item ${i + 1}`;

function ObjectMap({ field, root, value, onChange, name }) {
  const [key, setKey] = useState("");
  const id = useId();
  const add = () => {
    if (!key.trim() || Object.hasOwn(value, key.trim())) return;
    onChange({ ...value, [key.trim()]: {} });
    setKey("");
  };
  return (
    <div className="ye-items">
      {Object.entries(value).map(([entry, item]) => (
        <details key={entry}>
          <summary><span className="mono">{entry}</span></summary>
          <Fields schema={field.item} root={root} value={item} onChange={(next) => onChange({ ...value, [entry]: next })} />
          <button type="button" onClick={() => onChange(without(value, entry))}>Remove {entry}</button>
        </details>
      ))}
      <div className="ye-row">
        <label className="visually-hidden" htmlFor={id}>New name in {name}</label>
        <input id={id} type="text" value={key} placeholder="Name" onChange={(event) => setKey(event.target.value)}
          onKeyDown={(event) => { if (event.key === "Enter") { event.preventDefault(); add(); } }} />
        <button type="button" onClick={add}>Add</button>
      </div>
    </div>
  );
}

const without = (object, key) => Object.fromEntries(Object.entries(object).filter(([name]) => name !== key));

/** Draw the control of one value. `onClear` removes the setting, so that its default applies again. */
function Control({ field, root, value, onChange, onClear, fallback, id, name, required }) {
  const { control, schema, item, nullable } = field;
  const shared = { id, required };
  if (control === "union") return <UnionInput {...{ field, root, value, onChange, onClear, fallback, id, name }} />;
  if (control === "enum") return <EnumSelect {...shared} {...{ value, onChange, onClear, nullable, fallback }} options={schema.enum} />;
  if (value !== undefined && value !== null && !fits(value, field)) {
    // A variable such as ${EPOCHS}, or something wrong: show it as it is.
    return typeof value === "string"
      ? <input {...shared} type="text" value={value} onChange={(event) => (event.target.value === "" ? onClear() : onChange(event.target.value))} />
      : <JsonInput id={id} value={value} onChange={onChange} />;
  }
  const hint = value === null ? "None" : fallback === undefined || fallback === null || fallback === "" ? "Not set" : `Default: ${show(fallback)}`;
  switch (control) {
    case "boolean": return <Switch id={id} checked={value ?? fallback ?? false} onChange={onChange} />;
    case "number": return <NumberInput {...shared} {...{ value, onChange, onClear, schema }} placeholder={hint} />;
    case "string": {
      const props = { ...shared, value: value ?? "", placeholder: hint, onChange: (event) => (event.target.value === "" ? onClear() : onChange(event.target.value)) };
      const isLong = LONG_TEXT.test(name) || value?.includes("\n") || (typeof fallback === "string" && fallback.includes("\n"));
      return isLong ? <textarea {...props} rows={4} /> : <input {...props} type="text" />;
    }
    case "checks": return (
      <div className="ye-checks" role="group" aria-label={name}>
        {item.enum.map((option) => {
          const list = value ?? fallback ?? [];
          return (
            <label key={option}>
              <input type="checkbox" checked={list.includes(option)}
                onChange={(event) => onChange(event.target.checked ? [...list, option] : list.filter((entry) => entry !== option))} />
              <span className="mono">{option}</span>
            </label>
          );
        })}
      </div>
    );
    case "tags": return (
      <TagInput id={id} label={name} value={value ?? fallback ?? []} onChange={onChange}
        parse={(text) => {
          if (item.type === "string") return text;
          const number = Number(text);
          return Number.isFinite(number) && (item.type === "number" || Number.isInteger(number)) ? number : undefined;
        }} />
    );
    case "objects": return <ObjectList {...{ field, root, onChange, name }} value={value ?? []} blank={() => ({})} titleOf={firstText} />;
    case "map": return <ObjectMap {...{ field, root, onChange, name }} value={value ?? {}} />;
    case "object": return <Fields {...{ schema, root, fallback }} value={value ?? {}} onChange={onChange} />;
    default: {
      const kind = schema.type === "array" ? "a JSON list" : schema.type === "object" ? "a JSON object" : "JSON";
      return <JsonInput id={id} value={value ?? fallback ?? undefined} onChange={onChange} expected={kind.replace(/^a /, "")}
        accepts={(next) => schema.type !== "array" && schema.type !== "object" ? true : schema.type === "array" ? Array.isArray(next) : isObject(next)} />;
    }
  }
}

export function Field({ name, raw, root, value, onChange, onClear, fallback, required, label }) {
  const id = useId();
  const field = describe(raw, root);
  const isSet = value !== undefined;
  const reset = isSet && <button type="button" className="link" onClick={onClear} aria-label={`Use the default of ${name}`}>Reset</button>;
  const initial = fallback ?? field.schema.default;
  const [startsOpen] = useState(isSet);
  const props = { field, root, value, onChange, onClear, id, name, required, fallback: initial };
  const note = field.schema.description && <p className="ye-hint">{field.schema.description}</p>;
  if (field.control === "object") {
    return (
      <details className="ye-group" data-setting={name} open={startsOpen}>
        <summary><span className="mono">{name}</span>{isSet && <span className="ye-set">{Object.keys(value ?? {}).length} set</span>}</summary>
        {note}
        <Control {...props} />
        {reset}
      </details>
    );
  }
  return (
    <div className={`ye-field${isSet ? " is-set" : ""}${field.control === "boolean" && (value === undefined || typeof value === "boolean") ? " is-switch" : ""}`} data-setting={name}>
      <div className="ye-label">
        <label htmlFor={id}>{label || <span className="mono">{name}</span>}{required && <span className="ye-muted"> required</span>}</label>
        {reset}
      </div>
      <div className="ye-control"><Control {...props} /></div>
      {note}
    </div>
  );
}

/** Return true when a setting, or one inside it, has the text that is being looked for. */
function matches(name, raw, root, text, depth = 0) {
  if (name.toLowerCase().includes(text)) return true;
  const { schema, control } = describe(raw, root);
  return control === "object" && depth < 4 && Object.entries(schema.properties).some(([key, item]) => matches(key, item, root, text, depth + 1));
}

/** Draw every setting of a group. Settings that the schema does not know are shown too, so that they can be removed. */
export function Fields({ schema, root, value, onChange, fallback, filter = "", skip = [] }) {
  const change = (name, next) => {
    // A group that ends up empty is not written at all, and its defaults apply.
    const isEmptyGroup = isObject(next) && !Object.keys(next).length && schema.properties?.[name] && describe(schema.properties[name], root).control === "object";
    onChange(next === undefined || isEmptyGroup ? without(value, name) : { ...value, [name]: next });
  };
  const properties = Object.entries(schema.properties || {}).filter(([name, raw]) => !skip.includes(name) && matches(name, raw, root, filter));
  const unknown = Object.keys(value).filter((name) => !Object.hasOwn(schema.properties || {}, name));
  return (
    <div className="ye-fields">
      {unknown.map((name) => (
        <Field key={name} name={name} raw={{ description: "This step does not have this setting." }} root={root} value={value[name]}
          onChange={(next) => change(name, next)} onClear={() => change(name)} />
      ))}
      {properties.map(([name, raw]) => (
        <Field key={name} name={name} raw={raw} root={root} value={value[name]} fallback={isObject(fallback) ? fallback[name] : undefined}
          required={schema.required?.includes(name)} onChange={(next) => change(name, next)} onClear={() => change(name)} />
      ))}
      {!properties.length && !unknown.length && <p className="ye-muted">{filter ? "No setting has that name." : "Nothing to set."}</p>}
    </div>
  );
}
