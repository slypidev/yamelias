// Turn the JSON schema that Pydantic writes into the kind of control that edits each setting.

import { isObject, same } from "./model.js";

/** Follow `$ref`. What is written next to it, such as the default, wins. */
export function resolve(schema, root) {
  let found = schema;
  for (let i = 0; found?.$ref && i < 20; i += 1) {
    const { $ref, ...rest } = found;
    const target = $ref.split("/").slice(1).reduce((node, key) => node?.[key], root);
    found = { ...target, ...rest };
  }
  return found || {};
}

const isScalar = (schema) => ["string", "integer", "number"].includes(schema.type);

/** Return `{control, schema, nullable, options?, item?}` for one setting. */
export function describe(raw, root) {
  let schema = resolve(raw, root);
  let nullable = false;
  if (schema.allOf?.length === 1) schema = { ...resolve(schema.allOf[0], root), ...schema, allOf: undefined };
  const options = schema.anyOf || schema.oneOf;
  if (options) {
    const { anyOf, oneOf, ...rest } = schema;
    const others = options.map((option) => resolve(option, root)).filter((option) => option.type !== "null");
    nullable = others.length < options.length;
    if (others.length === 1 && !others[0].properties) schema = { ...others[0], ...rest };
    // Whether a group exists at all is a choice too, as in `update: null` and `update: {}`.
    else return { control: "union", schema: rest, nullable, options: others };
  }
  const control = controlOf(schema, root);
  const item = control === "tags" || control === "checks" || control === "objects" ? resolve(schema.items, root)
    : control === "map" ? resolve(schema.additionalProperties, root) : null;
  return { control, schema, nullable, item };
}

function controlOf(schema, root) {
  if (schema.enum) return "enum";
  if (schema.type === "boolean") return "boolean";
  if (schema.type === "integer" || schema.type === "number") return "number";
  if (schema.type === "string") return "string";
  if (schema.type === "array" && schema.items && !schema.prefixItems) {
    const item = resolve(schema.items, root);
    if (item.enum) return "checks";
    if (isScalar(item)) return "tags";
    if (item.properties) return "objects";
  }
  if (schema.properties) return "object";
  if (isObject(schema.additionalProperties) && resolve(schema.additionalProperties, root).properties) return "map";
  return "json";
}

/** Check that a value has the shape that a control can show. Others, such as `${EPOCHS}` in a number, are shown as text. */
export function fits(value, { control, schema, item }) {
  switch (control) {
    case "boolean": return typeof value === "boolean";
    case "number": return typeof value === "number";
    case "string": return typeof value === "string";
    case "enum": return schema.enum.some((option) => option === value);
    case "checks": return Array.isArray(value) && value.every((entry) => item.enum.includes(entry));
    case "tags": return Array.isArray(value) && value.every((entry) => typeof entry === (item.type === "string" ? "string" : "number"));
    case "objects": return Array.isArray(value) && value.every(isObject);
    case "map": return isObject(value) && Object.values(value).every(isObject);
    case "object": return isObject(value);
    default: return true;
  }
}

/** Return the option of a union that a value uses, or -1. */
export function optionOf(value, options, root) {
  return options.findIndex((option) => {
    if (Object.hasOwn(option, "const")) return same(option.const, value);
    const field = describe(option, root);
    return field.control === "json" ? isObject(value) && option.type === "object" : fits(value, field);
  });
}

export function emptyValue(option) {
  return option.type === "array" ? [] : option.type === "object" || option.properties ? {} : option.type === "string" ? "" : 0;
}

/** Describe the limits of a number in words. */
export function boundsText(schema) {
  const parts = [
    schema.minimum !== undefined && `at least ${schema.minimum}`,
    schema.exclusiveMinimum !== undefined && `more than ${schema.exclusiveMinimum}`,
    schema.maximum !== undefined && `at most ${schema.maximum}`,
    schema.exclusiveMaximum !== undefined && `less than ${schema.exclusiveMaximum}`,
  ].filter(Boolean);
  const kind = schema.type === "integer" ? "Whole number" : "Number";
  return parts.length ? `${kind}, ${parts.join(" and ")}` : kind;
}

export function inBounds(value, schema) {
  return !(schema.type === "integer" && !Number.isInteger(value))
    && !(value < schema.minimum) && !(value > schema.maximum)
    && !(value <= schema.exclusiveMinimum) && !(value >= schema.exclusiveMaximum);
}

/** Return the values that a preset of the `llm` step gives, as `core/llm_presets.py` does. */
export function presetValues(presets, config) {
  const matching = presets.filter((preset) => preset.name === config.preset && [undefined, null, preset.version].includes(config.preset_version));
  const preset = matching.at(-1);
  if (!preset) return {};
  const { update, lora } = config;
  const trainsLora = isObject(update) && "method" in update ? update.method === "lora" : !(isObject(lora) && lora.enabled === false);
  return trainsLora ? merge(preset.settings, preset.lora_settings) : preset.settings;
}

function merge(values, others) {
  const merged = { ...values, ...others };
  for (const [key, value] of Object.entries(values)) if (isObject(value) && isObject(others[key])) merged[key] = merge(value, others[key]);
  return merged;
}
