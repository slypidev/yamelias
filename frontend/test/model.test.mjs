// Run with `npm --prefix frontend test`, or `node --test frontend/test/`. It needs no packages.

import assert from "node:assert/strict";
import { test } from "node:test";

import {
  badJobId, changeJob, changeSave, connect, deleteJob, deleteWire, freeJobId, graphToSend, isChanged, jobOfOrigin, newJob, placeJobs, readModel,
  renameJob, renameSave, whyNot, wiresOf,
} from "../src/model.js";
import { describe, fits, inBounds, optionOf, presetValues } from "../src/schema.js";

const LISTS = { file_list: ["dataset", "file"], html_report_list: ["html_report"] };
const port = (name, kind) => ({ name, kind, required: true });
const node = (id, extra) => ({
  id, step: "x", workflow: null, needs: [], inputs: {}, with_config: {}, matrix: {}, runs_on: "local", retries: 0, timeout_minutes: null,
  continue_on_error: false, private: false, redact_samples: false,
  ports: { inputs: [port("data", "dataset"), port("reports", "html_report_list")], outputs: [port("corpus", "dataset"), port("report", "html_report")] },
  ...extra,
});
const wire = (from, output) => ({ from, output });
const base = () => readModel({
  save: { final: { ...wire("b", "report"), to: "disk" } },
  nodes: [node("a"), node("b", { inputs: { data: wire("a", "corpus") } }), node("c", { inputs: { reports: [wire("a", "report"), wire("b[lr=1]", "report")] }, needs: ["b"] })],
});
const portsOf = (job) => job.ports;
const link = (source, sourceHandle, target, targetHandle) => ({ source, sourceHandle, target, targetHandle });
const refuse = (model, ...ends) => whyNot(model, link(...ends), portsOf, LISTS);
const sent = (model, baseline) => Object.fromEntries(graphToSend(model, baseline).nodes.map(({ id, ...rest }) => [id, rest]));

test("an unchanged model sends only names", () => {
  const model = base();
  assert.equal(isChanged(model, base()), false);
  assert.deepEqual(graphToSend(model, base()), { nodes: ["a", "b", "c"].map((id) => ({ id, original_id: id })) });
});

test("a rename updates every reference and keeps the original name", () => {
  const model = renameJob(base(), "b", "b2");
  assert.deepEqual(model.jobs[2].inputs.reports[1], wire("b2[lr=1]", "report"));
  assert.deepEqual([model.jobs[2].needs, model.save.final.from], [["b2"], "b2"]);
  assert.equal(isChanged(model, base()), true);
  assert.deepEqual(graphToSend(model, base()), { nodes: [["a", "a"], ["b2", "b"], ["c", "c"]].map(([id, original_id]) => ({ id, original_id })) });
});

test("two jobs can swap names, and a wire moved meanwhile is sent", () => {
  let model = renameJob(renameJob(renameJob(base(), "a", "tmp"), "b", "a"), "a", "b");
  assert.deepEqual(model.jobs.map((job) => [job.id, job.original_id]), [["b", "a"], ["a", "b"], ["c", "c"]]);
  assert.deepEqual(sent(model, base()).c, { original_id: "c" });
  model = changeJob(model, "c", { needs: ["b"] });
  assert.deepEqual(sent(model, base()).c, { original_id: "c", needs: ["b"] });
});

test("deleting a job removes its wires and saved results", () => {
  const model = deleteJob(base(), "b");
  assert.deepEqual(model.jobs[1].inputs, { reports: [wire("a", "report")] });
  assert.deepEqual([model.jobs[1].needs, model.save], [[], {}]);
  const again = { ...model, jobs: [...model.jobs, newJob("b", { step: "y" })] };
  assert.equal(sent(again, base()).b.original_id, null);
  assert.ok("matrix" in sent(again, base()).b, "a new job never keeps the settings of a deleted one with its name");
});

test("a renamed saved result says its name in the file", () => {
  const baseline = { ...base(), save: { final: wire("b", "report"), other: wire("a", "report") }, save_origins: { final: "final", other: "other" } };
  const sentSave = (model) => { const { save, save_renames } = graphToSend(model, baseline); return [save && Object.keys(save), save_renames]; };
  let model = renameSave(renameSave(baseline, "final", "draft"), "draft", "best");
  assert.equal(isChanged(model, baseline), true);
  assert.deepEqual(sentSave(model), [["best", "other"], { best: "final" }]);
  assert.deepEqual(sentSave(renameJob(model, "b", "b2")), [["best", "other"], { best: "final" }]);
  assert.deepEqual(sentSave(renameSave(model, "best", "final")), [undefined, undefined]);
  const swapped = renameSave(renameSave(model, "other", "final"), "best", "other");
  assert.deepEqual(sentSave(swapped), [["other", "final"], { other: "final", final: "other" }]);
  assert.deepEqual(sentSave(deleteJob(model, "b")), [["other"], undefined]);
  model = changeSave(model, { other: model.save.other });
  model = changeSave(model, { ...model.save, best: wire("c", "report") });
  assert.deepEqual(sentSave(model), [["other", "best"], undefined], "a new rule never takes the comments of a removed one");
});

test("wires can be removed one by one", () => {
  const model = base();
  const [first] = wiresOf(model).filter((item) => item.target === "c");
  assert.deepEqual(deleteWire(model, first).jobs[2].inputs.reports, [wire("b[lr=1]", "report")]);
  assert.deepEqual(wiresOf(model).filter((item) => item.kind === "order").map((item) => item.id), ["order:b->c"]);
});

test("wrong connections say why", () => {
  const model = base();
  assert.match(refuse(model, "a", "out:report", "b", "in:data"), /"html_report", but b.data needs "dataset"/);
  assert.match(refuse(model, "c", "out:report", "a", "in:reports"), /cycle/);
  assert.match(refuse(model, "c", "done", "a", "needs"), /cycle/);
  assert.match(refuse(model, "a", "done", "a", "needs"), /itself/);
  assert.match(refuse(model, "a", "done", "b", "in:data"), /only connects/);
  assert.match(refuse(model, "a", "out:corpus", "b", "in:data"), /already connected/);
  assert.match(refuse({ ...model, jobs: [...model.jobs, { ...newJob("d", {}), uid: "d", ports: model.jobs[0].ports }] }, "d", "out:corpus", "b", "in:data"), /single value/);
  assert.match(refuse(model, "b", "done", "c", "needs"), /already waits/);
});

test("connecting writes a list only for list inputs", () => {
  let model = { ...base(), jobs: [...base().jobs, { ...newJob("d", {}), uid: "d", ports: base().jobs[0].ports }] };
  for (const ends of [["a", "out:corpus", "d", "in:data"], ["a", "out:report", "d", "in:reports"], ["c", "done", "d", "needs"]]) {
    assert.equal(refuse(model, ...ends), null);
    model = connect(model, link(...ends), portsOf, LISTS);
  }
  assert.deepEqual(model.jobs[3].inputs, { data: wire("a", "corpus"), reports: [wire("a", "report")] });
  assert.deepEqual(model.jobs[3].needs, ["c"]);
});

test("numbers that the browser would round are never sent", () => {
  const model = readModel({ nodes: [node("a", { with_config: { seed: 12345678901234567890 } })] });
  assert.doesNotThrow(() => graphToSend(changeJob(model, "a", { retries: 1 }), model));
  assert.throws(() => graphToSend(changeJob(model, "a", { with_config: { ...model.jobs[0].with_config, x: 1 } }), model), /too large/);
});

test("names", () => {
  const { jobs } = base();
  assert.match(badJobId(jobs, "A", "b"), /already/);
  assert.equal(badJobId(jobs, "A", "a"), null);
  for (const id of ["", "a b", "..", "a..b", "workflow", "-x"]) assert.ok(badJobId(jobs, id, "a"), id);
  assert.equal(freeJobId(jobs, "a"), "a_2");
  assert.equal(jobOfOrigin([{ id: "a" }, { id: "a.b" }], "jobs.a.b.with").id, "a.b");
  assert.equal(jobOfOrigin([{ id: "a" }], "jobs.ab.with"), null);
  const settings = [{ id: "a", with_config: { lora: { r: 0 }, seed: 1 } }, { id: "b", with_config: { seed: 1 } }];
  assert.deepEqual(["lora.r", "seed", "other", undefined].map((origin) => jobOfOrigin(settings, origin)?.id), ["a", undefined, undefined, undefined]);
});

test("new boxes do not cover others", () => {
  const places = placeJobs(base(), { a: { x: 0, y: 0 } }, () => 100);
  assert.deepEqual(places.a, { x: 0, y: 0 });
  assert.ok(places.a.x < places.b.x && places.b.x < places.c.x);
});

test("jobs can have the name of something that every object has", () => {
  const model = readModel({ nodes: [node("constructor"), node("toString", { inputs: { data: wire("constructor", "corpus") } }), node("valueOf")] });
  const places = placeJobs(model, {}, () => 100);
  assert.deepEqual(Object.keys(places), ["constructor", "toString", "valueOf"]);
  for (const { x, y } of Object.values(places)) assert.ok(Number.isFinite(x) && Number.isFinite(y));
  assert.equal(new Set(Object.values(places).map(({ x, y }) => `${x},${y}`)).size, 3);
});

test("schemas choose their control", () => {
  const root = { $defs: { Group: { type: "object", properties: { x: { type: "integer" } } } } };
  const control = (schema) => describe(schema, root).control;
  const group = { $ref: "#/$defs/Group" };
  const nullable = (schema) => ({ anyOf: [schema, { type: "null" }], default: null });
  assert.equal(control(group), "object");
  assert.equal(control(nullable(group)), "union");
  assert.deepEqual([control(nullable({ type: "number" })), describe(nullable({ type: "number" }), root).nullable], ["number", true]);
  assert.equal(control(nullable({ type: "string", enum: ["a"] })), "enum");
  assert.equal(control({ type: "array", items: { type: "string" } }), "tags");
  assert.equal(control({ type: "array", items: { type: "string", enum: ["a"] } }), "checks");
  assert.equal(control({ type: "array", items: group }), "objects");
  assert.equal(control({ type: "object", additionalProperties: group }), "map");
  assert.equal(control({ type: "object", additionalProperties: true }), "json");
  assert.equal(control({ type: "array", prefixItems: [{}, {}] }), "json");
  const options = [{ const: "auto", type: "string" }, { type: "boolean" }, { type: "array", items: { type: "string" } }];
  assert.deepEqual(["auto", false, ["x"], 3].map((value) => optionOf(value, options, root)), [0, 1, 2, -1]);
  assert.equal(fits("${EPOCHS}", describe({ type: "number" }, root)), false);
  assert.deepEqual([0, 0.5, 1].map((value) => inBounds(value, { type: "number", exclusiveMinimum: 0, exclusiveMaximum: 1 })), [false, true, false]);
});

test("a preset gives its LoRA values only when LoRA trains", () => {
  const presets = [{ name: "p", version: "1", settings: { epochs: 1 }, lora_settings: { lora: { r: 8 } } }];
  assert.deepEqual(presetValues(presets, { preset: "p" }), { epochs: 1, lora: { r: 8 } });
  assert.deepEqual(presetValues(presets, { preset: "p", update: { method: "full" } }), { epochs: 1 });
  assert.deepEqual(presetValues(presets, {}), {});
});
