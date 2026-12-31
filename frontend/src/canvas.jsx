// The diagram: one box per job of the file, with its inputs on the left and its outputs on the right.

import { Background, Controls, Handle, MarkerType, Position, ReactFlow } from "@xyflow/react";
import { createContext, memo, useCallback, useContext, useEffect, useMemo, useRef, useState } from "react";

import { connect, own, whyNot, wiresOf } from "./model.js";

const FAMILIES = [
  [/^html_report/, "report"], [/^(dataset|file)/, "data"], [/^(settings|manifest|json)/, "settings"], [/^(model|index)/, "model"], [/^(table|image)/, "table"],
];
export const familyOf = (kind) => FAMILIES.find(([pattern]) => pattern.test(kind || ""))?.[1] || "other";

const Actions = createContext(null);
const LABELS = { "node.a11yDescription.default": "Press Enter or Space to choose a job, and Delete to remove it." };
const FIT = { padding: 24, maxZoom: 1 };

function Port({ job, port, side }) {
  const isInput = side === "in";
  const kind = port.kind || "unknown kind";
  return (
    <span className={`ye-port is-${side} kind-${familyOf(port.kind)}`} title={`${port.name}: ${kind}${isInput && port.required ? ", required" : ""}`}>
      <Handle type={isInput ? "target" : "source"} position={isInput ? Position.Left : Position.Right} id={`${side}:${port.name}`}
        aria-label={`${isInput ? "Input" : "Output"} ${port.name} of ${job.id}, ${kind}`} />
      <span className="ye-port-name">{port.name}</span>
      <span className="visually-hidden">{kind}</span>
    </span>
  );
}

const JobNode = memo(function JobNode({ data }) {
  const { job, ports, summary, isCollapsed, hasProblem } = data;
  const { toggle } = useContext(Actions);
  const rows = Math.max(ports.inputs.length, ports.outputs.length);
  return (
    <div className={`ye-node${job.workflow ? " is-composite" : ""}${hasProblem ? " has-problem" : ""}`}>
      <div className="ye-node-head">
        <span className="ye-node-name mono">{job.id}</span>
        <span className="ye-node-step">{hasProblem ? <strong className="is-failed">Has a problem</strong> : job.workflow || job.step}</span>
        {job.workflow && (
          <button type="button" className="ye-toggle nodrag" aria-expanded={!isCollapsed} aria-label={`${isCollapsed ? "Expand" : "Collapse"} ${job.id}`}
            onClick={(event) => { event.stopPropagation(); toggle(job.uid); }}>
            <svg viewBox="0 0 12 12" width="12" height="12" aria-hidden="true"><path d={isCollapsed ? "M4 2l4 4-4 4" : "M2 4l4 4 4-4"} /></svg>
          </button>
        )}
      </div>
      <div className="ye-ports">
        {Array.from({ length: rows }, (_, i) => (
          <div className="ye-port-row" key={i}>
            {ports.inputs[i] ? <Port job={job} port={ports.inputs[i]} side="in" /> : <span />}
            {ports.outputs[i] ? <Port job={job} port={ports.outputs[i]} side="out" /> : <span />}
          </div>
        ))}
        <div className="ye-port-row is-order">
          <span className="ye-port is-in" title="Wait for another job, without using its data">
            <Handle type="target" position={Position.Left} id="needs" aria-label={`Jobs that ${job.id} waits for`} /><span className="ye-port-name">needs</span>
          </span>
          <span className="ye-port is-out" title="Make another job wait for this one">
            <Handle type="source" position={Position.Right} id="done" aria-label={`When ${job.id} is done`} /><span className="ye-port-name">done</span>
          </span>
        </div>
      </div>
      {job.workflow && !isCollapsed && (
        <div className="ye-children">
          {summary?.error && <p className="is-failed">{summary.error}</p>}
          {!summary && <p className="ye-muted">Reading the template</p>}
          {summary?.jobs.length > 0 && (
            <ul aria-label={`Jobs inside ${job.id}`}>
              {summary.jobs.map((child) => <li key={child.id}><span className="mono">{child.id}</span> <span className="ye-muted">{child.step || child.workflow}</span></li>)}
            </ul>
          )}
        </div>
      )}
    </div>
  );
});

const nodeTypes = { job: JobNode };

function edgeOf(wire, isSelected) {
  const isData = wire.kind === "data";
  return {
    id: wire.id, source: wire.source, target: wire.target, sourceHandle: isData ? `out:${wire.output}` : "done", targetHandle: isData ? `in:${wire.slot}` : "needs",
    className: isData ? "" : "is-order", markerEnd: { type: MarkerType.ArrowClosed, width: 16, height: 16 }, selected: isSelected, data: { wire },
    ariaLabel: isData ? `${wire.ref} ${wire.output} to ${wire.slot}` : `Runs after ${wire.ref}`,
  };
}

/**
 * React Flow keeps what only matters on screen: sizes, drags and what is chosen. The model comes from outside.
 * `pick` asks to choose a box, for example after adding it.
 */
export function Canvas({ model, places, collapsed, portsOf, summaryOf, problemUid, listKinds, isReadOnly, chosen, pick, onChoose, onMove, onToggle, onChange, onDelete }) {
  const [hint, setHint] = useState("");
  const [flow, setFlow] = useState(null);
  const wires = useMemo(() => wiresOf(model), [model]);

  const nodesFrom = (previous) => {
    const known = new Map(previous.map((node) => [node.id, node]));
    return model.jobs.map((job) => {
      const old = known.get(job.uid);
      return {
        type: "job", position: places[job.uid], selected: chosen?.type === "job" && chosen.uid === job.uid, ...old, id: job.uid, ariaLabel: `Job ${job.id}`,
        data: { job, ports: portsOf(job), summary: summaryOf(job), isCollapsed: Boolean(own(collapsed, job.uid)), hasProblem: problemUid === job.uid },
      };
    });
  };
  const [nodes, setNodes] = useState(() => nodesFrom([]));
  const [edges, setEdges] = useState(() => wires.map((wire) => edgeOf(wire, false)));
  // `places` is left out: after the first time, the boxes say where they are.
  useEffect(() => setNodes(nodesFrom), [model, collapsed, portsOf, summaryOf, problemUid]);
  useEffect(() => setEdges((previous) => {
    const selected = new Set(previous.filter((edge) => edge.selected).map((edge) => edge.id));
    return wires.map((wire) => edgeOf(wire, selected.has(wire.id)));
  }), [wires]);

  const handled = useRef(pick);
  useEffect(() => {
    if (pick === handled.current) return undefined; // asked before this diagram was drawn
    handled.current = pick;
    setNodes((previous) => previous.map((node) => ({ ...node, selected: node.id === pick.uid })));
    setEdges((previous) => previous.map((edge) => ({ ...edge, selected: false })));
    if (!pick.uid) return undefined;
    // The new box is measured in the next frames.
    const timer = setTimeout(() => flow?.fitView({ ...FIT, duration: 200, ...(pick.isNew ? {} : { nodes: [{ id: pick.uid }] }) }), 60);
    return () => clearTimeout(timer);
  }, [pick]);

  useEffect(() => {
    if (!hint) return undefined;
    const timer = setTimeout(() => setHint(""), 8000);
    return () => clearTimeout(timer);
  }, [hint]);

  const reasonFor = (link) => (isReadOnly ? "Save or discard the YAML edits first." : whyNot(model, link, portsOf, listKinds));
  const isValidConnection = (link) => {
    const reason = reasonFor(link);
    setHint(reason ? `Blocked: ${reason}` : "");
    return !reason;
  };
  const finish = (_, { isValid, fromHandle, toHandle }) => {
    if (isValid !== false || !fromHandle || !toHandle) return;
    const [start, end] = fromHandle.type === "source" ? [fromHandle, toHandle] : [toHandle, fromHandle];
    const reason = start.type === end.type ? whyNot(model, {}, portsOf, listKinds)
      : reasonFor({ source: start.nodeId, sourceHandle: start.id, target: end.nodeId, targetHandle: end.id });
    setHint(reason ? `Blocked: ${reason}` : "");
  };

  const onNodesChange = (changes) => {
    setNodes((previous) => changes.applyTo(previous));
    const moved = {};
    for (const change of changes) {
      if (change.type === "position" && !change.dragging) {
        const position = change.position ?? nodes.find((node) => node.id === change.id)?.position;
        if (position) moved[change.id] = { x: Math.round(position.x), y: Math.round(position.y) };
      }
    }
    if (Object.keys(moved).length) onMove(moved);
  };

  const latest = useRef(onChoose);
  latest.current = onChoose;
  const onSelectionChange = useCallback(({ nodes: boxes, edges: lines }) => {
    if (boxes.length === 1 && !lines.length) latest.current({ type: "job", uid: boxes[0].id });
    else if (lines.length === 1 && !boxes.length) latest.current({ type: "wire", wire: lines[0].data.wire });
    else latest.current(null);
  }, []);

  const onKeyDown = (event) => {
    if (!["Delete", "Backspace"].includes(event.key) || isReadOnly || event.target.closest("input, textarea, select")) return;
    const jobs = nodes.filter((node) => node.selected).map((node) => node.id);
    const lines = edges.filter((edge) => edge.selected).map((edge) => edge.data.wire);
    if (jobs.length || lines.length) onDelete(jobs, lines);
  };

  const latestToggle = useRef(onToggle);
  latestToggle.current = onToggle;
  const actions = useMemo(() => ({ toggle: (uid) => latestToggle.current(uid) }), []);
  return (
    <Actions.Provider value={actions}>
      <div className="ye-canvas" onKeyDown={onKeyDown}>
        <ReactFlow
          nodes={nodes} edges={edges} nodeTypes={nodeTypes} defaultMarkerColor={null} onInit={setFlow} onNodesChange={onNodesChange} onEdgesChange={(changes) => setEdges((previous) => changes.applyTo(previous))}
          onSelectionChange={onSelectionChange} isValidConnection={isValidConnection} onConnect={(link) => { setHint(""); onChange(connect(model, link, portsOf, listKinds)); }}
          onConnectEnd={finish} deleteKeyCode={null} nodesDraggable={!isReadOnly} nodesConnectable={!isReadOnly} fitView fitViewOptions={FIT} minZoom={0.15} maxZoom={2}
          connectionRadius={28} attributionPosition="bottom-right" ariaLabelConfig={LABELS}
        >
          <Background gap={24} size={1.5} />
          <Controls showInteractive={false} position="top-right" orientation="horizontal" fitViewOptions={FIT} />
        </ReactFlow>
      </div>
      <p className={`ye-legend${hint ? " is-blocked" : ""}`} role="status">
        {hint || (
          <>
            <svg width="28" height="8" aria-hidden="true"><path className="edge" d="M0 4H28" /></svg> Data
            <svg width="28" height="8" aria-hidden="true"><path className="edge order" d="M0 4H28" /></svg> Order only
            <span className="ye-legend-tip">Drag from an output to an input to connect jobs.</span>
          </>
        )}
      </p>
    </Actions.Provider>
  );
}
