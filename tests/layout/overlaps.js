// Finds text and controls drawn on top of each other, or cut off, in one laid-out document.
// Used by tests/unit/test_report_layout.py inside a real browser. Returns a list of messages.
function findOverlaps(doc) {
  const view = doc.defaultView;
  const TOUCH = 2; // pixels: line boxes are a little taller than their letters
  const CONTROLS = "button, input, img, iframe, .metric-card, .updatemenu-header rect";

  const corners = (x, y, w, h) => [[x, y], [x + w, y], [x + w, y + h], [x, y + h]];

  // SVG text can be rotated: use its real corners, not the upright box around it.
  function svgCorners(el, frame = el) {
    const box = el.getBBox();
    const m = frame.getScreenCTM();
    return corners(box.x, box.y, box.width, box.height).map(([x, y]) => [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f]);
  }

  const bounds = shape => {
    const [xs, ys] = [0, 1].map(i => shape.map(c => c[i]));
    return { left: Math.min(...xs), right: Math.max(...xs), top: Math.min(...ys), bottom: Math.max(...ys) };
  };

  // What scrolls out of a box is not visible, so it cannot cover anything. What no scrolling can show is cut off.
  function visiblePart(rect, el, name) {
    let { left, top, right, bottom } = rect;
    for (let p = el; p && p !== doc.body; p = p.parentElement) {
      if (view.getComputedStyle(p).overflow === "visible") continue;
      const r = p.getBoundingClientRect();
      const style = view.getComputedStyle(p);
      const hides = (overflow, from, to) => ["hidden", "clip"].includes(overflow) && Math.max(...from) > Math.max(...to) + TOUCH;
      if (name && style.textOverflow !== "ellipsis" && (hides(style.overflowX, [right], [r.right]) || hides(style.overflowY, [bottom], [r.bottom]))) {
        problems.add(`cut off: "${name.slice(0, 60)}"`);
      }
      left = Math.max(left, r.left); right = Math.min(right, r.right);
      top = Math.max(top, r.top); bottom = Math.min(bottom, r.bottom);
    }
    return right - left > TOUCH && bottom - top > TOUCH ? corners(left, top, right - left, bottom - top) : null;
  }

  // A long legend scrolls inside its own box.
  function scrolledOutOfLegend(el) {
    const box = el.closest(".legend")?.querySelector(".bg")?.getBoundingClientRect();
    const r = el.getBoundingClientRect();
    return box && (r.top >= box.bottom - TOUCH || r.bottom <= box.top + TOUCH);
  }

  // Depth of the overlap of two convex shapes, 0 when some line separates them.
  function depth(a, b) {
    let least = Infinity;
    for (const shape of [a, b]) {
      for (let i = 0; i < 2; i++) {
        const [p, q] = [shape[i], shape[i + 1]];
        const length = Math.hypot(q[0] - p[0], q[1] - p[1]) || 1;
        const axis = [(p[1] - q[1]) / length, (q[0] - p[0]) / length];
        const range = s => s.map(c => c[0] * axis[0] + c[1] * axis[1]);
        const [ra, rb] = [range(a), range(b)];
        least = Math.min(least, Math.min(Math.max(...ra), Math.max(...rb)) - Math.max(Math.min(...ra), Math.min(...rb)));
        if (least <= 0) return 0;
      }
    }
    return least;
  }

  const shown = el => el.checkVisibility({ opacityProperty: true, visibilityProperty: true });
  const boxes = [];
  const problems = new Set();
  const walker = doc.createTreeWalker(doc.body, view.NodeFilter.SHOW_TEXT);
  for (let node = walker.nextNode(); node; node = walker.nextNode()) {
    const el = node.parentElement;
    if (!node.data.trim() || el.closest("svg, script, style, textarea") || !shown(el)) continue;
    const range = doc.createRange();
    range.selectNodeContents(node);
    for (const rect of range.getClientRects()) {
      const shape = visiblePart(rect, el, node.data.trim());
      if (shape) boxes.push({ el, shape, name: node.data.trim() });
    }
  }
  for (const el of doc.querySelectorAll("svg text")) {
    if (!el.textContent.trim() || !shown(el) || scrolledOutOfLegend(el)) continue;
    const shape = svgCorners(el);
    const name = el.textContent.trim();
    boxes.push({ el, shape, name });
    const clip = el.closest("[clip-path]");
    const id = clip?.getAttribute("clip-path").match(/#([^"')]+)/)?.[1];
    const opening = id && doc.getElementById(id)?.querySelector("rect");
    const svg = opening ? bounds(svgCorners(opening, clip)) : el.ownerSVGElement.getBoundingClientRect();
    if (shape.some(([x, y]) => x < svg.left - TOUCH || x > svg.right + TOUCH || y < svg.top - TOUCH || y > svg.bottom + TOUCH)) {
      problems.add(`cut off: "${name}"`);
    }
  }
  for (const el of doc.querySelectorAll(CONTROLS)) {
    const shape = shown(el) && visiblePart(el.getBoundingClientRect(), el.parentElement);
    if (shape) boxes.push({ el, shape, name: el.textContent.trim() || `<${el.tagName.toLowerCase()} ${el.className.baseVal ?? el.className}>` });
  }

  // A point may touch a line or another point, but not the notes written on the chart.
  for (const el of doc.querySelectorAll(".scatterlayer .point")) {
    const { left, top, width, height } = el.getBoundingClientRect();
    const note = boxes.find(box => box.el.closest(".annotation-text") && depth(box.shape, corners(left, top, width, height)) > TOUCH);
    if (note) problems.add(`overlap: "${note.name}" and a point`);
  }

  for (let i = 0; i < boxes.length; i++) {
    for (let j = i + 1; j < boxes.length; j++) {
      const [a, b] = [boxes[i], boxes[j]];
      if (a.el.contains(b.el) || b.el.contains(a.el)) continue;
      const menu = a.el.closest(".updatemenu-header-group"); // a menu's label belongs on its own button
      if (menu && menu === b.el.closest(".updatemenu-header-group")) continue;
      if (depth(a.shape, b.shape) > TOUCH) problems.add(`overlap: "${a.name.slice(0, 60)}" and "${b.name.slice(0, 60)}"`);
    }
  }
  const extra = doc.documentElement.scrollWidth - doc.documentElement.clientWidth;
  if (extra > TOUCH) problems.add(`the page is ${extra}px wider than the screen`);
  return [...problems];
}
