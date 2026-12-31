// What `app.js` uses: `window.YameliasEditor.mount(container, {api, onError})`.

import { createRef } from "react";
import { flushSync } from "react-dom";
import { createRoot } from "react-dom/client";

import { Editor } from "./editor.jsx";
import "./style.css";

window.YameliasEditor = {
  /** Draw the editor. `api(path, body)` talks to the server with the session of the page. */
  mount(container, { api }) {
    const editor = createRef();
    const root = createRoot(container);
    flushSync(() => root.render(<Editor api={api} ref={editor} />));
    return {
      isDirty: () => Boolean(editor.current?.isDirty()),
      /** Tell the editor that the file has another date or size, so that it looks for changes made by others. */
      fileTouched: (stamp) => editor.current?.fileTouched(stamp),
      unmount: () => root.unmount(),
    };
  },
};
