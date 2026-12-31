// What is shown when drawing the editor fails, instead of a blank page.

import { Component } from "react";

/** Catch the errors of what is inside. It tries again when `resetKey` changes: another view, or another copy of the file. */
export class CrashGuard extends Component {
  state = { error: null };

  static getDerivedStateFromError(error) {
    return { error };
  }

  componentDidUpdate(before) {
    if (this.state.error && before.resetKey !== this.props.resetKey) this.setState({ error: null });
  }

  render() {
    const { error } = this.state;
    const { children, isDirty, onYaml, onReload } = this.props;
    if (!error) return children;
    return (
      <div className="ye-crash" role="alert">
        <div><strong>The editor could not show this</strong>
          <p>{isDirty ? "Your unsaved changes are still here: the YAML view shows them. Reloading discards them." : "The file on disk is still the same."}</p>
          <p className="ye-muted">{String(error?.message || error)}</p></div>
        <button type="button" className="primary" onClick={() => { onYaml(); this.setState({ error: null }); }}>Switch to YAML view</button>
        <button type="button" onClick={onReload}>Reload from disk</button>
      </div>
    );
  }
}
