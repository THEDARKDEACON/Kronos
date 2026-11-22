import { useEffect, useState } from "react";

interface SettingsModalProps {
  open: boolean;
  apiKey: string;
  onSave: (apiKey: string) => void;
  onClose: () => void;
}

export function SettingsModal({
  open,
  apiKey,
  onSave,
  onClose,
}: SettingsModalProps) {
  const [draft, setDraft] = useState(apiKey);

  useEffect(() => {
    if (open) setDraft(apiKey);
  }, [open, apiKey]);

  if (!open) return null;

  return (
    <div className="modal-overlay" onClick={onClose} role="presentation">
      <div
        className="modal-card"
        onClick={(e) => e.stopPropagation()}
        role="dialog"
        aria-labelledby="settings-title"
      >
        <h2 id="settings-title" className="modal-title">
          Dashboard Settings
        </h2>
        <p className="modal-sub">
          API key for halt / resume controls (matches server{" "}
          <code>DASHBOARD_API_KEY</code>). Stored in this browser only.
        </p>
        <label className="modal-label" htmlFor="dashboard-api-key">
          Dashboard API key
        </label>
        <input
          id="dashboard-api-key"
          className="modal-input"
          type="password"
          autoComplete="off"
          placeholder="Leave empty if server has no key"
          value={draft}
          onChange={(e) => setDraft(e.target.value)}
        />
        <div className="modal-actions">
          <button type="button" className="btn" onClick={onClose}>
            Cancel
          </button>
          <button
            type="button"
            className="btn btn-primary"
            onClick={() => {
              onSave(draft);
              onClose();
            }}
          >
            Save
          </button>
        </div>
      </div>
    </div>
  );
}
