import json
import os
from datetime import datetime

# ═══════════════════════════════
# AUDIT LOGGER
# ═══════════════════════════════

LOG_FILE = "audit_log.json"

def write_audit_log(
    owner:         str,
    action:        str,
    question:      str = "",
    answer:        str = "",
    doc_ids:       list = [],
    question_type: str = "",
    session_id:    str = "",
    filename:      str = "",
    doc_id:        str = "",
    status:        str = "success"
):
    """
    Write a structured audit log entry.
    Every AI action is logged for compliance and traceability.
    Critical for FINRA/SEC regulated environments.
    """

    log_entry = {
        "timestamp":     datetime.now().isoformat(),
        "owner":         owner,
        "action":        action,
        "status":        status,
        "session_id":    session_id,
        "doc_id":        doc_id,
        "doc_ids":       doc_ids,
        "filename":      filename,
        "question":      question,
        "answer":        answer,
        "question_type": question_type
    }

    # Read existing logs
    logs = []
    if os.path.exists(LOG_FILE):
        with open(LOG_FILE, "r") as f:
            try:
                logs = json.load(f)
            except json.JSONDecodeError:
                logs = []

    # Append new entry
    logs.append(log_entry)

    # Write back
    with open(LOG_FILE, "w") as f:
        json.dump(logs, f, indent=2)

    print(f"[AUDIT] {log_entry['timestamp']} | {owner} | {action} | {status}")


def get_audit_logs(owner: str = None) -> list:
    """
    Retrieve audit logs.
    Optionally filter by owner.
    """
    if not os.path.exists(LOG_FILE):
        return []

    with open(LOG_FILE, "r") as f:
        try:
            logs = json.load(f)
        except json.JSONDecodeError:
            return []

    # Filter by owner if provided
    if owner:
        logs = [log for log in logs if log["owner"] == owner]

    return logs