import os
import json
import uuid
import datetime
import pandas as pd

LOGS_DIR = os.path.join(os.path.dirname(os.path.dirname(__file__)), 'logs')
JSON_LOG_PATH = os.path.join(LOGS_DIR, 'audit_trail.json')
CSV_LOG_PATH = os.path.join(LOGS_DIR, 'audit_trail.csv')

def _ensure_logs_dir():
    os.makedirs(LOGS_DIR, exist_ok=True)
    if not os.path.exists(JSON_LOG_PATH):
        with open(JSON_LOG_PATH, 'w') as f:
            json.dump([], f)

def log_event(username: str, role: str, action: str, status: str = "SUCCESS", details: dict = None, ip_address: str = "127.0.0.1"):
    """
    Log an event to the audit trail.
    """
    _ensure_logs_dir()
    
    event_entry = {
        "event_id": str(uuid.uuid4())[:8],
        "timestamp": datetime.datetime.now().isoformat(),
        "username": username or "Anonymous",
        "role": role or "Guest",
        "action": action,
        "status": status,
        "details": json.dumps(details) if isinstance(details, dict) else str(details or ""),
        "ip_address": ip_address
    }
    
    try:
        # Append to JSON
        with open(JSON_LOG_PATH, 'r+') as f:
            try:
                logs = json.load(f)
            except json.JSONDecodeError:
                logs = []
            logs.insert(0, event_entry) # Most recent first
            f.seek(0)
            json.dump(logs, f, indent=2)
            f.truncate()
        
        # Append to CSV
        df_entry = pd.DataFrame([event_entry])
        if not os.path.exists(CSV_LOG_PATH):
            df_entry.to_csv(CSV_LOG_PATH, index=False)
        else:
            df_entry.to_csv(CSV_LOG_PATH, mode='a', header=False, index=False)
    except Exception as e:
        print(f"Error writing audit log: {e}")
        
    return event_entry

def get_audit_logs(limit: int = 200, action_filter: str = None, role_filter: str = None, search_term: str = None):
    """
    Retrieve formatted audit logs for display and security review.
    """
    _ensure_logs_dir()
    if not os.path.exists(JSON_LOG_PATH):
        return pd.DataFrame(columns=["event_id", "timestamp", "username", "role", "action", "status", "details", "ip_address"])
    
    try:
        with open(JSON_LOG_PATH, 'r') as f:
            logs = json.load(f)
        
        if not logs:
            return pd.DataFrame(columns=["event_id", "timestamp", "username", "role", "action", "status", "details", "ip_address"])
            
        df = pd.DataFrame(logs)
        
        if action_filter and action_filter != "All":
            df = df[df['action'] == action_filter]
        if role_filter and role_filter != "All":
            df = df[df['role'] == role_filter]
        if search_term:
            term = search_term.lower()
            df = df[
                df['username'].str.lower().str.contains(term, na=False) |
                df['action'].str.lower().str.contains(term, na=False) |
                df['details'].str.lower().str.contains(term, na=False) |
                df['event_id'].str.lower().str.contains(term, na=False)
            ]
            
        return df.head(limit)
    except Exception as e:
        print(f"Error reading audit logs: {e}")
        return pd.DataFrame(columns=["event_id", "timestamp", "username", "role", "action", "status", "details", "ip_address"])
