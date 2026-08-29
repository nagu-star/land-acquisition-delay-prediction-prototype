import hashlib
import os

# Default user store with hashed passwords (SHA-256 + salt)
# Admin: Admin@123
# Officer: Officer@123
# Auditor: Auditor@123

def _hash_password(password: str, salt: str = "SIH_LAND_ACQ_2026_SALT") -> str:
    """Hash password using SHA-256 with a fixed salt for security."""
    return hashlib.sha256((salt + password).encode('utf-8')).hexdigest()

USERS_DB = {
    "admin": {
        "username": "admin",
        "name": "System Administrator",
        "role": "Admin",
        "department": "Central Ministry / Project Oversight",
        "password_hash": _hash_password("Admin@123")
    },
    "officer": {
        "username": "officer",
        "name": "Rajesh Kumar (District Collector / Revenue Officer)",
        "role": "Officer",
        "department": "Revenue & Land Acquisition Cell",
        "password_hash": _hash_password("Officer@123")
    },
    "auditor": {
        "username": "auditor",
        "name": "Dr. Ananya Sharma (Public Auditor / Vigilance)",
        "role": "Auditor",
        "department": "National Infrastructure Audit Bureau",
        "password_hash": _hash_password("Auditor@123")
    }
}

ROLE_PERMISSIONS = {
    "Admin": {
        "view_overview": True,
        "view_risk_table": True,
        "view_detail_shap": True,
        "predict_new": True,
        "view_gis_map": True,
        "continuous_learning_ingest": True,
        "continuous_learning_retrain": True,
        "manage_model_versions": True,
        "external_api_access": True,
        "view_audit_logs": True,
        "export_audit_logs": True
    },
    "Officer": {
        "view_overview": True,
        "view_risk_table": True,
        "view_detail_shap": True,
        "predict_new": True,
        "view_gis_map": True,
        "continuous_learning_ingest": True,
        "continuous_learning_retrain": False,
        "manage_model_versions": False,
        "external_api_access": True,
        "view_audit_logs": False,
        "export_audit_logs": False
    },
    "Auditor": {
        "view_overview": True,
        "view_risk_table": True,
        "view_detail_shap": True,
        "predict_new": False,
        "view_gis_map": True,
        "continuous_learning_ingest": False,
        "continuous_learning_retrain": False,
        "manage_model_versions": False,
        "external_api_access": False,
        "view_audit_logs": True,
        "export_audit_logs": True
    }
}

def authenticate_user(username, password):
    """Authenticate username and password. Returns user object or None."""
    username = username.strip().lower()
    if username in USERS_DB:
        user = USERS_DB[username]
        if user["password_hash"] == _hash_password(password):
            return {
                "username": user["username"],
                "name": user["name"],
                "role": user["role"],
                "department": user["department"]
            }
    return None

def check_permission(role: str, permission: str) -> bool:
    """Check if a role has a specific permission."""
    return ROLE_PERMISSIONS.get(role, {}).get(permission, False)
