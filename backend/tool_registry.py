"""Server-owned catalogue of NOVA integrations with explicit permission scopes."""
TOOLS = [
    {"id": "web_search", "name": "Web research", "description": "Search public web listings through a fixed provider and return source links and snippets.", "status": "available", "permissions": ["public_web_search"]},
    {"id": "knowledge_base", "name": "Knowledge base", "description": "Search shared core knowledge; access the signed-in user’s private documents only after Use my library is enabled.", "status": "available", "permissions": ["read_shared_core_knowledge", "read_own_knowledge"]},
    {"id": "code_workspace", "name": "Code workspace", "description": "Access only repositories explicitly approved by the user.", "status": "planned", "permissions": ["read_approved_repositories", "write_approved_repositories"]},
    {"id": "file_tools", "name": "File tools", "description": "Extract text from files explicitly uploaded by the user.", "status": "planned", "permissions": ["read_user_uploaded_files"]},
    {"id": "calendar", "name": "Calendar", "description": "Read or create events after provider authorisation.", "status": "planned", "permissions": ["read_calendar", "create_calendar_events"]},
    {"id": "voice_vision", "name": "Voice and vision", "description": "Process user-submitted audio and images.", "status": "planned", "permissions": ["process_user_submitted_audio", "process_user_submitted_images"]},
    {"id": "automation_scheduler", "name": "Automation scheduler", "description": "Run reminders and recurring tasks after explicit consent.", "status": "planned", "permissions": ["create_user_approved_schedules", "send_user_approved_reminders"]},
]


def list_tools() -> list[dict]:
    return [dict(tool, permissions=list(tool["permissions"])) for tool in TOOLS]
