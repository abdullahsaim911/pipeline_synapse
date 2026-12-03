"""Public API URLs built by the backend (never filesystem paths)."""

from urllib.parse import quote


def explanation_audio_url(intervention_id: str, output_mode: str) -> str:
    """The resource that serves one generated explanation MP3."""
    return (
        f"/video/intervention/{quote(intervention_id, safe='')}/audio"
        f"?output_mode={quote(output_mode, safe='')}"
    )
