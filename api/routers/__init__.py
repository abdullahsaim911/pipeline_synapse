"""
API routers package.

``api.main`` includes these in a fixed order; the auth and voice routers live
with their features (``api/auth.py``, ``voice/routes.py``).
"""

from .explanation_requests import router as explanation_requests_router
from .learning_history import router as learning_history_router
from .library import router as library_router
from .personal_storage import router as personal_storage_router
from .quiz import router as quiz_router
from .video import router as video_router

__all__ = [
    "explanation_requests_router",
    "learning_history_router",
    "library_router",
    "personal_storage_router",
    "quiz_router",
    "video_router",
]
