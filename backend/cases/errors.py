"""Domain exceptions for the Justitia Case Workspace (Milestone 3.1)."""

from __future__ import annotations


class CaseWorkspaceError(Exception):
    """Base error for case workspace operations."""


class CaseNotFoundError(CaseWorkspaceError):
    """Raised when a requested case does not exist or is not visible under RLS."""


class CaseClosedError(CaseWorkspaceError):
    """Raised when a mutating action is attempted on a closed (read-only) case (FR-21)."""


class CaseConfirmationError(CaseWorkspaceError):
    """Raised when destructive case confirmation text does not match the case name (FR-72)."""


class DocumentNotFoundError(CaseWorkspaceError):
    """Raised when a requested case document does not exist or is not visible under RLS."""


class DocumentValidationError(CaseWorkspaceError):
    """Raised when an uploaded file fails type, magic-byte, or size validation (FR-24)."""


class CasePermissionError(CaseWorkspaceError):
    """Raised when the database refuses an action this member's role does not allow (FR-11)."""


class DocumentStateError(CaseWorkspaceError):
    """Raised when a document's processing status does not allow the action."""
