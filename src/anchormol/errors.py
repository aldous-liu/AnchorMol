"""Error types for AnchorMol."""


class AnchorMolError(Exception):
    """Base class for all AnchorMol errors."""


class AssetError(AnchorMolError):
    """Raised when required model assets are missing, corrupt or tampered with."""


class ManifestError(AssetError):
    """Raised when ARTIFACTS_MANIFEST.json is missing fields or disagrees with files."""


class InputError(AnchorMolError):
    """Raised for malformed or incomplete inference requests."""


class PubChemFingerprintError(InputError):
    """Raised when a PubChem 881-bit fingerprint cannot be decoded.

    Per the release contract missing PubChem 881-bit fingerprints are never
    silently substituted; callers must pass an explicit value, provide a
    local cache entry, allow the optional network path, or explicitly opt in
    to the degraded zero fallback.
    """


class SealViolation(AnchorMolError):
    """Raised when a sealed-test sentinel is detected.

    The sentinel enforces a hard failure *before* any model asset is loaded
    and before any output directory is created.
    """


class DegradedMode(AnchorMolError):
    """Raised when degraded (zero PubChem) mode is not explicitly allowed."""


class ConfigConflictError(AnchorMolError):
    """Raised when from_dir() is called for the same assets root with a different configuration."""
