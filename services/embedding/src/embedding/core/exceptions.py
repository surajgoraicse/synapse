class ModelLoadError(Exception):
    """Raised when the embedding model cannot be loaded."""


class ModelUnavailableError(Exception):
    """Raised when the model service cannot accept inference requests."""
