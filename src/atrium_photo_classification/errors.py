"""Errors reported to the user without a traceback."""


class ToolError(Exception):
    """An error in the input or the environment that the user can fix.

    ``detail`` goes only to the terminal, never into the run's crate, so
    ids and paths of input images stay out of the paradata.
    """

    def __init__(self, message: str, detail: str | None = None):
        super().__init__(message)
        self.detail = detail
