"""Problems the user can fix (a recording with no speech, words the aligner doesn't know...)."""


class Problem(ValueError):
    """Something the user can fix: a code for the log, and a message in plain words saying
    what to do, ready to show as it is (the page shows the message, not the code)."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
