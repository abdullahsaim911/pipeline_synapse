"""Framework-free errors that services raise for their callers."""


class ServiceError(Exception):
    """A failure the end user should see, with its HTTP-equivalent status.

    Services raise this instead of FastAPI's ``HTTPException`` so they do not
    depend on the web framework. Routers built with
    ``api.errors.ServiceErrorRoute`` turn it into an HTTP response with the
    same status code and ``detail``.
    """

    def __init__(self, status_code: int, detail: str):
        super().__init__(detail)
        self.status_code = status_code
        self.detail = detail
