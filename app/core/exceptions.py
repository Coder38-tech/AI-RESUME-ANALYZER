class AppBaseError(Exception):
    def __init__(self, message: str):
        self.message = message
        super().__init__(self.message)


class InvalidPDFError(AppBaseError):
    pass


class EmptyPDFError(AppBaseError):
    pass


class PDFSizeLimitError(AppBaseError):
    pass


class LLMError(AppBaseError):
    pass