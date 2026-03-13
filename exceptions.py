class InputError(Exception):
    """This error appears if user input is incorrect."""
    pass


class LogicalError(Exception):
    """This error appears if we should do things permitted by logic."""
    pass
