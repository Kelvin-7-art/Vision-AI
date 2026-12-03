from .core import MODELS


def required(name):
    path = MODELS / name
    if not path.is_file():
        raise FileNotFoundError(f"Supply models/{name}. See README → Model setup.")
    return path
