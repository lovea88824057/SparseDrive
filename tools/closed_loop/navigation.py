"""Navigation order used by SparseDrive's official converter and decoder."""
import numpy as np

COMMANDS = ("right", "left", "straight")


def encode_command(command):
    if command not in COMMANDS:
        raise ValueError(f"Expected one of {COMMANDS}, got {command!r}.")
    value = np.zeros(3, dtype=np.float32)
    value[COMMANDS.index(command)] = 1
    return value
