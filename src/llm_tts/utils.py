import hashlib
import json
import re
from pathlib import Path

import numpy as np


class PathEncoder(json.JSONEncoder):
    """Custom JSON encoder that handles Path objects."""

    def default(self, obj):
        if isinstance(obj, Path):
            return str(obj)
        return super().default(obj)


def convert_numpy_types(obj):
    """Convert numpy types to native Python types for JSON serialization.

    Parameters
    ----------
    obj : any
        Object that may contain numpy types.

    Returns
    -------
    any
        Object with numpy types converted to native Python types.
    """
    if isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    elif isinstance(obj, dict):
        return {key: convert_numpy_types(value) for key, value in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy_types(item) for item in obj]
    elif isinstance(obj, tuple):
        return [convert_numpy_types(item) for item in obj]
    else:
        return obj


def sanitize_name(name: str, *, omit_org: bool = False) -> str:
    """Sanitize a name for use in a filename."""
    if omit_org:
        if "/" in name:
            name = name.split("/")[-1]
        if "--" in name:
            name = name.split("--")[-1]
    return re.sub(r"[^a-zA-Z0-9]", "_", name.lower())


def hash_dict(d: dict, length: int = 4) -> str:
    """Hashes a dictionary using SHAKE-256 and returns the hexdigest.

    Parameters
    ----------
    d : dict
        The dictionary to hash.
    length : int, optional
        Length of the hash in bytes, by default 4.
        The actual hexdigest length will be twice this value.

    Returns
    -------
    str
        The hexdigest of the hashed dictionary.
    """
    d_enc = json.dumps(d, sort_keys=True, cls=PathEncoder).encode()
    return hashlib.shake_256(d_enc).hexdigest(length // 2)
