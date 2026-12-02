"""Read a Direction 3 training observation without opening scoring records."""

from pathlib import Path
import re

import numpy as np


HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PUBLIC_FIELDS = frozenset({
    "B", "S", "Y", "mask", "centers", "shape", "k0", "radius", "kernel0",
    "lower", "upper", "delta", "loss", "source_ids", "receiver_ids", "m_init",
    "tx_geometry", "rx_geometry", "tx_kind", "measured",
})


def path_safe_id(observation_id):
    if not re.fullmatch(r"[A-Za-z0-9_]+", observation_id):
        raise ValueError(f"Invalid observation identifier {observation_id!r}")
    return observation_id


def verify_online(values):
    if values.keys() != PUBLIC_FIELDS:
        raise ValueError(f"Online fields differ from the allowlist: {values.keys() ^ PUBLIC_FIELDS}")
    y, mask, incident, receiver = (values[key] for key in ("Y", "mask", "B", "S"))
    shape = tuple(values["shape"])
    nc = int(np.prod(shape))
    if (len(shape) != 2 or incident.shape != (nc, y.shape[1])
            or receiver.shape != (y.shape[0], nc) or values["centers"].shape != (nc, 2)
            or values["m_init"].shape != (nc,) or mask.shape != y.shape
            or values["source_ids"].shape != (y.shape[1],)
            or values["receiver_ids"].shape != (y.shape[0],)
            or values["tx_geometry"].shape != (y.shape[1], 2)
            or values["rx_geometry"].shape != (y.shape[0], 2)
            or any(pad < 2 * side - 1 for pad, side in zip(values["kernel0"].shape, shape, strict=True))):
        raise ValueError("Inconsistent original grid, source, or receiver dimensions")
    if not np.iscomplexobj(y) or mask.dtype != np.bool_ or not mask.any():
        raise ValueError("Expected complex observations and a nonempty Boolean fit mask")
    if not np.isfinite(y).all() or np.any(y[~mask] != 0):
        raise ValueError("Only legal training channels can contain observed values")
    if len(np.unique(values["source_ids"])) != y.shape[1] or len(np.unique(values["receiver_ids"])) != y.shape[0]:
        raise ValueError("Source or receiver IDs must identify unique physical axis entries")


def load_online(observation_id, root=DATA):
    """Return training arrays and geometry. Y and mask are receiver-by-source."""
    name = path_safe_id(observation_id)
    path = Path(root) / "online" / f"{name}.npz"
    with np.load(path, allow_pickle=False) as archive:
        if set(archive.files) != PUBLIC_FIELDS:
            raise ValueError(f"Unexpected fields in {path}")
        values = {key: archive[key] for key in archive.files}
    verify_online(values)
    for value in values.values():
        value.setflags(write=False)
    return values
