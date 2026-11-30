"""Training-only access for Track B's crossed-grid benchmark."""
from __future__ import annotations

import json
from pathlib import Path
import numpy as np

HERE = Path(__file__).resolve().parent
DATA = HERE / "data"
PUBLIC_KEYS = frozenset(("B", "S", "Y", "mask", "centers", "radius", "k0", "delta",
                         "tx_angles", "rx_points", "metadata"))
GEOMETRY_KEYS = frozenset(("B", "S", "centers", "radius", "k0", "tx_angles", "rx_points"))
PACKED_KEYS = frozenset(("Y", "delta", "metadata", "geometry"))
NOISE_LEVELS = (.05, .10)


def cases(data=DATA):
    with (Path(data) / "registry.json").open() as handle:
        return json.load(handle)["objects"]


def public_path(object_id, noise, data=DATA):
    if Path(object_id).name != object_id:
        raise ValueError("Expected an opaque object ID")
    index = NOISE_LEVELS.index(float(noise))
    return Path(data) / "online" / f"{object_id}_n{5 + 5 * index:02d}.npz"


def load_public(path):
    """Open one standalone observation, without a paired or withheld archive."""
    path = Path(path)
    with np.load(path, allow_pickle=False) as z:
        keys = frozenset(z.files)
        if keys not in (PUBLIC_KEYS, PACKED_KEYS) or z["Y"].ndim != 2 or z["delta"].ndim:
            raise ValueError(f"Expected one training observation in {path}")
        metadata = json.loads(z["metadata"].item())
        if metadata["noise_level"] not in NOISE_LEVELS:
            raise ValueError(f"Unexpected noise level in {path}")
        if keys == PUBLIC_KEYS:
            public = {key: z[key] for key in PUBLIC_KEYS - {"metadata", "delta"}}
        else:
            geometry = z["geometry"].item()
            if geometry != f'ports_{metadata["coarse"]}.npz':
                raise ValueError(f"Unexpected public geometry file {geometry}")
            with np.load(path.parent / geometry, allow_pickle=False) as ports:
                if set(ports.files) != GEOMETRY_KEYS:
                    raise ValueError("The geometry sidecar must have only fixed acquisition fields")
                public = {key: ports[key] for key in GEOMETRY_KEYS}
            public.update(Y=z["Y"], mask=np.ones(z["Y"].shape, dtype=bool))
        public["delta"] = float(z["delta"])
    return public, metadata
