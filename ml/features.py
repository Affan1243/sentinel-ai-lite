"""Feature engineering: turn raw flow columns into numeric model inputs."""
import numpy as np
import pandas as pd

FEATURE_COLUMNS = ["dst_port", "is_tcp", "duration", "packets", "bytes", "log_bytes", "bytes_per_packet",
                   "failed_logins", "connections_per_min", "is_external"]


def make_features(flows: pd.DataFrame) -> pd.DataFrame:
    f = pd.DataFrame(index=flows.index)
    f["dst_port"] = flows["dst_port"]
    f["is_tcp"] = (flows["protocol"] == "TCP").astype(int)
    f["duration"] = flows["duration"]
    f["packets"] = flows["packets"]
    f["bytes"] = flows["bytes"]
    f["log_bytes"] = np.log1p(flows["bytes"])
    f["bytes_per_packet"] = flows["bytes"] / flows["packets"].clip(lower=1)
    f["failed_logins"] = flows["failed_logins"]
    f["connections_per_min"] = flows["connections_per_min"]
    f["is_external"] = (~flows["dst_ip"].astype(str).str.startswith("10.")).astype(int)
    return f[FEATURE_COLUMNS]
