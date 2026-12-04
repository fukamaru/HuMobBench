import json
import struct
import numpy as np
from pathlib import Path

import torch
from torch import Tensor


def read_idx(
        path: str | Path,
) -> tuple[dict, np.memmap, np.memmap]:
    with open(path, "rb") as f:
        magic, version, header_len = struct.unpack(
            "<8sII", f.read(16)
        )
        metadata = json.loads(f.read(header_len))
        data_offset = f.tell()

        num_users = metadata["num_users"] + 1
        num_sessions = metadata["num_sessions"] + 1

        dtype = np.dtype("<u8")

    user_offsets = np.memmap(
        path,
        dtype=dtype,
        mode="r",
        offset=data_offset,
        shape=(num_users, )
    )

    session_offsets = np.memmap(
        path,
        dtype=dtype,
        mode="r",
        offset=data_offset + num_users * dtype.itemsize,
        shape=(num_sessions, )
    )

    return metadata, user_offsets, session_offsets


def read_userwise_offsets(
        idx,
        user_offsets,
        session_offsets
) -> tuple[int, int]:
    start, end = user_offsets[idx], user_offsets[idx+1]
    return session_offsets[start], session_offsets[end]


def read_user_sessionwise_offsetss(
        user_idx,
        session_idx,
        user_offsets,
        session_offsets
) -> tuple[int, int]:
    start, end = user_offsets[user_idx], user_offsets[user_idx+1]
    userwise_session_offsets = session_offsets[start:end+1]
    return userwise_session_offsets[session_idx], userwise_session_offsets[session_idx+1]


def sequence_mask(
        lengths: Tensor,
        seq_len: int,
        device: torch.device | str | None = None
) -> Tensor:
    device = lengths.device if device is None else device
    positions = torch.arange(seq_len, device=device)
    return positions.unsqueeze(0) < lengths.unsqueeze(1)
