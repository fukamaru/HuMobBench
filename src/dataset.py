import json
import struct
import numpy as np

from pathlib import Path
from typing import Sequence, Any
from torch.utils.data import Dataset

from utils.data_utils import read_idx


class BasicMobilityDataset(Dataset):
    def __init__(
            self,
            idx_path: Path | str,
            bin_paths: dict[Any, Path],
            dtypes: dict[Any, Any]
    ) -> None:
        metadata, user_offsets, session_offsets = read_idx(idx_path)

        self.metadata = metadata
        self.num_users = metadata["num_users"]
        self.num_sessions = metadata["num_sessions"]
        self.user_offsets = user_offsets
        self.session_offsets = session_offsets

        self.data = {
            name: np.memmap(
                bin_path,
                dtype=dtypes[name],
                mode="r"
            ) for name, bin_path in bin_paths.items()
        }

    def __len__(self) -> int:
        return len(
            next(iter(self.data.values()))
        )

    def __getitem__(
            self, 
            idx
    ):
        return (
            data[idx]
            for data in self.data.values()
        )


class FlashbackDataset(BasicMobilityDataset):
    def __init__(
            self, 
            idx_path, 
            bin_paths, 
            dtypes
    ):
        super().__init__(idx_path, bin_paths, dtypes)

    def __getitem__(self, idx):
        """Index means uid in Flashback."""
        start_idx = self.session_offsets[self.user_offsets[idx]]
        end_idx = self.session_offsets[self.user_offsets[idx+1]]
        return (
            data[start_idx:end_idx]
            for data in self.data.values()
        )
