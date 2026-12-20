"""
Memory-efficient Dataset loader for Alfa Connectome Parquet sequences.
Streams row groups without loading the entire 29GB train.parquet into RAM.
"""

from typing import Tuple, List, Optional
import numpy as np
import pyarrow.parquet as pq
import torch
from torch.utils.data import Dataset, DataLoader
from utils import FEATURE_COLUMNS, TARGET_COLUMNS, SEQUENCE_LENGTH, validate_sequence


class ParquetSequenceDataset(Dataset):
    """Loads complete 20,000-step sequences on demand from parquet row groups."""
    def __init__(self, parquet_path: str, max_sequences: Optional[int] = None, indices: Optional[List[int]] = None):
        self.parquet_path = parquet_path
        self.parquet = pq.ParquetFile(parquet_path)
        total_rg = self.parquet.num_row_groups
        if indices is not None:
            self.indices = indices
        elif max_sequences is not None:
            self.indices = list(range(min(max_sequences, total_rg)))
        else:
            self.indices = list(range(total_rg))

    def __len__(self) -> int:
        return len(self.indices)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        rg_idx = self.indices[idx]
        table = self.parquet.read_row_group(rg_idx, use_threads=False)
        seq_id, need_pred = validate_sequence(table)

        # Extract features (20000, 112)
        features = np.column_stack([table[c].to_numpy() for c in FEATURE_COLUMNS]).astype(np.float32)
        # Extract targets (20000, 2)
        targets = np.column_stack([table[c].to_numpy() for c in TARGET_COLUMNS]).astype(np.float32)
        # Mask: is_scored (if present) & need_prediction
        if "is_scored" in table.schema.names:
            mask = table["is_scored"].to_numpy().astype(bool) & need_pred
        else:
            mask = need_pred # In train.parquet, is_scored is not given, so all need_pred rows are used

        return (
            torch.from_numpy(features),
            torch.from_numpy(targets),
            torch.from_numpy(mask),
        )
