#!/usr/bin/env python3
"""Bound Parquet row groups without changing frame data or schema metadata."""
import argparse
import os
from pathlib import Path
import tempfile
from itertools import zip_longest

import pyarrow as pa
import pyarrow.parquet as pq


def repack_dataset(root, rows_per_group=64):
    for path in sorted((Path(root)/'data').rglob('*.parquet')):
        source = pq.ParquetFile(path)
        if all(source.metadata.row_group(i).num_rows <= rows_per_group
               for i in range(source.num_row_groups)):
            continue
        print(f'Repacking {path} into groups of {rows_per_group} frames', flush=True)
        fd, name = tempfile.mkstemp(prefix=path.name+'.', suffix='.tmp', dir=path.parent)
        os.close(fd)
        temporary = Path(name)
        try:
            with pq.ParquetWriter(temporary, source.schema_arrow, compression='snappy',
                                  use_dictionary=True) as writer:
                for batch in source.iter_batches(batch_size=rows_per_group):
                    writer.write_table(pa.Table.from_batches([batch]), row_group_size=rows_per_group)
            repaired = pq.ParquetFile(temporary)
            if not source.schema_arrow.equals(repaired.schema_arrow, check_metadata=True):
                raise ValueError(f'Schema changed while repacking {path}')
            # Compare every field, including exact image bytes and int64 timestamps,
            # before replacing the existing file.
            for before, after in zip_longest(source.iter_batches(batch_size=rows_per_group),
                                            repaired.iter_batches(batch_size=rows_per_group)):
                if before is None or after is None or not before.equals(after):
                    raise ValueError(f'Frame data changed while repacking {path}')
            repaired.close()
            source.close()
            temporary.chmod(path.stat().st_mode & 0o777)
            temporary.replace(path)
            print('Verified: all frame values and image bytes unchanged.', flush=True)
        finally:
            source.close()
            temporary.unlink(missing_ok=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('datasets', nargs='+', type=Path)
    args = parser.parse_args()
    for root in args.datasets:
        repack_dataset(root)
