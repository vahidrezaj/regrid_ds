'''Compute dataset stats'''

import argparse
import time

import dask
import numpy as np
import xarray as xr
from dask.system import CPU_COUNT


def compute(ds_path, t_start, t_end, var_name='level', chunk=730, workers=None):
    ''' compute data store stats '''
    if ds_path.endswith(".zarr"):
        t0 = time.perf_counter()
        ds = xr.open_zarr(ds_path, chunks={"time": chunk})

        # trim:
        ds = ds.sel(time=slice(t_start, t_end))

        # (H, W) mask of valid cells, loaded once so it is not re-read per chunk:
        valid_mask = ds['valid_mask'].load() if 'valid_mask' in ds else None

        names = [
            name for name, da in ds.data_vars.items()
            if len(da.dims) == 3
        ]

        enc = ds[names[0]].encoding
        shard = enc.get('shards') or enc.get('chunks')
        da0 = ds[names[0]]
        n_chunks = len(da0.chunks[0])
        chunk_mb = chunk * np.prod(da0.shape[1:]) * 8 / 1e6  # float64 after astype
        # peak memory scales with chunk * workers.
        n_busy = min(workers or CPU_COUNT, n_chunks)
        print(f"open: {time.perf_counter() - t0:.1f} s | steps: {ds.sizes['time']} | "
              f"disk shard: {shard} | dask chunk: {chunk} steps, ~{chunk_mb:.0f} MB "
              f"(float64), {n_chunks} chunks/var | workers: {workers or CPU_COUNT} | "
              f"est. peak ~{3 * chunk_mb * n_busy / 1e3:.1f} GB", flush=True)

        t_all = time.perf_counter()
        for name in names:
            t_var = time.perf_counter()
            # float64 accumulation to avoid float32 round-off over ~1e10 values:
            x = ds[name].astype('float64')
            if valid_mask is not None:
                x = x.where(valid_mask)

            stats = xr.Dataset({
                'mean': x.mean(skipna=True),
                'std': x.std(skipna=True, ddof=0),
                'min': x.min(skipna=True),
                'max': x.max(skipna=True),
            })
            with dask.config.set(num_workers=workers):
                stats = stats.compute()

            print(f"{name}, mean: {stats['mean'].item():.4f} , std: {stats['std'].item():.4f} , "
                  f"min: {stats['min'].item():.4f} , max: {stats['max'].item():.4f} "
                  f"({time.perf_counter() - t_var:.1f} s)", flush=True)

        print(f"total compute: {time.perf_counter() - t_all:.1f} s "
              f"({len(names)} vars, chunk={chunk})", flush=True)

    else: # npz (static field, no time axis)
        with np.load(ds_path) as f:
            x = f[var_name].astype('float64')
        mean = np.nanmean(x)
        std = np.nanstd(x)
        min_val = np.nanmin(x)
        max_val = np.nanmax(x)
        print(f"{var_name}, mean: {mean:.4f} , std: {std:.4f} , "
              f"min: {min_val:.4f} , max: {max_val:.4f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--ds_path', default='data/hbm_baltic_sea/ocean.zarr',
                        help='path to a .zarr store or .npz file')
    parser.add_argument('--t_start', default='2013-12-01T01:00')
    parser.add_argument('--t_end', default='2023-12-15T23:00')
    parser.add_argument('--var_name', default='level',
                        help='variable to read from an .npz file (ignored for .zarr)')
    parser.add_argument('--chunk', type=int, default=730,
                        help='dask time chunk (steps); best as a multiple of the store\'s time_shard')
    parser.add_argument('--workers', type=int, default=None,
                        help='dask threads (default: all cores)')
    args = parser.parse_args()

    compute(args.ds_path, args.t_start, args.t_end, args.var_name, args.chunk, args.workers)
