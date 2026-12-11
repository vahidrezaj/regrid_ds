'''
Dataset-agnostic read -> regrid -> write preprocessing class. Source-specific logic
(HBM, NEMO, ...) lives entirely in each source's `dataset.reader_fn`.
'''

import json
import logging
import os
from datetime import datetime, timedelta
from pathlib import Path
from time import monotonic

import numpy as np
import xarray as xr
from hydra.utils import instantiate
from omegaconf import OmegaConf

from grid_interp import RegridPipeline, create_local_metric_grid
from land_mask import LAND_MASK_FILE, load_land_mask
from writers import ZarrDataWriter, save_static_npz

logger = logging.getLogger(__name__)


def _to_plain(value):
    ''' resolve an OmegaConf node to a plain python object; pass through non-config values '''
    return OmegaConf.to_container(value, resolve=True) if OmegaConf.is_config(value) else value


def _fmt_duration(seconds):
    ''' format a duration in seconds as H:MM:SS '''
    return str(timedelta(seconds=int(seconds)))


class PreProcessing:
    '''
    Read NetCDF source files, regrid them onto a common target grid, and write the
    result to a Zarr store, one source file (or one row of paired queued files -- see
    `domain.file_match`, whose rows may be geographic regions to mosaic, as for HBM,
    or per-variable files to merge into one dataset, as for NEMO) at a time. Progress
    is checkpointed to disk after every file so a crashed or interrupted run can be
    resumed by re-instantiating with the same config instead of starting over.

    Parameters
    ----------
    cfg : DictConfig
        Merged Hydra config with (at least) the following keys:

        - `dataset.folder` : source files subfolder, joined with `base_path`.
        - `dataset.variable_names` : source variable names to read/regrid.
        - `dataset.variable_attrs` : optional per-variable rename/attrs override,
          forwarded to `ZarrDataWriter`.
        - `dataset.interp_method` / `dataset.fill_method` : passed to `RegridPipeline`.
        - `dataset.land_mask` : bool, default `False`. `True` loads the domain's shared
          `land_mask.npz` from `output_path` (built by `mode=land_mask`, see `land_mask.py`).
        - `dataset.pair_vars_list` : optional list of `[u, v]` variable-name pairs that
          need rotation-aware regridding, passed to `RegridPipeline`.
        - `dataset.reader_fn` : a `_partial_: true` target instantiated into `loader_fn`,
          called with a list of file paths (one per region) and returning a matching
          list of opened datasets.
        - `dataset.name` : used to look up this dataset's entry in `domain.file_match`/
          `file_range`.
        - `dataset.source` : e.g. `"hbm"`, `"nemo"`. Stripped as a `f"{source}_"` prefix
          from `dataset.name` to get `self.dataset_name`, used for the checkpoint/output
          filename (`ocean.zarr` rather than `hbm_ocean.zarr`) -- source disambiguation
          lives in `output_path` instead (`${dataset.source}_${domain.name}`).
        - `dataset.file_ext` : source file extension to glob for, default `".nc"`.
        - `dataset.file_batch` : optional, default 1. Files popped from each queue per
          iteration, read and concatenated along time before regridding + writing. Use it
          for datasets split into many short files (e.g. hourly), so each Zarr shard is
          rewritten once per batch instead of once per file. The checkpoint advances one
          batch at a time.
        - `dataset.static` : bool, default `False`. `True` marks a time-invariant
          source (e.g. a bathymetry raster): no `time_vector`/`ZarrDataWriter`/
          per-file checkpoint, just one regrid, saved to a `.npz` file. See
          `_process_static`.
        - `domain.file_match` : dict of `{dataset_name: [token, ...] or null}`.
          Each token becomes one queue of files matching that token anywhere in the
          filename (`data_path.glob("*" + token + "*" + file_ext)`, sorted); a missing
          entry or `null` falls back to a single unfiltered queue. Queues are advanced
          in lockstep (so all rows must have equal file counts) and handed to the
          reader function together, one file per row per call. What each row *represents*
          is entirely up to the reader: geographic regions to mosaic (HBM, token is a filename
          prefix), or per-variable files to merge into one dataset (NEMO, token is a filename
          suffix before the extension).
        - `domain.file_range` : dict of `{dataset_name: [start, end] or null}`, same
          per-dataset shape as `file_match` (and, like it, never applies to a static
          dataset). When present and non-null for `dataset.name`, slices that dataset's
          queue to the `[start, end]` filenames (inclusive) before processing, saving
          reads on files outside the range of interest. Matched by name against the
          first region only, same slice applied to every region. Either bound may be
          `null` to leave that end open; a missing/typo'd bound behaves the same way --
          see `_apply_file_range`.
        - `domain.domain_size` / `grid_size` / `lat_0` / `lon_0` : passed to
          `create_local_metric_grid` to build the target grid.
        - `domain.from_to` / `ts` : start/end timestamps and step (hours) defining
          `time_vector`, the full output time axis. Unused when `dataset.static` is `True`.
        - `domain.time_chunk` / `time_shard` / `clevel` : forwarded to `ZarrDataWriter`
          (`time_shard` optional, null/absent = no sharding).
          Unused when `dataset.static` is `True`.
        - `domain.time_batch` : optional, default None. Max source time steps regridded and
          written at once, so peak memory is bounded regardless of how long each file is.
          `null` = whole file at once.
        - `output_path` : base directory for the checkpoint file and Zarr store /
          `.npz` file.
        - `verbose` : bool, default `False`. `True` raises the module logger to
          `DEBUG`, adding skip reasons and per-step (read/regrid/write) timings on
          top of the always-on per-file `INFO` progress line.
        - `mode` : one of `"run"` (default), `"dry_run"`, `"check"`. `"dry_run"`
          skips creating/opening the output Zarr store, so `__init__` has no disk
          side effects -- call `report()` instead of `__call__()` to log a summary
          (file counts, checkpoint status, time range/step, target grid, output
          path/chunking) without processing anything. `"check"` is handled entirely
          in `run.py` and never reaches this class.

    base_path : str or Path, optional
        Prepended to `cfg.dataset.folder`.

    Call
    ----
    For time-series datasets, `__call__()` runs the full loop: for each row of files
    still queued (in priority order, per `RegridPipeline`), read and regrid the ones
    falling inside `time_vector`, write them to the Zarr store, then update/delete the
    checkpoint. Safe to call again on an already-completed instance (no-op, since its
    checkpoint file is gone).

    For static datasets (`dataset.static: true`), `__call__()` instead delegates to
    `_process_static`: reads and regrids the (single) row of files once and saves the
    result to a `.npz` file, skipping entirely if that file already exists.
    '''
    def __init__(self, cfg, base_path=""):
        self.dataset_name = cfg.dataset.name.removeprefix(f"{cfg.dataset.source}_")
        self.verbose = bool(cfg.get("verbose", False))
        dry_run = cfg.get("mode", "run") == "dry_run"
        logger.setLevel(logging.DEBUG if self.verbose else logging.INFO)

        self.data_path = Path(base_path) / Path(cfg.dataset.folder)
        self.out_path = Path(cfg.output_path)
        if not dry_run:
            self.out_path.mkdir(parents=True, exist_ok=True)

        self.variable_names = list(cfg.dataset.variable_names)
        self.variable_attrs = _to_plain(cfg.dataset.get("variable_attrs", None))
        self.static = bool(cfg.dataset.get("static", False))
        file_ext = cfg.dataset.get("file_ext", ".nc")
        # files read + regridded + written per iteration (see _read_batch)
        self.file_batch = max(1, int(cfg.dataset.get("file_batch", None) or 1))

        # init checkpoint with available files (time-series datasets only):
        self.cp_path = self.out_path / f"checkpoint_{self.dataset_name}.tmp"
        self.avail_files = []
        if not self.static and self.cp_path.exists():
            with self.cp_path.open("r", encoding="utf-8") as f:
                self.avail_files = [[Path(p) for p in row] for row in json.load(f)]
            logger.info(
                "[%s] resuming from checkpoint: %d file(s) remaining",
                self.dataset_name, len(self.avail_files[0]) if self.avail_files[0] else 0,
            )

        tokens = _to_plain(cfg.domain.file_match.get(cfg.dataset.name)) or [""]
        fresh_files = [
            sorted(self.data_path.glob(("*" + tok + "*" if tok else "*") + file_ext))
            for tok in tokens
        ]

        file_range = _to_plain(cfg.domain.get("file_range", {}) or {}).get(cfg.dataset.name)
        if not self.static and file_range and fresh_files and fresh_files[0]:
            fresh_files = self._apply_file_range(fresh_files, file_range)

        # original queue length, for reporting progress when resuming from a checkpoint
        self.total_files_all = len(fresh_files[0]) if fresh_files and fresh_files[0] else 0

        if len(self.avail_files) == 0:
            self.avail_files = fresh_files

        # check length mismatch
        region_lengths = [len(row) for row in self.avail_files]
        self.length_mismatch = len(set(region_lengths)) > 1
        if self.length_mismatch and not dry_run:
            raise ValueError(f"file count mismatch across dataset regions: {region_lengths}")
        self.total_files = (len(self.avail_files[0])
                            if self.avail_files and self.avail_files[0] else 0)

        # generate target grid:
        self.grid_origin = (cfg.domain.lat_0, cfg.domain.lon_0)
        self.domain_size = cfg.domain.domain_size
        self.grid_size = cfg.domain.grid_size
        self.alpha_deg = cfg.domain.get("alpha_deg", 0.0)
        self.target_grid = create_local_metric_grid(
            domain_size_km= self.domain_size,
            grid_size= self.grid_size,
            lat_0= self.grid_origin[0],
            lon_0= self.grid_origin[1],
            proj_type= 'aeqd',
            alpha_deg= self.alpha_deg,
        )

        # file reader function:
        self.loader_fn = instantiate(cfg.dataset.reader_fn)

        # shared land mask (see land_mask.py), only needed for a real run
        self.uses_land_mask = bool(cfg.dataset.get("land_mask", False))
        land_mask = None
        if self.uses_land_mask and not dry_run:
            land_mask = load_land_mask(self.out_path, self.target_grid)

        # regrid pipeline: caches per-region xesmf regridders
        self.fill_method = cfg.dataset.get("fill_method", None)
        self.regrid_pipeline = RegridPipeline(
            target_grid=self.target_grid,
            variable_names=self.variable_names,
            interp_method=_to_plain(cfg.dataset.interp_method),
            pair_vars_list=_to_plain(cfg.dataset.get("pair_vars_list", [])),
            land_mask=land_mask,
            fill_method=self.fill_method,
        )

        if self.static:
            # no time axis: one-shot regrid, saved as .npz (see _process_static)
            self.npz_path = self.out_path / f"{self.dataset_name}.npz"
            return

        # time vector:
        self.time_vector = np.arange(
            np.datetime64(cfg.domain.from_to[0]),
            np.datetime64(cfg.domain.from_to[1]),
            np.timedelta64(cfg.domain.ts, "h"),
        )

        # optional time-axis interpolation (e.g. 3-hourly ERA5 onto an hourly grid):
        # [method, max_gap (hours)], or null/absent to disable
        time_interp = _to_plain(cfg.dataset.get("time_interp_method", None))
        self.time_interp_method, self.time_interp_max_gap = (
            time_interp if time_interp is not None else (None, None)
        )

        # dataset writer:
        self.zarr_path = self.out_path / f"{self.dataset_name}.zarr"
        self.time_chunk = cfg.domain.time_chunk
        self.time_shard = cfg.domain.get("time_shard", None)
        # source time steps regridded + written at once (bounds peak memory), None = whole file
        time_batch = cfg.domain.get("time_batch", None) or 0
        self.time_batch = int(time_batch) if time_batch > 0 else None

        if dry_run:
            # no need to initialize ZarrDataWriter. skip creating/opening Zarr fole on disk
            return

        self.writer = ZarrDataWriter(
            zarr_path= self.zarr_path,
            time_vector= self.time_vector,
            variable_names= self.variable_names,
            target_grid= self.target_grid,
            variable_attrs= self.variable_attrs,
            time_chunk=self.time_chunk,
            time_shard=self.time_shard,
            clevel=cfg.domain.clevel,
            extend=bool(cfg.get("extend", False)),
        )
        # extend=true: source steps up to the store's last written one are already there
        # (overlap with the old run), so they're trimmed instead of regridded + rewritten
        last = self.writer.last_written
        self.extend_after = last[0] if cfg.get("extend", False) and last is not None else None
        # before any data, so a store with a different land mask fails early
        self.writer.write_land_mask(land_mask)

    def report(self):
        ''' log a summary of what __call__ would do, without touching any data '''
        logger.info("[%s] source: %s", self.dataset_name, self.data_path)
        if self.uses_land_mask:
            npz_path = self.out_path / LAND_MASK_FILE
            status = "found" if npz_path.exists() else "MISSING, run mode=land_mask first"
            logger.info("[%s] land mask: %s (%s)", self.dataset_name, npz_path, status)
        logger.info("[%s] fill_method: %s", self.dataset_name, self.fill_method)

        if self.length_mismatch:
            logger.warning(
                "[%s] file count mismatch across regions: %s (would raise on a real run)",
                self.dataset_name, [len(row) for row in self.avail_files],
            )

        if self.static:
            done = self.npz_path.exists()
            logger.info(
                "[%s] static, %d region(s) -> %s (%s)",
                self.dataset_name, len(self.avail_files), self.npz_path,
                "already exists, would skip" if done else "would regrid now",
            )
            return

        if not self.static and self.cp_path.exists():
            logger.info(
                "[%s] checkpoint %s: %d/%d files done, %d remaining",
                self.dataset_name, self.cp_path,
                self.total_files_all - self.total_files, self.total_files_all,
                self.total_files,
            )
        else:
            logger.info(
                "[%s] no checkpoint, fresh start: %d files across %d region(s)",
                self.dataset_name, self.total_files_all, len(self.avail_files),
            )

        ts = self.time_vector[1] - self.time_vector[0]
        logger.info(
            "[%s] time range: %s -> %s (%d steps, ts=%s)",
            self.dataset_name, self.time_vector[0], self.time_vector[-1],
            len(self.time_vector), ts,
        )
        logger.info(
            "[%s] target grid: origin=(lat=%s, lon=%s), domain_size=%skm, "
            "resolution=%.2fkm (grid_size=%d), alpha_deg=%s",
            self.dataset_name, *self.grid_origin, self.domain_size,
            (self.target_grid['x'][1] - self.target_grid['x'][0]) / 1000,
            self.grid_size, self.alpha_deg,
        )
        logger.info(
            "[%s] output: %s (time_chunk=%d, time_shard=%s, time_batch=%s, file_batch=%d)",
            self.dataset_name, self.zarr_path, self.time_chunk, self.time_shard,
            self.time_batch, self.file_batch,
        )

    def __call__(self):
        ''' read -> regrid -> write ; static datasets run once, others loop per file '''
        print('='*80)
        print(' '*30, f'[{self.dataset_name}] -- {datetime.now().astimezone():%Y-%m-%d}')
        print('='*80)

        if self.static:
            self._process_static()
            return

        # loop over files:
        start_time = monotonic()
        processed = 0
        busy_s = 0.0  # time spent on processed files only, for avg/ETA
        skipped_steps = 0
        while self.avail_files and self.avail_files[0]:
            iter_start = monotonic()
            files = [row[:self.file_batch] for row in self.avail_files]

            # read files (file_batch per region, concatenated along time):
            ds_list = self._read_batch(files)
            read_time = monotonic()

            # trim time out of the time_vector range:
            time = ds_list[0].time.values
            time = np.asarray(time, dtype=self.time_vector.dtype)
            time_mask = (time >= self.time_vector[0]) & \
                        (time <= self.time_vector[-1])
            if self.extend_after is not None:
                time_mask &= time > self.extend_after
            if self.time_interp_method is None:
                # keep only steps on the domain.ts grid (e.g. hourly source, ts=3).
                # With time_interp_method, _fill_time_gaps resamples onto it instead.
                on_grid = np.isin(time, self.time_vector)
                skipped_steps += int((time_mask & ~on_grid).sum())
                time_mask &= on_grid
            time = time[time_mask]
            if time.size == 0:
                # this file doesn't have data in the range of time_vector
                logger.debug("[%s] skipping %s (outside time range)", self.dataset_name, files)
                for src in ds_list:
                    src.close()
                self.avail_files = [row[self.file_batch:] for row in self.avail_files]
                self._update_cp()
                continue

            # regrid + write in time batches, so memory doesn't scale with file length
            regrid_s = write_s = 0.0
            in_range = np.flatnonzero(time_mask)
            batch = self.time_batch or in_range.size
            for b0 in range(0, in_range.size, batch):
                batch_mask = np.zeros_like(time_mask)
                batch_mask[in_range[b0:b0 + batch]] = True
                t0 = monotonic()

                # regridding into the target grid:
                ds = self.regrid_pipeline(ds_list, batch_mask)

                # fill gaps left by a source coarser than domain.ts
                # (e.g. 3-hourly on an hourly grid)
                ds = self._fill_time_gaps(ds)
                t1 = monotonic()

                # write Zarr dataset:
                self.writer.write(ds)
                self.writer.write_valid_mask(self.regrid_pipeline.valid_mask)
                del ds
                regrid_s += t1 - t0
                write_s += monotonic() - t1

            for src in ds_list:
                src.close()
            del ds_list
            write_time = monotonic()

            # update avail_files and chekpoint, only after the whole batch is written
            self.avail_files = [row[self.file_batch:] for row in self.avail_files]
            self._update_cp()

            processed += len(files[0])
            busy_s += write_time - iter_start
            remaining = len(self.avail_files[0]) if self.avail_files else 0
            elapsed = write_time - start_time
            avg = busy_s / processed
            eta = avg * remaining
            pct = 100 * (self.total_files - remaining) / self.total_files
            names = ", ".join(
                row[0].name if len(row) == 1 else f"{row[0].name}..{row[-1].name}" for row in files
            )
            logger.info(
                "[%s] %04.1f%% done, %d left | %s | %.1fmin (avg %.1fs/file, elapsed %s, ETA %s)",
                self.dataset_name, pct, remaining, names, (write_time - iter_start)/60,
                avg, _fmt_duration(elapsed), _fmt_duration(eta),
            )
            logger.debug(
                "[%s] step timings: read %.1fs, regrid %.1fs, write %.1fs",
                self.dataset_name, read_time - iter_start, regrid_s, write_s,
            )

        # everything completed successfully, so let's delete cp file :)
        self.cp_path.unlink(missing_ok=True)
        logger.info(
            "[%s] completed: %d files processed in %s",
            self.dataset_name, processed, _fmt_duration(monotonic() - start_time),
        )
        if skipped_steps:
            logger.info(
                "[%s] skipped %d source steps not on the domain.ts grid", self.dataset_name,
                skipped_steps,
            )
        valid = self.regrid_pipeline.valid_mask
        if valid is not None:
            ocean = (~self.regrid_pipeline.land_mask).sum()
            logger.info(
                "[%s] valid_mask: %d of %d ocean cells never gap-filled in this run",
                self.dataset_name, valid.sum(), ocean,
            )

    def _read_batch(self, files):
        ''' read `files` (one list per region, same length) and concat each region along time.
        loader_fn still gets one file per region per call, as with file_batch=1 '''
        per_file = [self.loader_fn(list(step)) for step in zip(*files)]
        if len(per_file) == 1:
            return per_file[0]

        ds_list = []
        for parts in zip(*per_file):  # regroup by region
            # NOTE: keep lat/lon etc. from the first file instead of loading + comparing them
            # across every file. join="exact" still raises if the grid differs.
            # Duplicate times keep the later file, as overwriting did per file.
            ds = xr.concat(
                parts, dim="time", data_vars="minimal", coords="minimal",
                compat="override", join="exact",
            ).drop_duplicates("time", keep="last")
            ds.set_close(lambda parts=parts: [p.close() for p in parts])
            ds_list.append(ds)
        return ds_list

    def _fill_time_gaps(self, ds):
        '''
        Linearly interpolate ds (already on the target grid) to every time_vector step within
        its time span. Fills gaps when the source is coarser than domain.ts (e.g. 3-hourly
        ERA5 on an hourly grid). Does nothing if dataset.time_interp_method is not set.

        Also inserts in the last written value from the store to bridge gaps across file
        boundaries, but only when that value is within time_interp_max_gap hours. So a
        missing file is never silently filled with a straight line. The same time_interp_max_gap
        limit is also enforced *inside* ds's own native time axis
        '''
        if self.time_interp_method is None:
            return ds

        last = self.writer.last_written
        if last is not None:
            last_time, last_vals = last
            gap_h = (ds["time"].values.min() - last_time) / np.timedelta64(1, "h")
            if 0 < gap_h <= self.time_interp_max_gap:
                boundary = xr.Dataset(
                    {var: (("time", "y", "x"), vals[None]) for var, vals in last_vals.items()},
                    coords={"time": [last_time]},
                )
                ds = xr.concat([boundary, ds], dim="time")

        if ds.sizes["time"] < 2:
            # a single point has no slope to interpolate along
            return ds

        real_times = ds["time"].values
        target_times = self.time_vector[
            (self.time_vector >= real_times.min()) & (self.time_vector <= real_times.max())
        ]
        interpolated = ds.interp(time=target_times, method=self.time_interp_method)

        idx = np.searchsorted(real_times, target_times).clip(1, len(real_times) - 1)
        gap_h = (real_times[idx] - real_times[idx - 1]) / np.timedelta64(1, "h")
        too_big = (gap_h > self.time_interp_max_gap) & ~np.isin(target_times, real_times)
        interpolated = interpolated.where(~xr.DataArray(too_big, dims="time"))
        return interpolated

    def _apply_file_range(self, fresh_files, file_range):
        ''' slice every region's file queue to the [start, end] window found by name in the first 
        region (files are assumed pre-sorted by date). Both bounds are inclusive and `null` leaves
        that end of the window open'''
        start, end = file_range
        names = [p.name for p in fresh_files[0]]
        total = len(names)
        start_idx = names.index(start) if start in names else 0
        end_idx = names.index(end) if end in names else total - 1
        sliced = [row[start_idx:end_idx + 1] for row in fresh_files] # // both sides inclusive
        logger.info(
            "[%s] file_range: %s -> %s (%d/%d files)",
            self.dataset_name, sliced[0][0].name, sliced[0][-1].name, len(sliced[0]), total,
        )
        return sliced

    def _update_cp(self):
        ''' update checkpoint file '''
        tmp_path = self.cp_path.with_name(self.cp_path.name + ".part")
        with tmp_path.open("w", encoding="utf-8") as f:
            json.dump([[str(p) for p in row] for row in self.avail_files], f)
        os.replace(tmp_path, self.cp_path)

    def _process_static(self):
        ''' one-shot regrid + save for time-invariant datasets (e.g. bathymetry) '''
        if self.npz_path.exists():
            logger.info("[%s] %s already exists, skipping", self.dataset_name, self.npz_path)
            return

        files = [row[0] for row in self.avail_files]
        ds_list = self.loader_fn(files)

        ds = self.regrid_pipeline(ds_list, None)

        arrays = {
            self._store_name(var): np.asarray(ds[var].values)
            for var in self.variable_names
        }
        land_mask = self.regrid_pipeline.land_mask
        if land_mask is not None:
            arrays["land_mask"] = land_mask
            arrays["valid_mask"] = self.regrid_pipeline.valid_mask
        save_static_npz(self.npz_path, arrays, self.target_grid)

    def _store_name(self, var):
        ''' source variable name -> name to use in the output, per variable_attrs '''
        if not self.variable_attrs:
            return var
        return self.variable_attrs.get(var, {}).get("name", var)
