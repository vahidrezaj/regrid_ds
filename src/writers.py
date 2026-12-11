'''
Dataset-agnostic output: `save_static_npz` for time-invariant sources (e.g. bathymetry),
`ZarrDataWriter` for the time-series Zarr store.

The output Zarr store always contains:
    - <vars>        (time, lat, lon)
    - time          (time,)   : full time axis (domain.from_to, ts)
    - y, x          (y,), (x,): grid axes in metres
    - lat, lon      (y, x)    : 2D geolocation (use instead of spatial_ref when grid is rotated)
    - spatial_ref   scalar    : CF projection info (AEQD centre)
    - missing_mask  (time,)   : True where a timestep has no source data
And conditionally:
    - alpha_ref     scalar    : grid rotation in degrees (only if alpha_deg != 0)
    - interp_mask   (time,)   : True where a timestep was time-interpolated (only after fill_gaps)
    - land_mask     (y, x)    : True = land / NaN in data (only if land_mask=True)
    - valid_mask    (y, x)    : True = real data at every timestep (only if land_mask=True)

Static .npz (bathymetry.npz)
    - <vars>     (y, x)
    - lat, lon   (y, x)    : 2D geolocation
    - y, x       (y,), (x,): grid axes in metres
    - crs        scalar    : projection info
    - alpha_ref  scalar    : grid rotation in degrees (only if grid is rotated)
    - land_mask  (y, x)    : True = land (both bathymetry configs use land_mask=True)
    - valid_mask (y, x)    : True = real data at every timestep

land_mask.npz (built once by mode=land_mask, shared per source/domain):
    - land_mask  (y, x)    : True = land
    - covered    (y, x)    : True = inside the ocean model's coverage (used for diagnostics only)
    - lat, lon   (y, x)    : 2D geolocation
    - y, x       (y,), (x,): grid axes in metres
    - crs        scalar    : projection info
'''

import logging
import os
from pathlib import Path

import dask.array as da
import numpy as np
import xarray as xr
import zarr
from zarr.codecs import BloscCodec

logger = logging.getLogger(__name__)


def save_static_npz(path, arrays: dict, target_grid: dict):
    '''
    save a dict of time-invariant arrays + grid metadata to a .npz file.

    arrays : dict of {store_name: np.ndarray}
    target_grid : as returned by `create_local_metric_grid`
    '''
    payload = {
        **arrays,
        "lat": np.asarray(target_grid["lat"]),
        "lon": np.asarray(target_grid["lon"]),
        "y": np.asarray(target_grid["y"]),
        "x": np.asarray(target_grid["x"]),
        "crs": np.array(target_grid["crs"], dtype=object),
    }
    alpha_deg = target_grid.get("alpha_deg", 0.0)
    if alpha_deg != 0.0:
        payload["alpha_ref"] = np.asarray(alpha_deg)

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    tmp_path = path.with_suffix(path.suffix + ".part")
    with tmp_path.open("wb") as f:
        np.savez(f, **payload)
    os.replace(tmp_path, path)


def replace_time_steps(zarr_path, var, time, data):
    '''
    Overwrite `var` at the given timestamps of a saved store with `data` (T, H, W), in place.
    Replaced steps get missing_mask=False; interp_mask and valid_mask are left untouched.
    '''
    time = np.atleast_1d(np.asarray(time, dtype="datetime64[ns]"))
    data = np.asarray(data)

    store = zarr.open_group(zarr_path, mode="a")
    arr = store[var]
    if data.shape != (len(time), *arr.shape[1:]):
        raise ValueError(f"data shape {data.shape} doesn't match "
                         f"({len(time)}, {arr.shape[1]}, {arr.shape[2]})")

    with xr.open_zarr(zarr_path, consolidated=True) as ds:
        stored_time = ds["time"].values.astype("datetime64[ns]")
    positions = np.searchsorted(stored_time, time)
    bad = (positions >= len(stored_time)) | (stored_time[np.minimum(positions, len(stored_time) - 1)] != time)
    if bad.any():
        raise ValueError(f"times not in store: {time[bad]}")

    arr[positions, :, :] = data.astype(arr.dtype)
    store["missing_mask"][positions] = False
    logger.info("[%s] replaced %d steps of %s", Path(zarr_path).name, len(time), var)



class ZarrDataWriter:
    '''
    Pre-allocate a Zarr store sized for the full run and fill it in incrementally,
    one array per variable plus a `missing_mask` marking which timestamps have been written.

    Parameters
    ----------
    zarr_path : str or Path
        Output .zarr store location. Created if missing; if it already exists, its configuration
        is validated against the parameters below instead of being re-initialized.
    time_vector : np.ndarray of np.datetime64
        Full time axis for the run (e.g. the entire multi-year period), sorted ascending.
        `write()` maps each chunk's timestamps onto this axis by exact match.
    variable_names : list of str
        Variables expected in each `ds` passed to `write()`, keyed by their *source* name.
    target_grid : dict
        Target grid, as returned by `create_local_metric_grid`: 'lat', 'lon' (2-D, shape (y, x)),
        'y', 'x' (1-D projected coords, metres), 'crs' (CF grid-mapping attrs dict from
        `CRS.to_cf()`), and 'alpha_deg' (grid rotation -- saved as a separate 'alpha_ref'
        variable, only when non-zero).
    variable_attrs : dict, optional
        `{source_name: {"name": store_name, "units": ..., ...}}`. When a source variable has an
        entry here, its data is stored under `store_name` instead of `source_name`, and these
        attrs are used verbatim instead of `ds[var].attrs`
    time_chunk : int, default 24
        Number of timesteps per Zarr chunk along the time axis: the smallest unit a reader
        decompresses.
    time_shard : int or None, default None
        Number of timesteps per Zarr v3 shard (one file on disk holding
        `time_shard // time_chunk` chunks, each readable on its own). Must be a multiple of
        `time_chunk`. None disables sharding (one file per chunk).
    clevel : int, default 3
        Blosc/zstd compression level.
    dtype : np.floating, default np.float32
        Storage dtype for data variables. Must be floating-point.
    extend : bool, default False
        If an existing store's time axis is a strict prefix of `time_vector` (same start and
        step, later end), grow it instead of raising (see `_extend_time`).

    Notes
    -----
    Gaps in the source data (timestamps never passed to `write()`) are
    left as NaN with `missing_mask=True`, rather than written explicitly.
    '''

    # attrs we manage ourselves; never overwritten by source variable attrs
    _RESERVED_ATTRS = {"grid_mapping", "_FillValue", "missing_value"}

    def __init__(
        self,
        zarr_path,
        time_vector: np.ndarray,
        variable_names,
        target_grid,
        variable_attrs=None,
        time_chunk=24,
        time_shard=None,
        clevel=3,
        dtype=np.float32,
        extend=False,
    ):
        if not np.issubdtype(dtype, np.floating):
            raise ValueError(
                "dtype must be floating-point: unwritten cells are read back "
                "as fill_value=NaN"
            )
        if time_shard is not None and time_shard % time_chunk != 0:
            raise ValueError(
                f"time_shard ({time_shard}) must be a multiple of time_chunk ({time_chunk})"
            )

        self.zarr_path = zarr_path
        self.time_vector = np.asarray(time_vector)
        self.variable_names = list(variable_names)
        self.grid = target_grid
        self.variable_attrs = variable_attrs or {}
        self.time_chunk = time_chunk
        self.time_shard = time_shard
        self.clevel = clevel
        self.dtype = dtype
        self.extend = extend

        # variables whose descriptive attrs have already been captured
        self._attrs_written = set()

        # source name -> name actually used in the store:
        self._store_name = {
            var: self.variable_attrs.get(var, {}).get("name", var)
            for var in self.variable_names
        }
        store_names = list(self._store_name.values())
        if len(set(store_names)) != len(store_names):
            raise ValueError(f"duplicate target variable names in variable_attrs: {store_names}")

        if os.path.exists(self.zarr_path):
            n_stored = self._validate_existing()
            if n_stored < len(self.time_vector):
                self._extend_time(n_stored)
        else:
            self._initialize()

        self.store = zarr.open_group(self.zarr_path, mode="a")

        self._has_land_mask = "land_mask" in self.store
        self._has_valid_mask = "valid_mask" in self.store

        # most recently written (time, {var: values}), or None if nothing has been written yet
        # used for time interpolation when enabled in config
        written = ~np.asarray(self.store["missing_mask"][:], dtype=bool)
        idx = np.flatnonzero(written)
        if idx.size:
            i = int(idx[-1])
            self.last_written = (
                self.time_vector[i],
                {var: self.store[self._store_name[var]][i] for var in self.variable_names},
            )
        else:
            self.last_written = None

    def _validate_existing(self):
        ''' check an existing store matches this writer's configuration, return its time length.
        With `extend`, the stored time axis may also be a strict prefix of `time_vector` '''
        existing = xr.open_zarr(self.zarr_path, consolidated=True)
        try:
            stored_time = existing["time"].values
            n_stored = len(stored_time)
            if not np.array_equal(stored_time, self.time_vector):
                # NOTE: only a later end is allowed, any other change would shift old data
                is_prefix = (
                    n_stored < len(self.time_vector)
                    and np.array_equal(self.time_vector[:n_stored], stored_time)
                )
                if not (self.extend and is_prefix):
                    hint = (" (only the from_to end can move later; extend=true to grow it)"
                            if is_prefix else "")
                    raise ValueError(
                        f"time_vector mismatch with existing store at {self.zarr_path}{hint}"
                    )

            missing = set(self._store_name.values()) - set(existing.data_vars)
            if missing:
                raise ValueError(
                    f"existing store at {self.zarr_path} is missing variables: {missing}"
                )

            h, w = self.grid['lat'].shape
            if existing.sizes["y"] != h or existing.sizes["x"] != w:
                raise ValueError(
                    f"grid shape mismatch with existing store at {self.zarr_path}"
                )

            # resuming with a changed layout would silently keep the store's old one
            store_enc = existing[self._store_name[self.variable_names[0]]].encoding
            store_shards = store_enc.get("shards")
            store_shards = tuple(store_shards) if store_shards else None
            new_shards = (self.time_shard, h, w) if self.time_shard else None
            if tuple(store_enc["chunks"]) != (self.time_chunk, h, w) or store_shards != new_shards:
                raise ValueError(
                    f"chunk layout mismatch with existing store at {self.zarr_path}: "
                    f"chunks={store_enc['chunks']}, shards={store_enc.get('shards')} vs "
                    f"time_chunk={self.time_chunk}, time_shard={self.time_shard}"
                )

            existing_crs = existing["spatial_ref"].attrs
            new_crs = self.grid['crs']
            for key in ("latitude_of_projection_origin", "longitude_of_projection_origin"):
                if not np.isclose(existing_crs.get(key, np.nan), new_crs.get(key, np.nan)):
                    raise ValueError(
                        f"CRS origin mismatch with existing store at {self.zarr_path}: "
                        f"{key}={new_crs.get(key)!r} vs stored {existing_crs.get(key)!r}"
                    )

            new_alpha = self.grid.get('alpha_deg', 0.0)
            existing_alpha = float(existing["alpha_ref"].values) if "alpha_ref" in existing else 0.0
            if not np.isclose(existing_alpha, new_alpha):
                raise ValueError(
                    f"alpha_deg mismatch with existing store at {self.zarr_path}: "
                    f"{new_alpha!r} vs stored {existing_alpha!r}"
                )

            # CRS origin/alpha_deg alone still doesn't capture domain_size/grid_size drift
            # Compare the actual coordinate arrays too
            if not (np.allclose(existing["lat"].values, self.grid["lat"], atol=1e-6)
                    and np.allclose(existing["lon"].values, self.grid["lon"], atol=1e-6)):
                raise ValueError(
                    f"lat/lon grid mismatch with existing store at {self.zarr_path} "
                    "(domain_size/grid_size may have changed)"
                )
        finally:
            existing.close()
        return n_stored

    def _extend_time(self, n_stored):
        '''
        Grow every time-dim array of the existing store from `n_stored` to len(time_vector).
        New steps are NaN with missing_mask=True, old data is untouched (only the last
        partial shard file is rewritten).
        NOTE: metadata is consolidated last, so a crash before that still shows the old axis
        and rerunning with extend=true just redoes this (resizing is idempotent).
        '''
        nt = len(self.time_vector)
        tail = slice(n_stored, nt)
        group = zarr.open_group(self.zarr_path, mode="a", use_consolidated=False)

        time_arrays = {
            name: arr for name, arr in group.arrays()
            if (arr.metadata.dimension_names or (None,))[0] == "time"
        }
        for name, arr in time_arrays.items():
            if name != "time":
                arr.resize((nt, *arr.shape[1:]))

        # new steps of the old last partial chunk: set explicitly, don't trust its padding
        for name in self._store_name.values():
            arr = time_arrays[name]
            end = min(-(-n_stored // arr.chunks[0]) * arr.chunks[0], nt)
            if end > n_stored:
                arr[n_stored:end] = np.nan
        time_arrays["missing_mask"][tail] = True
        if "interp_mask" in time_arrays:
            time_arrays["interp_mask"][tail] = False

        # time last: encoded with the store's own units/calendar
        t = time_arrays["time"]
        values, _, _ = xr.coding.times.encode_cf_datetime(
            self.time_vector[tail], t.attrs["units"], t.attrs.get("calendar"), dtype=t.dtype,
        )
        t.resize((nt,))
        t[tail] = values

        zarr.consolidate_metadata(self.zarr_path)

        with xr.open_zarr(self.zarr_path, consolidated=True) as ds:
            if not np.array_equal(ds["time"].values, self.time_vector):
                raise RuntimeError(f"extending {self.zarr_path} gave a wrong time axis")
        logger.info(
            "extended %s: %d -> %d steps (%s -> %s)", self.zarr_path, n_stored, nt,
            self.time_vector[n_stored], self.time_vector[-1],
        )

    def _initialize(self):
        ''' init Zarr dataset '''

        nt = len(self.time_vector)
        h, w = self.grid['lat'].shape

        coords = {
            "time": self.time_vector,
            "y": ("y", self.grid['y'], {
                "units": "m",
                "standard_name": "projection_y_coordinate",
            }),
            "x": ("x", self.grid['x'], {
                "units": "m",
                "standard_name": "projection_x_coordinate",
            }),
            "lat": (("y", "x"), self.grid['lat'], {
                "units": "degrees_north",
                "standard_name": "latitude",
            }),
            "lon": (("y", "x"), self.grid['lon'], {
                "units": "degrees_east",
                "standard_name": "longitude",
            }),
            # CF grid-mapping variable: dummy scalar value, real content is attrs
            "spatial_ref": ((), 0, self.grid['crs']),
        }

        alpha_deg = self.grid.get('alpha_deg', 0.0)
        if alpha_deg != 0.0:
            alpha_ref_desc = (
                "Clockwise rotation (in degrees) of the grid's local +y axis from true north "
                "(see alpha_deg in grid_interp.py). Only present when the grid is rotated; its "
                "absence means +y aligns with true north. Note: spatial_ref describes the "
                "unrotated projection and does not account for this rotation. Always use the "
                "explicit 2D lat/lon arrays for geolocation."
            )
            # only saved when the grid is actually rotated
            coords["alpha_ref"] = ((), alpha_deg, {
                "long_name": "grid rotation angle",
                "units": "degrees",
                "description": alpha_ref_desc,
            })

        ds = xr.Dataset(coords=coords, attrs={"Conventions": "CF-1.8"})

        compressor = BloscCodec(
            cname="zstd",
            clevel=self.clevel,
            shuffle="bitshuffle",
        )

        # dask chunks must line up with the on-disk file unit (shard if sharded, else chunk)
        file_chunk = self.time_shard or self.time_chunk

        # lazy initailization:
        encoding = {}
        for var in self.variable_names:
            store_name = self._store_name[var]
            ds[store_name] = (
                ("time", "y", "x"),
                da.empty((nt, h, w), chunks=(file_chunk, h, w), dtype=self.dtype),
                {"grid_mapping": "spatial_ref"},
            )
            encoding[store_name] = {
                "chunks": (self.time_chunk, h, w),
                "compressors": [compressor],
                "fill_value": np.nan,
            }
            if self.time_shard:
                encoding[store_name]["shards"] = (self.time_shard, h, w)

        # True  = timestamp has not been written
        # False = timestamp has been written
        # (1-D and tiny, one bool per timestep: a single chunk, like the time coordinate)
        ds["missing_mask"] = (
            "time",
            da.empty(nt, chunks=(nt,), dtype=bool),
        )
        encoding["missing_mask"] = {
            "chunks": (nt,),
            "fill_value": True,
        }

        # 2-D coords: one chunk each (zarr would otherwise auto-split them into several files)
        encoding["lat"] = {"chunks": (h, w)}
        encoding["lon"] = {"chunks": (h, w)}

        # Create only the Zarr structure/metadata:
        ds.to_zarr(
            self.zarr_path,
            mode="w",
            encoding=encoding,
            compute=False,
        )

        zarr.consolidate_metadata(self.zarr_path)

    def write(self, ds: xr.Dataset):
        """Write a chunk of already-regridded data into the Zarr store.

        `ds` must have a `time` coordinate and a data variable for each of
        `self.variable_names`. Timestamps not present in `ds` are simply
        left untouched. gaps in the source data are represented by
        omission (they stay at fill_value=NaN / missing_mask=True), not by
        writing NaN explicitly.
        """

        missing = set(self.variable_names) - set(ds.data_vars)
        if missing:
            raise ValueError(f"Missing variables: {missing}")

        time = ds["time"].values

        # Find positions in global time_vector:
        positions = np.searchsorted(self.time_vector, time)

        # check: searchsorted can return an out-of-bounds index
        in_bounds = positions < len(self.time_vector)
        matched = np.zeros(len(time), dtype=bool)
        matched[in_bounds] = self.time_vector[positions[in_bounds]] == time[in_bounds]
        if not np.all(matched):
            raise ValueError(f"time values not found in time_vector: {time[~matched]}")

        last_i = int(np.argmax(time))
        last_values = {}
        attrs_changed = False
        for var in self.variable_names:
            store_name = self._store_name[var]

            values_arr = ds[var].transpose("time", "y", "x").values
            self.store[store_name][positions, :, :] = values_arr
            last_values[var] = values_arr[last_i]

            # keep attrs (units, long_name, ...)
            if var not in self._attrs_written:
                # from variable_attrs, if None form the source variable
                override = self.variable_attrs.get(var)
                source_attrs = override if override is not None else ds[var].attrs
                var_attrs = {
                    k: v for k, v in source_attrs.items()
                    if k not in self._RESERVED_ATTRS and k != "name"
                }
                if var_attrs:
                    self.store[store_name].attrs.update(var_attrs)
                    attrs_changed = True
                self._attrs_written.add(var)

        self.last_written = (self.time_vector[int(positions[last_i])], last_values)

        # False = data exists
        self.store["missing_mask"][positions] = False

        if attrs_changed:
            # consolidated metadata to update attrs from its original file
            zarr.consolidate_metadata(self.zarr_path)

    def write_land_mask(self, land_mask):
        '''
        Save the static (y, x) land mask (True = land)
        No-op if `land_mask` is None or the store already has the same one; raises if
        it has a different one (data written with two masks can't be mixed).
        '''
        if land_mask is None:
            return
        if self._has_land_mask:
            store = zarr.open_group(self.zarr_path, mode="r")
            stored = np.asarray(store["land_mask"][:], dtype=bool)
            if not np.array_equal(stored, np.asarray(land_mask, dtype=bool)):
                raise ValueError(
                    f"{self.zarr_path} has a different land_mask than the current "
                    "land_mask.npz: delete the store and rerun"
                )
            return
        xr.Dataset({
            "land_mask": (("y", "x"), np.asarray(land_mask, dtype=bool), {
                "long_name": "land mask",
                "description": "True = land, NaN in the data variables. Shared by every "
                               "dataset of this source/domain (land_mask.npz)",
            }),
        }).to_zarr(
            self.zarr_path, mode="a", consolidated=True,
            encoding={"land_mask": {"chunks": land_mask.shape}},
        )
        self._has_land_mask = True

    def write_valid_mask(self, valid_mask):
        '''
        Save the static (y, x) valid mask (True = real data, not land or gap fill), ANDed
        with the stored one so a resumed run keeps only cells valid in both. No-op if None.
        '''
        if valid_mask is None:
            return
        valid_mask = np.asarray(valid_mask, dtype=bool)
        if self._has_valid_mask:
            store = zarr.open_group(self.zarr_path, mode="a")
            stored = np.asarray(store["valid_mask"][:], dtype=bool)
            if not np.array_equal(stored, stored & valid_mask):
                store["valid_mask"][:] = stored & valid_mask
            return
        xr.Dataset({
            "valid_mask": (("y", "x"), valid_mask, {
                "long_name": "valid data mask",
                "description": "True = real regridded data in every timestep; False = land "
                               "or gap-filled (see fill_method). Use it to evaluate on real "
                               "data only",
            }),
        }).to_zarr(
            self.zarr_path, mode="a", consolidated=True,
            encoding={"valid_mask": {"chunks": valid_mask.shape}},
        )
        self._has_valid_mask = True

    def close(self):
        '''No-op in the current impelmentation:
        writes go straight through the zarr array API and, so there is nothing left to flush.'''
