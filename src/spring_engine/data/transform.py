import calendar
import numpy as np
import pandas as pd
from scipy.stats import circmean, median_abs_deviation
import xarray as xr

def compose_labels(df, trans_gap, cycle_gap):
    """
    Extracts phenophase event onset labels and curates according to the following rules:

        - For a specific plant individual, an event onset is assigned as the midpoint between a positive (1)
          phenophase observation and the nearest preceding negative (0) phenophase observation occurring within
          `trans_gap` days.
        - An event onset is accepted only if no prior event onsets from any plant individual at the corresponding site
          exist within the preceding `cycle_gap` days. This effectively retains the earliest detected phenophase at each
          site for every phenological cycle.

    Calculates event onset day of year and its trigonometric representation. Extracts spatial coordinates for each
    unique site represented in the curated phenophase onset labels.

    Args:
        df (pd.DataFrame): Phenology DataFrame with fixed column schema (enforced in pipeline.clean).
        trans_gap (int): Maximum observer cadence window (e.g., 14 days between observations) for 0 -> 1 transitions.
        cycle_gap (int): Minimum days between phenophase onsets (typically quasi-annual cycles) at a given site.

    Returns:
        tuple[pd.DataFrame, pd.DataFrame]:
            - labels: Curated phenophase onset labels with added columns [onset_date, onset_doy, sin_doy, cos_doy].
            - label_sites: Unique label site coordinates with columns [latitude, longitude].
    """
    df = df.sort_values(['site_id', 'individual_id', 'observation_date'])

    df['prev_status'] = df.groupby(['site_id', 'individual_id'])['phenophase_status'].shift(1)
    df['prev_date'] = df.groupby(['site_id', 'individual_id'])['observation_date'].shift(1)

    is_trans = (df['prev_status'] == 0) & (df['phenophase_status'] == 1)
    valid_gap = (df['observation_date'] - df['prev_date']) <= pd.Timedelta(days=trans_gap)

    pool = df[is_trans & valid_gap].copy()
    pool['onset_date'] = pool['prev_date'] + (pool['observation_date'] - pool['prev_date']) / 2

    labels = (
        pool.groupby('site_id', group_keys=True)
        .apply(_filter_consecutive_onsets, cycle_gap)
        .reset_index(level='site_id')
        .drop(columns=['prev_status', 'prev_date'])
    )

    labels['onset_doy'] = labels['onset_date'].dt.dayofyear
    days_in_year = np.where(labels['onset_date'].dt.is_leap_year, 366, 365)

    # Time is a flat circle
    theta = 2 * np.pi * (labels['onset_doy'] - 1) / days_in_year
    labels['sin_doy'] = np.sin(theta).astype(np.float32)
    labels['cos_doy'] = np.cos(theta).astype(np.float32)

    label_sites = labels[['site_id', 'latitude', 'longitude']].drop_duplicates().reset_index(drop=True)

    return labels, label_sites

def _filter_consecutive_onsets(site_group, cycle_gap):
    """
    Filters event onsets for a site, retaining records separated by more than `cycle_gap` days.

    Args:
        site_group (pd.DataFrame): Site-specific subset of plant individuals with a valid phenophase transition.
        cycle_gap (int): Minimum days between phenophase onsets (typically quasi-annual cycles) at a given site.

    Returns:
        pd.DataFrame: Filtered event onset records.
    """
    last_onset = pd.NaT
    cycle_delta = pd.Timedelta(days=cycle_gap)
    cycle_indices = []

    site_group = site_group.sort_values('onset_date')

    for idx, row in site_group.iterrows():
        if pd.isna(last_onset) or (row['onset_date'] - last_onset) > cycle_delta:
            cycle_indices.append(idx)
            last_onset = row['onset_date']

    return site_group.loc[cycle_indices]

def flag_seasonal_outliers(df, k=3.5, period=365.25, min_scale=1.0):
    """
    Flags seasonal outliers relative to a dominant unimodal seasonal cluster by comparing offsets from the circular mean
    to a Gaussian-normalized median absolute deviation.

    Args:
        df (pd.DataFrame): Curated phenophase onset labels, including column 'onset_doy'.
        k (float): Coefficient of the robust scale (i.e., number of sigmas). Defaults to 3.5.
        period (float): Maximum principal value of the circular variable (lower bound is zero). Defaults to 365.25.
        min_scale (float): Lower bound on the robust scale. Guards against MAD ≈ 0 for tight clusters. Defaults to 1.0.

    Returns:
        pd.DataFrame: Curated phenophase onset labels with added boolean column 'is_seasonal_outlier'.

    Raises:
        ValueError: If 'onset_doy' contains NaN values (raised by 'circmean').
    """
    s = df['onset_doy']

    center = circmean(s, high=period, low=0, nan_policy='raise')
    offsets = (s - center + period / 2) % period - period / 2 # Wrap offsets to [-period / 2, period / 2)
    scale = max(median_abs_deviation(offsets, scale='normal'), min_scale)

    return df.assign(is_seasonal_outlier=offsets.abs() > k * scale)

def subset_weather(ds, label_sites):
    """
    Subsets the weather dataset to nearest grid cells for all label sites, then removes duplicate grid cells. This
    prunes the spatial domain prior to downstream feature engineering so that features are computed only for unique
    grid cells associated with label sites.

    Args:
        ds (xr.Dataset): Weather dataset with dimensions [time, lat, lon].
        label_sites (pd.DataFrame): Unique label sites DataFrame with columns [site_id, latitude, longitude].

    Returns:
        tuple[xr.Dataset, pd.DataFrame]:
            subset: Weather subset with dimensions [time, cell_id].
            crosswalk: Mapping of label `site_id` to weather `cell_id`.

    Notes:
        Triggers eager evaluation after spatial pruning, as downstream feature engineering is substantially more
        efficient on the materialized weather subset.
    """
    ds = _assign_cell_id(ds)

    lat = xr.DataArray(label_sites['latitude'], dims='cell')
    lon = xr.DataArray(label_sites['longitude'], dims='cell')

    matched = ds.sel(lat=lat, lon=lon, method='nearest')
    crosswalk = pd.DataFrame({'site_id': label_sites['site_id'].to_numpy(), 'cell_id': matched['cell_id'].values})

    subset = (
        matched.swap_dims({'cell': 'cell_id'})
        .drop_duplicates(dim='cell_id')
        .drop_vars('cell')
        .load() # IMPORTANT: materialize lazy dataset
    )

    return subset, crosswalk

def _assign_cell_id(ds):
    """
    Assigns a unique integer ID to each grid cell as a 2D coordinate. These IDs are deterministic across time
    (e.g., yearly partitions) for a grid with fixed spatial ordering and shape.

    Args:
        ds (xr.Dataset): Weather dataset with dimensions [time, lat, lon].

    Returns:
        xr.Dataset: Weather dataset with dimensions [time, lat, lon] and added coordinates [cell_id(lat, lon)].

    """
    n_lat, n_lon = ds.sizes['lat'], ds.sizes['lon']
    cell_id = np.arange(n_lat * n_lon, dtype=np.int32).reshape(n_lat, n_lon)

    return ds.assign_coords(cell_id=(('lat', 'lon'), cell_id))

def engineer_thermal_features(ds, chill_bounds, gdd_bounds):
    """
    Derives winter chill and growing degree-day (GDD) features from daily temperature ranges. Approximates relative
    chill accumulation via the fractional overlap between `chill_bounds` and [tmin, tmax]. Calculates daily heat
    accumulation using a modified GDD formula that clips temperatures to `gdd_bounds` before averaging.

    Args:
        ds (xr.Dataset): Weather dataset with data variables [..., tmax, tmin].
        chill_bounds (tuple of float): Winter chill bounds (min, max).
        gdd_bounds (tuple of float): Growing degree-day bounds (min, max).

    Returns:
        xr.Dataset: Weather dataset with added data variables [chill, gdd].
    """
    tmax, tmin = ds.tmax, ds.tmin
    trange = tmax - tmin
    nz_trange = xr.where(trange == 0, 1e-6, trange)

    tmax_chill = tmax.clip(max=chill_bounds[1])
    tmin_chill = tmin.clip(min=chill_bounds[0])

    chill_isect = (tmax_chill - tmin_chill).clip(min=0)
    chill = chill_isect / nz_trange

    is_static_chill = (trange == 0) & (tmax >= chill_bounds[0]) & (tmax <= chill_bounds[1])
    chill = xr.where(is_static_chill, 1.0, chill)

    tmax_gdd = tmax.clip(min=gdd_bounds[0], max=gdd_bounds[1])
    tmin_gdd = tmin.clip(min=gdd_bounds[0], max=gdd_bounds[1])

    gdd = ((tmax_gdd + tmin_gdd) / 2) - gdd_bounds[0]

    ds['chill'] = chill
    ds['gdd'] = gdd

    return ds

def engineer_monthly_features(ds):
    """
    Aggregates daily weather data into monthly features by computing per-month means of temperature extrema and sums of
    precipitation, chill accumulation, and growing degree-days (GDD).

    Args:
        ds (xr.Dataset): Weather dataset with dimensions [time, cell_id], including coordinates [cell_id(lat, lon)], and
        data variables ['ppt', 'tmax', 'tmin', 'chill', 'gdd'].

    Returns:
        xr.Dataset: Weather dataset with dimensions [month, cell_id], including coordinates [cell_id(lat, lon)], and
            data variables ['ppt_sum', 'tmax_mean', 'tmin_mean', 'chill_sum', 'gdd_sum'].
    """

    return xr.Dataset({
        'ppt_sum': ds.ppt.groupby('time.month').sum('time'),
        'tmax_mean': ds.tmax.groupby('time.month').mean('time'),
        'tmin_mean': ds.tmin.groupby('time.month').mean('time'),
        'chill_sum': ds.chill.groupby('time.month').sum('time'),
        'gdd_sum': ds.gdd.groupby('time.month').sum('time'),
    })

def compose_examples(labels, features, issue_month, max_lag, max_lead, buffer=3):
    """
    Assembles one supervised learning example per phenology label by attaching `max_lag` months of weather features
    prior to `issue_month` and `max_lead` months of weather feature norms starting from `issue_month`. Labels assigned
    to cycles issued after the feature record ends are omitted. Examples with onsets prior to their forecast issue date
    are flagged as non-forecastable.

    Args:
        labels (pd.DataFrame): Phenology labels, including columns ['cell_id', 'onset_date'].
        features (pd.DataFrame): Weather features, including columns
            ['cell_id', 'year', 'month', 'ppt_sum', 'tmax_mean', 'tmin_mean', 'chill_sum', 'gdd_sum'].
        issue_month (int): Forecast issue month. Must be in range [1, 12].
        max_lag (int): Number of months prior to `issue_month` (exclusive) to use for lagged feature construction.
            Must be in range [0, 12].
        max_lead (int): Number of months starting from `issue_month` (inclusive) to use for lead feature construction.
            Must be in range [0, 12].
        buffer (int): Number of months prior to `issue_month` in which an onset is assigned to the upcoming
            cycle, but flagged as non-forecastable (i.e., annual cycle begins `buffer` months prior to `issue_month`).
            Must be in range [0, 11]. Defaults to 3.

    Returns:
        pd.DataFrame: Examples dataset, retaining labels schema (including target variables `sin_doy` and `cos_doy`),
        with `max_lag` months of weather features (e.g., 'ppt_sum_jan'), `max_lead` months of weather feature norms
        (e.g., 'ppt_sum_mar_norm'), `cycle_year`, and `is_forecastable` appended.

    Raises:
        ValueError: If `issue_month`, `max_lag`, `max_lead`, or `buffer` are outside their valid ranges.
        ValueError: If `features` contains non-unique (`cell_id`, `year`, `month`) combinations.

    Notes:
        - Use `cycle_year` for downstream temporal splits.
        - Norms are static per-cell, per-month means over all feature years. They are intended as crude priors on
          typical weather, and over a sufficiently long record each year only contributes a small portion of the mean.
    """
    feature_cols = ['ppt_sum', 'tmax_mean', 'tmin_mean', 'chill_sum', 'gdd_sum']

    bounds = {
        'Issue month': (issue_month, 1, 12),
        'Lag window': (max_lag, 0, 12),
        'Lead window': (max_lead, 0, 12),
        'Buffer window': (buffer, 0, 11),
    }

    for desc, (actual, lo, hi) in bounds.items():
        if not lo <= actual <= hi:
            raise ValueError(f"{desc} must be between {lo} and {hi} (got {actual})")

    labels = labels.copy()
    features = features.copy()

    onset_year = labels['onset_date'].dt.year
    onset_month = labels['onset_date'].dt.month
    offset = (onset_month - issue_month + buffer) // 12 # Offset is in {-1, 0, 1}

    labels['cycle_year'] = onset_year + offset

    labels['period'] = pd.PeriodIndex.from_fields(
        year=labels['cycle_year'],
        month=issue_month,
        freq='M'
    )

    labels['is_forecastable'] = onset_month - issue_month - 12 * offset >= 0

    features['period'] = pd.PeriodIndex.from_fields(
        year=features['year'].astype(int), # Hive-style partition category to int
        month=features['month'],
        freq='M'
    )

    last_period = features['period'].max() # Feature record terminus
    labels = labels[labels['period'] <= last_period + 1]

    issue_keys = labels[['cell_id', 'period']].drop_duplicates().reset_index(drop=True)
    lag_blocks, lead_blocks = [], []

    norms = features.groupby(['cell_id', 'month'])[feature_cols].mean()
    features = features.set_index(['cell_id', 'period'])[feature_cols].sort_index()

    if not features.index.is_unique:
        raise ValueError("Features contains non-unique grid cell and period combinations")

    for lag in range(max_lag, 0, -1):
        m_num = (issue_month - lag - 1) % 12 + 1
        m_abbr = calendar.month_abbr[m_num].lower()

        lag_keys = issue_keys.assign(period=issue_keys['period'] - lag)
        lag_block = lag_keys.join(features, on=['cell_id', 'period'])[feature_cols]

        lag_block.columns = [f"{c}_{m_abbr}" for c in feature_cols]
        lag_blocks.append(lag_block)

    for lead in range(max_lead):
        m_num = (issue_month + lead - 1) % 12 + 1
        m_abbr = calendar.month_abbr[m_num].lower()

        lead_keys = issue_keys.assign(month=m_num)
        lead_block = lead_keys.join(norms, on=['cell_id', 'month'])[feature_cols]

        lead_block.columns = [f"{c}_{m_abbr}_norm" for c in feature_cols]
        lead_blocks.append(lead_block)

    feature_table = pd.concat([issue_keys, *lag_blocks, *lead_blocks], axis=1)

    return (
        labels.merge(feature_table, how='left', on=['cell_id', 'period'], validate='many_to_one')
        .drop(columns='period')
    )