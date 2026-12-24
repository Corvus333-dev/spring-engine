from dataclasses import dataclass
from pathlib import Path

@dataclass(frozen=True)
class DataConfig:
    start_year: int = 2009
    end_year: int = 2025
    species_id: int = 36
    phenophase_id: int = 373

    region: str = 'us'
    resolution: str = '4km'
    variables: tuple[str, ...] = ('ppt', 'tmax', 'tmin')

    lat_bounds: tuple[float, float] = (24.0, 50.0)
    lon_bounds: tuple[float, float] = (-125.0, -66.0)
    elevation_bounds: tuple[int, int] = (-100, 4500)

    trans_gap: int = 14
    cycle_gap: int = 274

    chill_bounds: tuple[float, float] = (0.0, 7.0)
    gdd_bounds: tuple[float, float] = (10.0, 30.0)

    issue_month: int = 3
    max_lag: int = 9
    max_lead: int = 3

class DirConfig:
    def __init__(self, cfg: DataConfig):
        root = Path(__file__).resolve().parents[2]
        storage = root / 'storage'
        processed = storage / 'processed' / str(cfg.species_id) / str(cfg.phenophase_id)

        self.meta = storage / 'phenology' / 'metadata'
        self.obs = storage / 'phenology' / 'observations' / str(cfg.species_id)
        self.grids = storage / 'weather' / 'grids' / cfg.resolution

        self.features = processed / 'features' # Year partitions handled in I/O layer
        self.examples = processed / 'examples'

        self._create_dirs()

    def _create_dirs(self):
        for path in (self.meta, self.obs, self.grids, self.features, self.examples):
            path.mkdir(parents=True, exist_ok=True)