"""SQLite schema. One file so the whole data model is readable at a glance."""

from datetime import date, datetime, timezone

from sqlmodel import Field, SQLModel


def utcnow() -> datetime:
    return datetime.now(timezone.utc)


class Farm(SQLModel, table=True):
    id: str = Field(primary_key=True)  # slug, e.g. "cushing"
    name: str
    country: str
    # AOI bounding box (WGS84)
    lon_min: float
    lat_min: float
    lon_max: float
    lat_max: float
    # Assumed usable floating-roof travel, metres. Calibration constant for the
    # fullness estimate — documented as an assumption, not a measurement.
    shell_height_m: float = 12.0


class Scene(SQLModel, table=True):
    """One cloud-filtered Sentinel-2 acquisition, cropped to a farm AOI."""

    id: int | None = Field(default=None, primary_key=True)
    farm_id: str = Field(foreign_key="farm.id", index=True)
    stac_id: str = Field(unique=True)
    captured_on: date = Field(index=True)
    cloud_cover: float  # whole-scene %, from STAC metadata
    aoi_cloud_frac: float | None = None  # cloud+shadow fraction inside AOI (SCL)
    sun_elevation: float
    sun_azimuth: float
    epsg: int
    # UTM bounds of the chip; pixel (col,row) <-> UTM via 10 m grid
    utm_minx: float
    utm_miny: float
    utm_maxx: float
    utm_maxy: float
    width: int
    height: int
    chip_png: str  # path relative to data_dir
    chip_npz: str  # 4-band uint16 reflectance + SCL, for analysis
    # Why this scene contributed no index point (set by compute_farm_index),
    # e.g. "too_few_usable_tanks(3<5)". None = contributed or not yet indexed.
    index_skip_reason: str | None = None


class Tank(SQLModel, table=True):
    """A known storage tank. Sources: OSM bootstrap, detector, human review."""

    id: int | None = Field(default=None, primary_key=True)
    farm_id: str = Field(foreign_key="farm.id", index=True)
    lon: float
    lat: float
    radius_m: float
    source: str = "osm"  # osm | detector | human
    osm_id: int | None = None
    active: bool = True


class Detection(SQLModel, table=True):
    """A tank detection on one scene chip (pixel coords). Review flow target."""

    id: int | None = Field(default=None, primary_key=True)
    scene_id: int = Field(foreign_key="scene.id", index=True)
    tank_id: int | None = Field(default=None, foreign_key="tank.id")
    x: float  # bbox top-left, chip pixels
    y: float
    w: float
    h: float
    confidence: float = 1.0
    source: str  # detector | osm_projection
    status: str = Field(default="auto", index=True)  # auto|flagged|confirmed|rejected|adjusted
    flag_reason: str | None = None


class Measurement(SQLModel, table=True):
    """Shadow-geometry fullness estimate for one tank on one scene."""

    id: int | None = Field(default=None, primary_key=True)
    scene_id: int = Field(foreign_key="scene.id", index=True)
    tank_id: int = Field(foreign_key="tank.id", index=True)
    crescent_px: float  # measured internal-shadow area, pixels
    shadow_depth_m: float | None = None  # inverted L (metres along ground)
    freeboard_m: float | None = None  # roof depth below rim
    fullness: float | None = None  # 0..1, None if unusable
    fullness_sigma: float | None = None  # 1-sigma measurement error on fullness
    quality: float = 0.0  # 0..1 aggregation weight
    issues: str = ""  # comma-separated flags, e.g. "cloud,low_sun_sensitivity"


class FarmIndexPoint(SQLModel, table=True):
    """Farm-level fullness index: quality-weighted aggregate + bootstrap CI."""

    id: int | None = Field(default=None, primary_key=True)
    farm_id: str = Field(foreign_key="farm.id", index=True)
    captured_on: date = Field(index=True)
    scene_id: int = Field(foreign_key="scene.id")
    value: float
    ci_low: float
    ci_high: float
    n_tanks: int


class Run(SQLModel, table=True):
    """One agent investigation."""

    id: str = Field(primary_key=True)  # uuid4 hex
    farm_id: str | None = Field(default=None, foreign_key="farm.id")
    question: str
    status: str = "running"  # running | completed | failed
    created_at: datetime = Field(default_factory=utcnow)
    finished_at: datetime | None = None
    verdict: str | None = None  # critic verdict on the final report
    # Independent second-provider check of the conclusion:
    # concur | concur-same-provider (fallback collapsed providers) |
    # dissent-reconciled | dissent-unreconciled (reconciliation failed;
    # original critiqued draft shipped) | unavailable
    cross_verdict: str | None = None
    report_md: str | None = None


class RunEvent(SQLModel, table=True):
    """Typed agent event, persisted so any run can be replayed in the UI."""

    id: int | None = Field(default=None, primary_key=True)
    run_id: str = Field(foreign_key="run.id", index=True)
    seq: int
    type: str  # plan|tool_call|tool_result|observation|critique|report|status|error
    payload: str  # JSON
    ts: datetime = Field(default_factory=utcnow)


class Correction(SQLModel, table=True):
    """Human review action on a detection; exported to the training dataset."""

    id: int | None = Field(default=None, primary_key=True)
    detection_id: int = Field(foreign_key="detection.id", index=True)
    action: str  # confirm | reject | adjust
    x: float | None = None  # replacement bbox for "adjust"
    y: float | None = None
    w: float | None = None
    h: float | None = None
    created_at: datetime = Field(default_factory=utcnow)
