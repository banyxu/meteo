import json
import os
import shutil
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

import cfgrib
import numpy as np
import xarray as xr
from ecmwf.opendata import Client

ROOT = Path(__file__).resolve().parent.parent
AIRPORTS_FILE = ROOT / "config" / "airports.json"
TAF_OUT_DIR = ROOT / "public" / "data" / "taf"
NC_OUT_DIR = ROOT / "output" / "china"

# 基础配置
RESOL = os.getenv("EC_RESOL", "0p1")
STEPS = list(range(0, 39, 3))                  # 0~36h，每 3 小时
RETENTION_DAYS = int(os.getenv("RETENTION_DAYS", "5"))


def _env_flag(name: str) -> bool:
    return os.getenv(name, "").strip().lower() in ("1", "true", "yes")


# 调试开关
EC_SOURCE = os.getenv("EC_SOURCE", "ecmwf")                      # ecmwf / google / aws / azure
EC_STEP_MAX = os.getenv("EC_STEP_MAX", "").strip()               # 只跑 step <= 该值（小时），如 "0"
EC_SFC_ONLY = _env_flag("EC_SFC_ONLY")                            # 只下载地面场 sfc
EC_SKIP_R2 = _env_flag("EC_SKIP_R2")                              # 调试时跳过 R2 上传
if EC_STEP_MAX != "":
    STEPS = [s for s in STEPS if s <= int(EC_STEP_MAX)]

# 中国区裁剪范围
CHINA_LAT = (15.0, 55.0)
CHINA_LON = (70.0, 140.0)

# 机场 TAF 点数据：下载要素（step=0 仅请求瞬时场，避免统计量缺失报错）
SFC_INSTANT_PARAMS = [
    "10u", "10v", "100u", "100v",
    "2t", "2d", "msl", "sp",
    "tcc", "lcc", "mcc", "hcc",
    "ptype", "mucape", "tclw", "tciw", "tcrw", "tcwv",
    "skt", "sd",
]
SFC_ACCUM_PARAMS = [
    "10fg", "mx2t3", "mn2t3", "tp", "cp", "tprate", "sf", "ssrd", "str",
]
SFC_ALL_PARAMS = SFC_INSTANT_PARAMS + SFC_ACCUM_PARAMS

PL_TAF_LEVELS = [1000, 925, 850, 700, 600, 500]
PL_PARAMS = ["gh", "r", "t", "u", "v", "w"]

# 中国区面数据：精选可视化变量（cfgrib 映射后的 CF 短名）
VIS_SFC_VARS = {
    "u10", "v10", "fg10", "t2m", "d2m", "msl",
    "tcc", "lcc", "tp", "cp", "tprate", "ptype", "mucape",
}
VIS_PL_VARS = {"gh", "t", "r", "u", "v", "w"}
VIS_PL_LEVELS = [850, 500]

# 常规变量 int16 量化打包配置（节省约 40%~60% 空间）
INT16_PACKING = {
    "u10": (0.01, 0.0),
    "v10": (0.01, 0.0),
    "fg10": (0.01, 0.0),
    "u": (0.01, 0.0),
    "v": (0.01, 0.0),
    "t2m": (0.01, 273.15),
    "d2m": (0.01, 273.15),
    "t": (0.01, 273.15),
    "msl": (1.0, 100000.0),
    "tcc": (0.001, 0.0),
    "lcc": (0.001, 0.0),
    "r": (0.01, 0.0),
    "gh": (1.0, 0.0),
}


def normalize_lon(ds: xr.Dataset, target_lon: float) -> float:
    lon_min = float(ds.longitude.min())
    if lon_min >= 0 and target_lon < 0:
        return target_lon + 360.0
    if lon_min < 0 and target_lon > 180:
        return target_lon - 360.0
    return target_lon


def slice_china(ds: xr.Dataset) -> xr.Dataset:
    """兼容降序(90→-90)与升序(-90→90)纬度坐标。"""
    lat_slice = (
        slice(CHINA_LAT[1], CHINA_LAT[0])
        if float(ds.latitude[0]) > float(ds.latitude[-1])
        else slice(CHINA_LAT[0], CHINA_LAT[1])
    )
    return ds.sel(latitude=lat_slice, longitude=slice(CHINA_LON[0], CHINA_LON[1]))


def to_scalar(val):
    if val is None or (isinstance(val, (float, np.floating)) and np.isnan(val)):
        return None
    return round(float(val), 4)


def process_single_step(
    grib_path: Path,
    step_h: int,
    airports: list[dict],
    airport_store: dict,
    china_store: dict,
    is_pl: bool = False,
):
    """处理单个 step 的 GRIB2：同步提取机场点 + 裁剪中国区面数据到内存。"""
    datasets = cfgrib.open_datasets(str(grib_path), backend_kwargs={"indexpath": ""})
    step_key = str(step_h)

    for ds in datasets:
        if "latitude" not in ds.coords or "longitude" not in ds.coords:
            ds.close()
            continue

        # 1. 提取机场点数据
        for ap in airports:
            icao = ap["icao"]
            lon = normalize_lon(ds, ap["lon"])
            pt = ds.sel(latitude=ap["lat"], longitude=lon, method="nearest")

            for var_name in pt.data_vars:
                da = pt[var_name]
                if not is_pl:
                    val = da.values.item() if da.ndim == 0 else da.values.flat[0]
                    airport_store[icao].setdefault(var_name, {})[step_key] = to_scalar(val)
                else:
                    if "isobaricInhPa" not in da.dims:
                        continue
                    for idx, lvl in enumerate(da["isobaricInhPa"].values):
                        lvl_key = str(int(lvl))
                        val = da.isel(isobaricInhPa=idx).values
                        val = val.item() if np.ndim(val) == 0 else np.asarray(val).flat[0]
                        (
                            airport_store[icao]
                            .setdefault(var_name, {})
                            .setdefault(lvl_key, {})[step_key]
                        ) = to_scalar(val)

        # 2. 裁剪中国区精选面数据
        sub = slice_china(ds)
        allowed = VIS_PL_VARS if is_pl else VIS_SFC_VARS
        for var_name in sub.data_vars:
            if var_name not in allowed:
                continue
            da = sub[var_name]
            if is_pl and "isobaricInhPa" in da.dims:
                avail = [lvl for lvl in VIS_PL_LEVELS if lvl in da["isobaricInhPa"].values]
                if not avail:
                    continue
                da = da.sel(isobaricInhPa=avail)
            # 丢弃多余标量坐标，确保不同 step 可顺利 concat
            da = da.astype("float32").expand_dims(step=[step_h]).load()
            for c in list(da.coords):
                if c not in {"step", "latitude", "longitude", "isobaricInhPa"}:
                    da = da.drop_vars(c)
            china_store.setdefault(var_name, []).append(da)

        ds.close()


def save_compressed_nc(china_store: dict, out_path: Path, init_dt: datetime) -> bool:
    """将各 step 的中国区切片合并并写出高压缩 NetCDF4。"""
    if not china_store:
        print(f"[China NC] Empty store, skip {out_path.name}")
        return False

    data_vars = {}
    encoding = {}

    for var_name, pieces in china_store.items():
        # 按 step 去重并排序
        merged_da = xr.concat(pieces, dim="step").sortby("step")
        _, unique_idx = np.unique(merged_da["step"].values, return_index=True)
        merged_da = merged_da.isel(step=sorted(unique_idx))
        data_vars[var_name] = merged_da

        if var_name in INT16_PACKING:
            scale, offset = INT16_PACKING[var_name]
            encoding[var_name] = {
                "dtype": "int16",
                "scale_factor": scale,
                "add_offset": offset,
                "_FillValue": np.int16(-32767),
                "zlib": True,
                "complevel": 5,
                "shuffle": True,
            }
        else:
            encoding[var_name] = {
                "dtype": "float32",
                "zlib": True,
                "complevel": 5,
                "shuffle": True,
            }

    out_ds = xr.Dataset(data_vars)
    out_ds.attrs["init_time"] = init_dt.isoformat()
    out_ds.attrs["resolution"] = RESOL
    out_ds.attrs["source"] = "ECMWF Open Data (IFS)"
    out_ds.to_netcdf(str(out_path), format="NETCDF4", encoding=encoding)

    size_mb = out_path.stat().st_size / (1024 * 1024)
    print(f"[China NC] Saved {out_path.name}: {size_mb:.2f} MB")
    return True


def get_r2_client():
    endpoint = os.getenv("R2_ENDPOINT_URL")
    key_id = os.getenv("R2_ACCESS_KEY_ID")
    secret = os.getenv("R2_SECRET_ACCESS_KEY")
    bucket = os.getenv("R2_BUCKET")
    if not all([endpoint, key_id, secret, bucket]):
        return None, None

    import boto3

    s3 = boto3.client(
        "s3",
        endpoint_url=endpoint,
        aws_access_key_id=key_id,
        aws_secret_access_key=secret,
        region_name="auto",
    )
    return s3, bucket


def upload_and_cleanup_r2(files: list[tuple[Path, str, str]]):
    s3, bucket = get_r2_client()
    if s3 is None:
        print("[R2] Credentials not configured, skipping R2 upload.")
        return

    for local_path, r2_key, content_type in files:
        s3.upload_file(
            str(local_path),
            bucket,
            r2_key,
            ExtraArgs={
                "ContentType": content_type,
                "CacheControl": "public, max-age=1800",
            },
        )
        print(f"[R2] Uploaded {r2_key}")

    # 自动清理超过 RETENTION_DAYS 天的中国区历史面数据
    cutoff = datetime.now(timezone.utc) - timedelta(days=RETENTION_DAYS)
    paginator = s3.get_paginator("list_objects_v2")
    for page in paginator.paginate(Bucket=bucket, Prefix="ecmwf/china/"):
        expired = [
            {"Key": obj["Key"]}
            for obj in page.get("Contents", [])
            if obj["Key"] != "ecmwf/china/latest.json" and obj["LastModified"] < cutoff
        ]
        if expired:
            s3.delete_objects(Bucket=bucket, Delete={"Objects": expired})
            print(f"[R2] Deleted {len(expired)} expired objects from ecmwf/china/.")


def main():
    airports = json.loads(AIRPORTS_FILE.read_text(encoding="utf-8"))
    TAF_OUT_DIR.mkdir(parents=True, exist_ok=True)
    NC_OUT_DIR.mkdir(parents=True, exist_ok=True)
    tmp_dir = Path(tempfile.mkdtemp(prefix="ecmwf_0p1_"))

    airport_sfc = {ap["icao"]: {} for ap in airports}
    airport_pl = {ap["icao"]: {} for ap in airports}
    china_sfc_store: dict[str, list[xr.DataArray]] = {}
    china_pl_store: dict[str, list[xr.DataArray]] = {}

    try:
        client = Client(source=EC_SOURCE, model="ifs", resol=RESOL)
        print(
            f"[Config] source={EC_SOURCE} resol={RESOL} steps={STEPS} "
            f"sfc_only={EC_SFC_ONLY} skip_r2={EC_SKIP_R2}"
        )

        # 用 step=0 锁定最新可用的起报时次（date + time），确保后续所有 step 属于同一轮预报
        init_dt = client.latest(type="fc", step=0, levtype="sfc", param="2t")
        # latest() 返回的是无时区的 UTC 时间；直接 astimezone 会按本机时区偏移，导致本地跑偏 8 小时
        if init_dt.tzinfo is None:
            init_dt = init_dt.replace(tzinfo=timezone.utc)
        else:
            init_dt = init_dt.astimezone(timezone.utc)
        init_date = init_dt.strftime("%Y%m%d")
        init_hour = init_dt.hour
        init_tag = init_dt.strftime("%Y%m%dT%HZ")
        print(f"[Init] Locked ECMWF {RESOL} cycle: {init_tag}")

        # 逐 step 流式下载 → 提取/裁剪 → 立即删除全球 GRIB2
        for step_h in STEPS:
            sfc_file = tmp_dir / f"sfc_{step_h:02d}.grib2"
            pl_file = tmp_dir / f"pl_{step_h:02d}.grib2"
            sfc_params = SFC_INSTANT_PARAMS if step_h == 0 else SFC_ALL_PARAMS

            try:
                print(f"[Step {step_h:02d}] Downloading SFC ...")
                client.retrieve(
                    date=init_date,
                    time=init_hour,
                    type="fc",
                    step=step_h,
                    levtype="sfc",
                    param=sfc_params,
                    target=str(sfc_file),
                )
                process_single_step(sfc_file, step_h, airports, airport_sfc, china_sfc_store, is_pl=False)
            finally:
                sfc_file.unlink(missing_ok=True)

            if EC_SFC_ONLY:
                continue

            try:
                print(f"[Step {step_h:02d}] Downloading PL ...")
                client.retrieve(
                    date=init_date,
                    time=init_hour,
                    type="fc",
                    step=step_h,
                    levtype="pl",
                    levelist=PL_TAF_LEVELS,
                    param=PL_PARAMS,
                    target=str(pl_file),
                )
                process_single_step(pl_file, step_h, airports, airport_pl, china_pl_store, is_pl=True)
            finally:
                pl_file.unlink(missing_ok=True)

        # 1. 输出机场 TAF 点数据 JSON（提交到 GitHub Pages）
        summary = []
        for ap in airports:
            icao = ap["icao"]
            payload = {
                "icao": icao,
                "name": ap["name"],
                "lat": ap["lat"],
                "lon": ap["lon"],
                "elev_m": ap["elev_m"],
                "init_time": init_dt.isoformat(),
                "resol": RESOL,
                "steps_hours": STEPS,
                "sfc": airport_sfc.get(icao, {}),
                "pl": airport_pl.get(icao, {}),
            }
            (TAF_OUT_DIR / f"{icao}.json").write_text(
                json.dumps(payload, ensure_ascii=False, separators=(",", ":")),
                encoding="utf-8",
            )
            summary.append({"icao": icao, "name": ap["name"], "file": f"{icao}.json"})

        latest_meta = {
            "init_time": init_dt.isoformat(),
            "init_tag": init_tag,
            "updated_at": datetime.now(timezone.utc).isoformat(),
            "resol": RESOL,
            "airports": summary,
        }
        (TAF_OUT_DIR / "latest.json").write_text(
            json.dumps(latest_meta, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        print(f"[TAF] Wrote {len(summary)} airport JSON files to {TAF_OUT_DIR}")

        # 2. 导出中国区 0.1° 高压缩 .nc（仅上传 Cloudflare R2）
        china_sfc_nc = NC_OUT_DIR / "china_sfc.nc"
        china_pl_nc = NC_OUT_DIR / "china_pl.nc"
        r2_uploads = []

        if save_compressed_nc(china_sfc_store, china_sfc_nc, init_dt):
            r2_uploads.append((china_sfc_nc, f"ecmwf/china/{init_tag}/china_sfc.nc", "application/x-netcdf"))
        if save_compressed_nc(china_pl_store, china_pl_nc, init_dt):
            r2_uploads.append((china_pl_nc, f"ecmwf/china/{init_tag}/china_pl.nc", "application/x-netcdf"))

        if r2_uploads and EC_SKIP_R2:
            print("[R2] EC_SKIP_R2 is set, skipping upload.")
        elif r2_uploads:
            china_latest = tmp_dir / "china_latest.json"
            china_latest.write_text(
                json.dumps(
                    {
                        "init_time": init_dt.isoformat(),
                        "init_tag": init_tag,
                        "resol": RESOL,
                        "bbox": {"lat": CHINA_LAT, "lon": CHINA_LON},
                        "files": {
                            "sfc": f"ecmwf/china/{init_tag}/china_sfc.nc",
                            "pl": f"ecmwf/china/{init_tag}/china_pl.nc",
                        },
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
                encoding="utf-8",
            )
            r2_uploads.append((china_latest, "ecmwf/china/latest.json", "application/json"))
            upload_and_cleanup_r2(r2_uploads)

        print("[Done] 0.1 deg streaming pipeline completed.")
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        print(f"[Cleanup] Removed temp directory: {tmp_dir}")


if __name__ == "__main__":
    main()