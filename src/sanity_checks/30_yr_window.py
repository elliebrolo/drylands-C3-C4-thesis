from pathlib import Path
import xarray as xr
import pandas as pd

era5_path = Path("data/raw/era5/34b61d2905bed1d341ecea954f45ad2d.nc")

ds = xr.open_dataset(era5_path)

# Adjust if your file uses a different time coordinate name
time_name = "valid_time" if "valid_time" in ds.coords else "time"
t = pd.to_datetime(ds[time_name].values)

print("ERA5 file:", era5_path)
print("Time coord:", time_name)
print("Min date:", t.min())
print("Max date:", t.max())

end_year = int(t.max().year)
start_year = end_year - 29
start_iso, end_iso = f"{start_year}-01-01", f"{end_year}-12-31"

print("\nAuto-detected 30-year window (what your script uses now):")
print(start_iso, "→", end_iso)
print("Years inclusive:", end_year - start_year + 1)

# Optional: verify the slice actually contains 30 distinct years + 12 climatology months
t2m_name = "t2m"
if t2m_name in ds.data_vars:
    sliced = ds[t2m_name].sel({time_name: slice(start_iso, end_iso)})
    years = pd.to_datetime(sliced[time_name].values).year
    print("\nUnique years in slice:", len(set(years)))
    clim = sliced.groupby(f"{time_name}.month").mean(time_name)
    print("Climatology months:", len(clim["month"]))
else:
    print("\nNote: 't2m' not found. data_vars =", list(ds.data_vars))