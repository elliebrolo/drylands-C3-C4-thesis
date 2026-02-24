# src/preprocessing/inspect_era5.py

'''
Docstring for src.preprocessing.inspect_era5
- opens ERA5 netCDF file
- print overview
- list vars/coords
- print a safe “sample slice” for the first variable
- optionally print a t2m/2m_temperature sample if present
'''
from pathlib import Path
import sys
import xarray as xr


def main() -> None:
    # Usage:
    #   python -m src.preprocessing.inspect_era5 data/raw/era5/monthly/FILE.nc
    # If no arg is provided, it falls back to a default path.
    default_path = Path("data/raw/era5/34b61d2905bed1d341ecea954f45ad2d.nc")
    nc_path = Path(sys.argv[1]) if len(sys.argv) > 1 else default_path

    if not nc_path.exists():
        raise FileNotFoundError(
            f"NetCDF not found: {nc_path}\n"
            f"Run like: python -m src.preprocessing.inspect_era5 path/to/file.nc"
        )

    print(f"\n[inspect] Opening: {nc_path}\n")
    ds = xr.open_dataset(nc_path)

    print("=== DATASET OVERVIEW ===")
    print(ds)

    print("\n=== DATA VARIABLES ===")
    data_vars = list(ds.data_vars)
    print(data_vars)

    print("\n=== COORDINATES ===")
    coords = list(ds.coords)
    print(coords)

    # Identify the time dimension name (ERA5 monthly means often uses valid_time)
    time_dim = None
    for candidate in ["time", "valid_time"]:
        if candidate in ds.dims:
            time_dim = candidate
            break

    print("\n=== TIME DIM (detected) ===")
    print(time_dim)

    # Safe sample: first variable at first timestep
    if data_vars:
        first_var = data_vars[0]
        print("\n=== SAMPLE: first var @ first timestep ===")
        print("first_var =", first_var)

        if time_dim is not None and time_dim in ds[first_var].dims:
            print(ds[first_var].isel({time_dim: 0}))
        else:
            print(ds[first_var])

        print("\n=== UNITS (from attrs) ===")
        for v in data_vars:
            print(f"{v}: {ds[v].attrs.get('units')}")

    # If temperature exists, print a temp sample too (common names)
    temp_names = ["t2m", "2m_temperature", "t_2m", "air_temperature"]
    present_temp = [v for v in temp_names if v in ds.data_vars]
    if present_temp:
        v = present_temp[0]
        print(f"\n=== SAMPLE: temperature var '{v}' @ first timestep ===")
        if time_dim is not None and time_dim in ds[v].dims:
            print(ds[v].isel({time_dim: 0}))
        else:
            print(ds[v])
    else:
        print("\n=== NOTE ===")
        print("No obvious temperature variable name found among:", temp_names)


if __name__ == "__main__":
    main()


"""import xarray as xr
from pathlib import Path

ERA5_PATH = Path("data/raw/era5/data_stream-moda_stepType-avgad.nc")

ds = xr.open_dataset(ERA5_PATH)

print("\n=== DATASET OVERVIEW ===")
print(ds)

print("\n=== DATA VARIABLES ===")
print(list(ds.data_vars))

print("\n=== COORDINATES ===")
print(list(ds.coords))

print("\n=== SAMPLE: t2m @ first timestep ===")
print(ds["t2m"].isel(time=0))

# Optional: units check
print("\n=== UNITS ===")
for v in ds.data_vars:
    print(v, ":", ds[v].attrs.get("units"))
"""