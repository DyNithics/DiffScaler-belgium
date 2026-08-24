# Independent DiffScaler Belgium verification pipeline

Copy this bundle into:

`/home/nshettigar/projects/DiffScaler-belgium/belgium_pipeline/verification_data_2025`

The folder must contain:
- `ERA5_single_levels_2025.grib`
- `ERA5_pressure_850_2025.grib`
- `CERRA_2025.grib`

Run from `belgium_pipeline`:

```bash
python verification_data_2025/run_pipeline.py \
  --config verification_data_2025/config.yaml
```

Run only a range:

```bash
python verification_data_2025/run_pipeline.py \
  --config verification_data_2025/config.yaml \
  --from-stage metadata \
  --to-stage validate
```

Add `--overwrite` to recreate existing outputs.

All generated filenames are controlled only by `verification_pipeline/paths.py`.
