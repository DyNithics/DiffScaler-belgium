# DiffScaler Belgium preprocessing and inference pipeline

Run from VS Code terminal inside this folder.

```bash
python -m venv .venv
.venv\Scripts\activate      # Windows PowerShell: .venv\Scripts\Activate.ps1
pip install -r requirements.txt
python run_pipeline.py --config config_belgium.yaml --stage grid
python run_pipeline.py --config config_belgium.yaml --stage process_lowres
python run_pipeline.py --config config_belgium.yaml --stage process_highres
python run_pipeline.py --config config_belgium.yaml --stage static
python run_pipeline.py --config config_belgium.yaml --stage validate
python run_pipeline.py --config config_belgium.yaml --stage normalization
```

The pipeline is fail-fast. It stops if CRS, shape, NaNs, landcover bands, or time alignment are wrong.

Use EPSG:3035 for compatibility with DiffScaler and the EEA grid. The model expects low-resolution 20 x 24 and high-resolution/static 160 x 192 for this Belgium setup.
