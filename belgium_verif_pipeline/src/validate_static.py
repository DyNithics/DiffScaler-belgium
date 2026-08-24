import json
from .static_utils import validate

def validate_static(cfg,paths):
    report={"dem":validate(paths.dem_file,cfg,1),"latitude":validate(paths.latitude_file,cfg,1),"landcover_16band":validate(paths.landcover_onehot_file,cfg,16)}
    if not paths.borders_file.is_file(): raise FileNotFoundError(paths.borders_file)
    report["borders"]={"path":str(paths.borders_file)}; out=paths.reports_dir/"static_validation.json"; out.write_text(json.dumps(report,indent=2)); print("Static validation passed.")
