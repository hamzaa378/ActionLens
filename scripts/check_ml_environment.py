"""Non-mutating optional dependency readiness audit, safe without torch."""
from __future__ import annotations
import importlib.util,json,platform,shutil,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.pretrained_video import checkpoint_status

def main():
    deps={name:importlib.util.find_spec(name) is not None for name in ('torch','torchvision','numpy')}
    state={'python':sys.version,'system':platform.platform(),'dependencies':deps,
           'ffmpeg':shutil.which('ffmpeg'),'ffprobe':shutil.which('ffprobe'),
           'weights':checkpoint_status(ROOT),'cuda_available':None,'cuda_device':None,
           'status':'SOURCE_AND_DEPENDENCY_INSPECTION_ONLY'}
    if deps['torch']:
        try:
            import torch
            state['torch_version']=torch.__version__
            state['cuda_available']=bool(torch.cuda.is_available())
            if state['cuda_available']:state['cuda_device']=torch.cuda.get_device_name(0)
        except Exception as exc:state['torch_import_error']=str(exc)
    if deps['torchvision']:
        try:
            import torchvision
            state['torchvision_version']=torchvision.__version__
        except Exception as exc:state['torchvision_import_error']=str(exc)
    path=ROOT/'reports/v050/ml_environment.json'
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(state,indent=2)+'\n',encoding='utf8')
    print('V050_ML_READINESS: INSPECTED (DOES NOT PROVE INFERENCE)')
    print('DEPENDENCIES:',deps)
    print('CUDA_AVAILABLE:',state['cuda_available'])
    print('CHECKPOINT_PRESENT:',state['weights']['present'])
    print('REPORT:',path)
    return 0
if __name__=='__main__':raise SystemExit(main())
