"""Replay and audit the existing P01_11 error-budget triage, without training."""
from __future__ import annotations
import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.recognition_triage_v150 import triage,dashboard
from actionlens.epic_tsm_v080 import write_json_atomic

def run(root:Path,mode:str)->dict:
    model=json.loads((root/'reports/v140/P01_11_advanced_model_statistics.json').read_text(encoding='utf8'))
    eval=json.loads((root/'reports/v140/P01_11_exploratory_recognition_and_detection.json').read_text(encoding='utf8'))
    temporal=json.loads((root/'reports/v130/P01_11_temporal_error_taxonomy.json').read_text(encoding='utf8'))
    result=triage(model,eval,temporal);page=dashboard(result)
    directory=root/'reports/v150';out=directory/'P01_11_research_triage.json';html=directory/'P01_11_research_triage.html'
    if mode=='audit':
        if not out.is_file() or not html.is_file() or json.loads(out.read_text(encoding='utf8'))!=result or html.read_text(encoding='utf8')!=page:
            raise ValueError('Triage artifact missing or not reproducible')
        return {'status':'V150_TRIAGE_AUDIT_REPRODUCIBLE','output':str(out)}
    if out.exists() or html.exists():raise ValueError('Existing reports are protected; use audit instead')
    write_json_atomic(out,result);html.write_text(page,encoding='utf8')
    return {'status':result['status'],'output':str(out),'dashboard':str(html)}

def main()->int:
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['generate','audit'],default='generate');args=ap.parse_args()
    try:info=run(ROOT,args.mode)
    except (ValueError,OSError,KeyError,TypeError) as e:
        print('V150_RESEARCH_TRIAGE: BLOCKED',e,file=sys.stderr);return 2
    print('V150_RESEARCH_TRIAGE:',info['status'])
    for k,v in info.items():
        if k!='status':print(k.upper()+':',v)
    return 0
if __name__=='__main__':raise SystemExit(main())
