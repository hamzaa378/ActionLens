"""Small actual encoder preflight; avoid expensive software baseline when unavailable."""
import subprocess,shutil,re
from pathlib import Path
from . import quality_v440 as quality
from .training_cohort_v160 import write_report
from .interaction_timeline_v360 import require

def preflight(ff):
    p=subprocess.run([ff,'-hide_banner','-nostdin','-loglevel','error','-f','lavfi','-i','color=c=black:s=640x360:r=30','-frames:v','30','-an','-c:v','h264_nvenc','-f','null','-'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=60)
    err=p.stderr[-4000:];api=re.search(r'Required:\s*([\d.]+)\s+Found:\s*([\d.]+)',err);minimum=re.search(r'minimum required Nvidia driver.*?([0-9]+\.[0-9]+)',err,re.I)
    return {'status':'NVENC_PREFLIGHT_PASS' if p.returncode==0 else 'NVENC_UNAVAILABLE_RETAIN_SOFTWARE','returncode':p.returncode,'required_api':api[1] if api else None,'available_api':api[2] if api else None,'minimum_driver':minimum[1] if minimum else None,'stderr':err,'automatic_promotion':False,'production_encoder':'libx264'}

def study(media,dest,segments,duration,ratio,ff,fp):
    require(not dest.exists(),'Study exists');r=preflight(ff)
    if r['returncode']!=0:
        dest.mkdir(parents=True,exist_ok=False);write_report(dest/'report.json',{'status':'V450_HARDWARE_STUDY_SKIPPED','preflight':r,'software_fallback':'Existing production software encoder unchanged; no new encode performed.'});quality.prev.manifest(dest);return {'status':'V450_HARDWARE_STUDY_SKIPPED','preflight':r}
    return quality.study(media,dest,segments,duration,ratio,ff,fp,True)
