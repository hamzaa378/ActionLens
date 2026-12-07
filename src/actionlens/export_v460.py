"""Explicit NVENC export, isolated from historical exact-reuse caches."""
import subprocess,time,tempfile,math
from pathlib import Path
from . import studio_v460 as studio,studio_v440 as old,hardware_v450 as hw,quality_v440 as q,encoding_v430 as cpu
from .training_cohort_v160 import file_digest,canonical_sha,read_json,write_report
prev=studio.prev;require=prev.require

def stream_timing(media,fp):
    import json
    r=json.loads(subprocess.check_output([fp,'-v','error','-show_streams','-of','json',str(media)],timeout=60));out={}
    for kind in ('video','audio'):
        streams=[s for s in r['streams'] if s['codec_type']==kind]
        if streams:
            s=streams[0];a=float(s['start_time']);d=float(s['duration']);require(math.isfinite(a) and math.isfinite(d) and d>0,'Invalid stream timing');out[kind]={'start':a,'duration':d,'end':a+d}
    if 'audio' in out:out['av_start_delta']=out['audio']['start']-out['video']['start'];out['av_end_delta']=out['audio']['end']-out['video']['end']
    return out

def validate_output(source,output,segments,duration,ratio,ff,fp,strict_fps=True):
    src=prev.probe_video(source,fp);m=prev.probe_video(output,fp);total=sum(s['end']-s['start'] for s in segments);require(m['probe_status']=='PROBED_UNVERIFIED' and 0<m['duration_seconds']<=duration*ratio and abs(m['duration_seconds']-total)<=max(.7,len(segments)*.06) and m['has_audio']==src['has_audio'],'Output duration/audio mismatch');require([m['width'],m['height']]==[src['width'],src['height']] and m['video_codec']=='h264','Output geometry/codec mismatch');fps_match=abs(m['avg_fps']-src['avg_fps'])<=max(.05,src['avg_fps']*.01);require(fps_match or not strict_fps,'Output FPS mismatch');timing=stream_timing(output,fp);require('video' in timing and ('audio' in timing)==src['has_audio'],'Missing stream timing');
    if src['has_audio']:require(abs(timing['av_start_delta'])<=.10 and abs(timing['av_end_delta'])<=.15,'A/V stream endpoint mismatch')
    decoded=cpu.decoded_probe(output,ff,fp);return {'probe':m,'source_avg_fps':src['avg_fps'],'fps_within_one_percent':fps_match,'stream_timing':timing,'decoded':decoded,'summary_sha256':file_digest(output),'limitations':'Stream endpoint diagnostics do not establish content-level synchronization.'}

def export(root,media,job,policy,dest_job,version='v460',hardware=False,compare=False):
    adapter=studio if version=='v460' else old;_,p,r,_=adapter.audit_plan(root,media,job);require(policy in adapter.POLICIES,'Unknown policy');d=r['duration'];ratio=p['ratio'];s=studio.old.validate_edit(r['plans'][policy]['segments'],d,ratio);source=p['source_sha256'];ff,fp=prev.require_video_tools();dest=prev.job_path(root,'v460_exports',dest_job);dest.parent.mkdir(parents=True,exist_ok=True);require(not compare or hardware,'Matched study requires hardware request');
    with prev.old.lock(dest.with_suffix('.lock')):
        require(not dest.exists(),'Export exists');pre=None;reason=None
        if hardware:
            try:pre=hw.preflight(ff)
            except (OSError,subprocess.SubprocessError) as e:pre={'returncode':-1,'status':'NVENC_PREFLIGHT_ERROR','stderr':str(e)[:500]}
        with tempfile.TemporaryDirectory(dir=dest.parent) as td:
            w=Path(td)/'export';w.mkdir();out=w/'summary.mp4';t=time.perf_counter();actual='libx264';baseline=None
            if hardware and pre['returncode']==0:
                try:
                    q.hardware_candidate(media,out,s,d,ratio,ff,fp);elapsed=time.perf_counter()-t;validation=validate_output(media,out,s,d,ratio,ff,fp);actual='h264_nvenc'
                except (ValueError,RuntimeError,OSError,subprocess.SubprocessError) as e:reason=str(e)[:500];out.unlink(missing_ok=True)
            elif hardware:reason='NVENC preflight unavailable'
            if actual=='libx264':
                t=time.perf_counter();prev.render(media,out,s,d,ratio,ff,fp);elapsed=time.perf_counter()-t;validation=validate_output(media,out,s,d,ratio,ff,fp,strict_fps=False)
            if compare and actual=='h264_nvenc':
                t=time.perf_counter();cpu.candidate(media,w/'cpu_single_pass.mp4',s,d,ratio,ff,fp);ct=time.perf_counter()-t;baseline={'seconds':ct,'validation':validate_output(media,w/'cpu_single_pass.mp4',s,d,ratio,ff,fp,strict_fps=False),'comparison':q.comparison(w/'cpu_single_pass.mp4',out,ff,fp)}
            require(file_digest(media)==source,'Source changed');report={'status':'V460_EXPORT_INTEGRITY_NOT_HUMAN_VALIDATED','source_sha256':source,'plan_sha256':canonical_sha(p),'segments_sha256':canonical_sha(s),'policy':policy,'requested_encoder':'h264_nvenc' if hardware else 'libx264','actual_encoder':actual,'fallback_reason':reason,'preflight':pre,'encode_seconds':elapsed,'validation':validation,'matched_cpu_single_pass':baseline,'automatic_promotion':False};write_report(w/'report.json',report);prev.manifest(w);w.rename(dest)
    return report
