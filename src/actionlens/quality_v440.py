"""Opt-in encoder quality study; never a production render cache candidate."""
from pathlib import Path
import subprocess,tempfile,time,re,math
from . import encoding_v430 as old, intelligence_v400 as prev, semantic_activity_v410 as editor
from .training_cohort_v160 import file_digest,canonical_sha,write_report
require=prev.require

def hardware_candidate(media,dest,segments,duration,ratio,ff,fp):
    segments=editor.validate_edit(segments,duration,ratio);src=prev.probe_video(media,fp);require(src['probe_status']=='PROBED_UNVERIFIED' and src['duration_seconds']==duration and not dest.exists(),'Invalid hardware study inputs');audio=src['has_audio'];budget=duration*ratio;total=sum(x['end']-x['start'] for x in segments);filters=[];inputs=[]
    for i,x in enumerate(segments):
        a,b=x['start'],x['end'];filters.append(f'[0:v:0]trim=start={a:.4f}:end={b:.4f},setpts=PTS-STARTPTS,format=yuv420p[v{i}]');inputs.append(f'[v{i}]')
        if audio:filters.append(f'[0:a:0]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS[a{i}]');inputs.append(f'[a{i}]')
    filters.append(''.join(inputs)+f'concat=n={len(segments)}:v=1:a={int(audio)}[ov]'+('[oa]' if audio else ''))
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        p=Path(td)/'candidate.mp4'
        for safety in (.15,.30,.50):
            cap=min(total,budget)-safety;require(cap>0,'Budget too short');cmd=[ff,'-nostdin','-y','-loglevel','error','-i',str(media),'-filter_complex',';'.join(filters),'-map','[ov]','-t',f'{cap:.6f}']+(['-map','[oa]','-c:a','aac','-b:a','128k'] if audio else ['-an'])+['-c:v','h264_nvenc','-preset','p5','-rc','vbr','-cq','24','-b:v','0','-pix_fmt','yuv420p','-movflags','+faststart',str(p)];subprocess.run(cmd,check=True,timeout=1800);m=prev.probe_video(p,fp)
            if m.get('probe_status')=='PROBED_UNVERIFIED' and 0<m['duration_seconds']<=budget and m['has_audio']==audio and abs(m['duration_seconds']-total)<=max(.7,len(segments)*.06):p.rename(dest);return m
        raise ValueError('Hardware encode budget validation failed')

def comparison(a,b,ff,fp):
    """Compare time-aligned common decoded prefix only; not subjective quality or sync proof."""
    x,y=[prev.probe_video(p,fp) for p in (a,b)];require(x['probe_status']==y['probe_status']=='PROBED_UNVERIFIED','Invalid media');common=min(x['duration_seconds'],y['duration_seconds']);out={'common_prefix_seconds':common,'duration_delta_seconds':y['duration_seconds']-x['duration_seconds'],'legacy_geometry':[x['width'],x['height']],'candidate_geometry':[y['width'],y['height']],'legacy_fps':x['avg_fps'],'candidate_fps':y['avg_fps'],'audio_present_both':x['has_audio'] and y['has_audio']};out['legacy_decode']=old.decoded_probe(a,ff,fp);out['candidate_decode']=old.decoded_probe(b,ff,fp);out['decoded_audio_hash_equal']=out['legacy_decode']['audio_hash']==out['candidate_decode']['audio_hash']
    if (x['width'],x['height'],x['avg_fps'])!=(y['width'],y['height'],y['avg_fps']):
        return {**out,'comparison_status':'GEOMETRY_OR_FPS_MISMATCH_NO_PIXEL_METRIC','ssim':None,'psnr':None}
    out['comparison_status']='COMMON_PREFIX_DIAGNOSTIC'
    for name,pattern in [('ssim',r'All:([0-9.]+)'),('psnr',r'average:([0-9.]+|inf)')]:
        filt=f'[0:v:0]trim=duration={common:.6f},setpts=PTS-STARTPTS[a];[1:v:0]trim=duration={common:.6f},setpts=PTS-STARTPTS[b];[a][b]{name}=shortest=1'
        p=subprocess.run([ff,'-nostdin','-hide_banner','-i',str(a),'-i',str(b),'-filter_complex_threads','1','-filter_complex',filt,'-an','-f','null','-'],capture_output=True,text=True,encoding='utf-8',errors='replace',timeout=1800,check=True);matches=re.findall(pattern,p.stderr);require(matches,'Quality statistic missing');out[name]=None if matches[-1]=='inf' else float(matches[-1]);out[name+'_infinite']=matches[-1]=='inf'
    return out

def study(media,dest,segments,duration,ratio,ff,fp,hardware=False):
    require(not dest.exists(),'Study exists');dest.parent.mkdir(parents=True,exist_ok=True);h=file_digest(media)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        w=Path(td)/'study';w.mkdir();t=time.perf_counter();a=prev.render(media,w/'legacy.mp4',segments,duration,ratio,ff,fp);ta=time.perf_counter()-t;t=time.perf_counter();b=hardware_candidate(media,w/'candidate.mp4',segments,duration,ratio,ff,fp) if hardware else old.candidate(media,w/'candidate.mp4',segments,duration,ratio,ff,fp);tb=time.perf_counter()-t;r={'status':'V440_ENCODING_QUALITY_STUDY_NO_PROMOTION','encoder':'h264_nvenc' if hardware else 'libx264_single_pass','legacy_seconds':ta,'candidate_seconds':tb,'legacy':a,'candidate':b,'source_sha256':h,'candidate_sha256':file_digest(w/'candidate.mp4'),'comparison':comparison(w/'legacy.mp4',w/'candidate.mp4',ff,fp),'automatic_promotion':False,'limitations':['Metrics compare the aligned common output prefix only, not source-content equivalence or subjective quality. Audio hash equality does not establish synchronization. Hardware output not used by normal renderer.']};require(file_digest(media)==h,'Source changed');write_report(w/'report.json',r);prev.manifest(w);w.rename(dest)
    return r
