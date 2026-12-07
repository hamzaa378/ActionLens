"""Experimental single-pass capped encoding. Never used by production renderer.
Compare with unchanged legacy encoder; no automatic quality or speed promotion.
"""
from pathlib import Path
import subprocess,time,tempfile,math
from . import intelligence_v400 as prev, semantic_activity_v410 as old
from .training_cohort_v160 import file_digest,canonical_sha,write_report
require=prev.require

def candidate(media,dest,segments,duration,ratio,ffmpeg,ffprobe):
    segments=old.validate_edit(segments,duration,ratio);require(not dest.exists() and dest.resolve()!=media.resolve(),'Refuse overwrite');src=prev.probe_video(media,ffprobe);require(src['probe_status']=='PROBED_UNVERIFIED' and src['duration_seconds']==duration,'Source mismatch');audio=src['has_audio'];source=file_digest(media);total=sum(x['end']-x['start'] for x in segments);budget=duration*ratio;filters=[];inputs=[]
    for i,x in enumerate(segments):
        a,b=x['start'],x['end'];filters.append(f'[0:v:0]trim=start={a:.4f}:end={b:.4f},setpts=PTS-STARTPTS,format=yuv420p[v{i}]');inputs.append(f'[v{i}]')
        if audio:filters.append(f'[0:a:0]atrim=start={a:.4f}:end={b:.4f},asetpts=PTS-STARTPTS[a{i}]');inputs.append(f'[a{i}]')
    filters.append(''.join(inputs)+f'concat=n={len(segments)}:v=1:a={int(audio)}[ov]'+('[oa]' if audio else ''))
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        w=Path(td)/'candidate.mp4';attempts=0
        for safety in (.15,.30,.50):
            cap=min(total,budget)-safety;require(cap>0,'Budget too short for experimental cap');attempts+=1
            cmd=[ffmpeg,'-nostdin','-y','-loglevel','error','-i',str(media),'-filter_complex',';'.join(filters),'-map','[ov]','-t',f'{cap:.6f}']+(['-map','[oa]','-c:a','aac','-b:a','128k'] if audio else ['-an'])+['-c:v','libx264','-preset','veryfast','-crf','24','-pix_fmt','yuv420p','-movflags','+faststart',str(w)]
            subprocess.run(cmd,check=True,timeout=1800);m=prev.probe_video(w,ffprobe)
            if m.get('probe_status')=='PROBED_UNVERIFIED' and 0<m['duration_seconds']<=budget and m['has_audio']==audio and abs(m['duration_seconds']-total)<=max(.7,len(segments)*.06):break
        else:raise ValueError('Experimental encode did not meet cap')
        require(file_digest(media)==source,'Source changed');w.rename(dest)
    return {'attempts':attempts,'actual_seconds':m['duration_seconds'],'summary_sha256':file_digest(dest),'summary_has_audio':audio,'source_sha256':source,'segments_sha256':canonical_sha(segments)}

def decoded_probe(media,ffmpeg,ffprobe):
    # Full decode of both streams; digest of decoded pixels/samples, not a sync or quality guarantee.
    def hash_stream(which,codec):
        cmd=[ffmpeg,'-nostdin','-v','error','-i',str(media),'-map',which,'-c',codec,'-f','hash','-hash','sha256','-'];return subprocess.check_output(cmd,text=True,timeout=1800).strip()
    return {'video_hash':hash_stream('0:v:0','rawvideo'),'audio_hash':hash_stream('0:a:0','pcm_s16le') if prev.probe_video(media,ffprobe)['has_audio'] else None}

def study(media,dest,segments,duration,ratio,ffmpeg,ffprobe):
    require(not dest.exists(),'Study output exists');dest.parent.mkdir(parents=True,exist_ok=True)
    with tempfile.TemporaryDirectory(dir=dest.parent) as td:
        w=Path(td)/'study';w.mkdir();t=time.perf_counter();a=prev.render(media,w/'legacy.mp4',segments,duration,ratio,ffmpeg,ffprobe);elapsed_a=time.perf_counter()-t;t=time.perf_counter();b=candidate(media,w/'single_pass.mp4',segments,duration,ratio,ffmpeg,ffprobe);elapsed_b=time.perf_counter()-t
        x=decoded_probe(w/'legacy.mp4',ffmpeg,ffprobe);y=decoded_probe(w/'single_pass.mp4',ffmpeg,ffprobe);report={'status':'EXPERIMENTAL_ENCODING_DIAGNOSTIC_NO_PROMOTION','legacy':a,'single_pass':b,'legacy_seconds':elapsed_a,'candidate_seconds':elapsed_b,'legacy_decode':x,'candidate_decode':y,'decoded_pixel_hash_equal':x['video_hash']==y['video_hash'],'decoded_audio_hash_equal':x['audio_hash']==y['audio_hash'],'automatic_promotion':False,'limitations':['Decoded stream hashes test exact equality, not perceptual quality or audiovisual synchronization. Candidate not used by final renderer.']};write_report(w/'report.json',report);prev.manifest(w);w.rename(dest)
    return report
