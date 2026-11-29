"""Fixed stride diagnostic, no weight updates or new label-driven policy search."""
from __future__ import annotations
from pathlib import Path
from collections import Counter, defaultdict
import math
from . import temporal_context_v200 as old, adaptive_context_v210 as cachelib, fusion_benchmark_v220 as benchmark
from .model_improvement_v180 import ImprovementError, digest_dict
from .training_cohort_v160 import read_json,file_digest,local_media,CHECKPOINT_REL,ANNOTATION_REL,PROTOCOL_REL,OUT_REL,PINNED_MODEL_COMMIT
from .head_failure_v190 import FOLDS,write_once
from .performance_v110 import _validated_topk,_gt_alignment
from .action_eval import detection_metrics,temporal_iou

PLAN=Path('reports/v230/dense_localization_plan.json')
POLICIES=('replay','short_2s','long_weighted')
STRIDES=(1.,.5)

def grid(duration,stride):
    if stride not in (2.,*STRIDES) or not math.isfinite(duration) or not 1<=duration<=3600:raise ImprovementError('Invalid duration or stride')
    return [(round(i*stride,4),round(min(i*stride+4,duration),4)) for i in range(math.ceil(duration/stride)) if min(4,duration-i*stride)>=.25]

def path_for(root,pid,stride):
    if pid not in FOLDS or stride not in STRIDES:raise ImprovementError('Only P02/P03/P04 and fixed strides permitted')
    return root/'reports/v230'/f'dense_{pid}_{int(stride*1000)}ms.json'

def top_rows(video,intervals,tops):
    if len(intervals)!=len(tops):raise ImprovementError('Incomplete prediction coverage')
    rows=[old.with_top({'video_id':video,'window_index':i,'window_start':a,'window_end':b},t) for i,((a,b),t) in enumerate(zip(intervals,tops))]
    _validated_topk(rows)
    return rows

def predict_policies(entry):
    ps=cachelib.probabilities(entry)
    return {'replay':cachelib.top5(cachelib.joint(ps[0])), 'short_2s':cachelib.top5(cachelib.joint(ps[1])), 'long_weighted':cachelib.top5(cachelib.blend(ps,[.6,.3,.1]))}

def validate_records(records,intervals,video,partial=False):
    if not isinstance(records,list) or len(records)>len(intervals) or (not partial and len(records)!=len(intervals)):raise ImprovementError('Incomplete or excessive dense records')
    for r,(a,b) in zip(records,intervals):
        if r.get('interval')!=[a,b] or set(r.get('tops',{}))!=set(POLICIES):raise ImprovementError('Dense anchor or policy mismatch')
    for k in POLICIES:top_rows(video,intervals[:len(records)],[r['tops'][k] for r in records])

def boundary_stats(gt,events,threshold=.3):
    if not 0<threshold<=1:raise ImprovementError('Invalid boundary threshold')
    groups=defaultdict(list)
    for i,g in enumerate(gt):groups[(g.verb_class,g.noun_class)].append((i,g))
    used=set();errors=[]
    for e in sorted(events,key=lambda x:(-x['confidence'],x['start'],x['end'],x['verb_class'],x['noun_class'])):
        options=[(temporal_iou((e['start'],e['end']),(g.start,g.end)),i,g) for i,g in groups[old.pair(e)] if i not in used]
        if not options:continue
        iou,i,g=max(options,key=lambda x:(x[0],-x[1]))
        if iou+1e-9<threshold:continue
        used.add(i);errors.append((abs(e['start']-g.start),abs(e['end']-g.end),iou))
    n=len(errors);fp=len(events)-n;fn=len(gt)-n
    return {'iou_threshold':threshold,'tp':n,'fp':fp,'fn':fn,'f1':round(2*n/(2*n+fp+fn),6) if 2*n+fp+fn else None,
            'matched_start_mae_seconds':round(sum(x[0] for x in errors)/n,6) if n else None,'matched_end_mae_seconds':round(sum(x[1] for x in errors)/n,6) if n else None,'matched_mean_iou':round(sum(x[2] for x in errors)/n,6) if n else None}

def describe(rows,gt,duration,stride):
    from run_epic_tsm_v080 import segments_from_windows
    events=segments_from_windows(rows,duration=duration,stride=stride)
    n=correct=0;skips=Counter()
    for r in rows:
        g,reason=_gt_alignment(r,gt)
        if g is None:skips[reason]+=1;continue
        n+=1;correct+=old.pair(r)==(g.verb_class,g.noun_class)
    return {'anchors':len(rows),'eligible':n,'correct':correct,'agreement':round(correct/n,6) if n else None,'skipped':dict(skips),
            'detection':detection_metrics(gt,events),'boundary':boundary_stats(gt,events),'events':events}

def source_paths(root,op):
    paths=[old.PLAN,cachelib.PLAN,benchmark.PLAN,benchmark.RESULT,CHECKPOINT_REL,ANNOTATION_REL,PROTOCOL_REL]
    for e in op['videos']:
        p=e['participant_id'];paths.extend([cachelib.target(root,p).relative_to(root),old.result_path(root,p).relative_to(root),OUT_REL/(e['video_id']+'_tsm_windows.json')])
    return paths

def make_plan(root):
    bp=read_json(root/benchmark.PLAN);result=read_json(root/benchmark.RESULT)
    if benchmark.run(root,bp)!=result:raise ImprovementError('v0.22 reproducibility gate failed')
    op=read_json(root/old.PLAN)
    return {'release':'0.23.0','status':'FROZEN_EXPLORATORY_DENSE_LOCALIZATION','participants':list(FOLDS),'policies':list(POLICIES),'strides':list(STRIDES),
            'sources':{p.as_posix():file_digest(root/p) for p in source_paths(root,op)},'checkpoint_sha256':op['checkpoint_sha256'],'videos':op['videos'],
            'note':'Fixed 4s input anchors at 2s, 1s, 0.5s strides; 2s and 1s contexts centered within each input. Reuse overlapping anchors. Compare same-policy event mAP at different strides, not different midpoint support as paired accuracy. No weights updated.','automatic_promotion':False,'independent_test':False}

def validate_plan(root,plan):
    op=read_json(root/old.PLAN)
    if (plan.get('release')!='0.23.0' or plan.get('status')!='FROZEN_EXPLORATORY_DENSE_LOCALIZATION' or plan.get('participants')!=list(FOLDS) or plan.get('policies')!=list(POLICIES) or plan.get('strides')!=list(STRIDES) or plan.get('videos')!=op['videos'] or plan.get('checkpoint_sha256')!=op['checkpoint_sha256'] or plan.get('automatic_promotion') is not False or plan.get('independent_test') is not False):raise ImprovementError('Invalid frozen dense plan')
    expected={p.as_posix():file_digest(root/p) for p in source_paths(root,op)}
    if plan.get('sources')!=expected:raise ImprovementError('Frozen dense source evidence changed')

def inputs(root,plan,pid):
    if pid not in FOLDS:raise ImprovementError('Unapproved participant')
    op=read_json(root/old.PLAN);entry,report,gt=old.source(root,op,pid);duration=float(report['model']['video_duration']);video=entry['video_id']
    media=local_media(root,video)
    if not media or file_digest(media)!=entry['media_sha256']:raise ImprovementError('Verified original media missing or changed')
    base=report['raw_windows'];intervals=[(r['window_start'],r['window_end']) for r in base]
    if intervals!=grid(duration,2.):raise ImprovementError('Original grid mismatch')
    raw=read_json(cachelib.target(root,pid));cache=raw['cache']
    if len(cache)!=len(base):raise ImprovementError('Original cache coverage mismatch')
    records=[{'interval':list(i),'tops':predict_policies(c)} for i,c in zip(intervals,cache)]
    validate_records(records,intervals,video)
    control=old.parity(base,top_rows(video,intervals,[r['tops']['replay'] for r in records]))
    if not control['passed']:raise ImprovementError('Original cache replay mismatch')
    bm=read_json(root/benchmark.RESULT)['per_participant'][pid]
    for k in POLICIES:
        rows=top_rows(video,intervals,[r['tops'][k] for r in records]);m=old.metrics(base,rows,gt,duration,report['event_predictions'])
        if m!=bm[k]:raise ImprovementError('Prior fixed policy reconstruction mismatch: '+k)
    return entry,report,gt,duration,records

def summarize(plan,pid,stride,report,gt,duration,coarse,records,elapsed,previous=None):
    if not isinstance(elapsed,(int,float)) or not math.isfinite(elapsed) or elapsed<0:raise ImprovementError('Invalid runtime evidence')
    video=report['raw_windows'][0]['video_id'];g=grid(duration,stride);validate_records(records,g,video)
    lookup={tuple(r['interval']):r for r in records}
    for r in coarse+(previous or []):
        if lookup.get(tuple(r['interval']))!=r:raise ImprovementError('Reused anchor changed')
    metrics={}
    for k in POLICIES:
        b=describe(top_rows(video,grid(duration,2.),[r['tops'][k] for r in coarse]),gt,duration,2.)
        c=describe(top_rows(video,g,[r['tops'][k] for r in records]),gt,duration,stride)
        metrics[k]={'coarse':b,'dense':c,'delta_map_same_policy':round(c['detection']['mean_map']-b['detection']['mean_map'],6),'delta_map_vs_original':round(c['detection']['mean_map']-detection_metrics(gt,report['event_predictions'])['mean_map'],6)}
    return {'release':'0.23.0','status':'DENSE_LOCALIZATION_EXPLORATORY_NO_PROMOTION','participant_id':pid,'video_id':video,'stride':stride,'plan_sha256':digest_dict(plan),'records':records,'metrics':metrics,'elapsed_seconds':elapsed,'new_inference_anchors':len(records)-len(previous if previous is not None else coarse),'weights_updated':False,'automatic_promotion':False,'independent_test':False}

def checked_previous(root,plan,pid,report,gt,duration,coarse):
    p=path_for(root,pid,1.);r=read_json(p)
    if summarize(plan,pid,1.,report,gt,duration,coarse,r['records'],r['elapsed_seconds'])!=r:raise ImprovementError('1s receipt mismatch')
    return r['records']

def run_native(root,plan,pid,stride):
    import shutil,time,torch
    from .epic_tsm_v080 import safe_checkpoint,load_official_tsm,decode_eight_frames,normalize_rgb_frames,write_json_atomic
    from .video_probe import probe_video
    from run_epic_tsm_v080 import model_origin
    validate_plan(root,plan);target=path_for(root,pid,stride)
    if target.exists():raise ImprovementError('Refusing to overwrite completed dense experiment')
    entry,report,gt,duration,coarse=inputs(root,plan,pid);previous=checked_previous(root,plan,pid,report,gt,duration,coarse) if stride==.5 else None
    reused={tuple(r['interval']):r for r in (previous if previous is not None else coarse)};intervals=grid(duration,stride)
    media=local_media(root,entry['video_id']);repo=root/'tools/epic100_official_action_models'
    if not media or file_digest(media)!=entry['media_sha256'] or not torch.cuda.is_available():raise ImprovementError('Verified media and CUDA required')
    if model_origin(repo)['commit']!=PINNED_MODEL_COMMIT:raise ImprovementError('Official model revision mismatch')
    ffmpeg,ffprobe=shutil.which('ffmpeg'),shutil.which('ffprobe')
    if not ffmpeg or not ffprobe:raise ImprovementError('FFmpeg and FFprobe required')
    meta=probe_video(media,ffprobe)
    if meta.get('probe_status')!='PROBED_UNVERIFIED' or abs(float(meta['duration_seconds'])-duration)>.05:raise ImprovementError('Media duration mismatch')
    journal=target.with_suffix('.partial.json');identity={'plan_sha256':digest_dict(plan),'participant_id':pid,'stride':stride,'prior_stride_sha256':file_digest(path_for(root,pid,1.)) if previous is not None else None};records=[];elapsed=0.
    if journal.exists():
        j=read_json(journal)
        if j.get('identity')!=identity or j.get('records_sha256')!=digest_dict(j['records']):raise ImprovementError('Partial journal identity or checksum mismatch')
        records=j['records'];elapsed=float(j['elapsed_seconds']);validate_records(records,intervals,entry['video_id'],partial=True)
        if not math.isfinite(elapsed) or elapsed<0:raise ImprovementError('Invalid partial runtime')
        for r in records:
            if tuple(r['interval']) in reused and reused[tuple(r['interval'])]!=r:raise ImprovementError('Partial reused anchor changed')
    model,_=load_official_tsm(repo,safe_checkpoint(root/CHECKPOINT_REL),device='cuda');model.eval()
    def prob(a,b):
        frames=decode_eight_frames(media,a,b,width=meta['width'],height=meta['height'],ffmpeg=ffmpeg)
        with torch.inference_mode():x=model(normalize_rgb_frames(frames,torch).to('cuda')).reshape(-1)
        if x.numel()!=397 or not torch.isfinite(x).all():raise ImprovementError('Invalid TSM logits')
        return torch.cat((torch.softmax(x[:97],0),torch.softmax(x[97:],0))).cpu().tolist()
    t=time.monotonic()
    for i,(a,b) in enumerate(intervals[len(records):],len(records)+1):
        r=reused.get((a,b))
        if r is None:r={'interval':[a,b],'tops':predict_policies([prob(a,b),prob(*old.centered_clip(a,b,2.)),prob(*old.centered_clip(a,b,1.))])}
        records.append(r)
        if i%25==0 or i==len(intervals):
            write_json_atomic(journal,{'identity':identity,'records':records,'records_sha256':digest_dict(records),'elapsed_seconds':round(elapsed+time.monotonic()-t,3)})
            print(f'V230_DENSE: {pid} stride={stride} {i}/{len(intervals)}',flush=True)
    elapsed=round(elapsed+time.monotonic()-t,3)
    validate_plan(root,plan)
    if file_digest(media)!=entry['media_sha256']:raise ImprovementError('Original media changed')
    result=summarize(plan,pid,stride,report,gt,duration,coarse,records,elapsed,previous);write_once(target,result);return result

def audit(root,plan):
    validate_plan(root,plan);out={}
    for pid in FOLDS:
        entry,report,gt,duration,coarse=inputs(root,plan,pid);prev=None
        for stride in STRIDES:
            p=path_for(root,pid,stride)
            if not p.exists():continue
            if stride==.5 and prev is None:raise ImprovementError('Missing preceding 1s evidence')
            r=read_json(p)
            if summarize(plan,pid,stride,report,gt,duration,coarse,r['records'],r['elapsed_seconds'],prev if stride==.5 else None)!=r:raise ImprovementError('Dense evidence changed')
            out[f'{pid}_{stride}']={'sha256':file_digest(p),'metrics':{k:{'delta_map_same_policy':m['delta_map_same_policy'],'delta_map_vs_original':m['delta_map_vs_original'],'dense_anchors':m['dense']['anchors'],'coarse_boundary':m['coarse']['boundary'],'dense_boundary':m['dense']['boundary']} for k,m in r['metrics'].items()}}
            prev=r['records']
    aggregates={}
    for s in STRIDES:
        subset=[out[f'{p}_{s}'] for p in FOLDS if f'{p}_{s}' in out]
        if len(subset)==len(FOLDS):aggregates[str(s)]={k:{name:round(sum(x['metrics'][k][name] for x in subset)/len(subset),6) for name in ('delta_map_same_policy','delta_map_vs_original')} for k in POLICIES}
    return {'status':'DENSE_AUDIT_NO_PROMOTION','complete':out,'aggregate_complete_strides':aggregates,'missing_1s':[p for p in FOLDS if f'{p}_1.0' not in out],'missing_optional_half_second':[p for p in FOLDS if f'{p}_0.5' not in out],'automatic_promotion':False,'independent_test':False}
