"""Stage B: paired, train-only confidence and spatial routing on verified v340 receipts.
No weights, new inference, development labels, or default-policy changes.
"""
from collections import Counter, defaultdict
from pathlib import Path
import csv
import html
import json
import math
import tempfile
import numpy as np
from . import spatial_recognition_v340 as spatial, adaptive_context_v210 as fusion
from . import expanded_cache_v260 as cache, third_cache_v320 as third
from . import proxy_pilot_v330 as pilot
from .performance_v110 import _gt_alignment
from .epic_actions import read_actions
from .training_cohort_v160 import CohortError, canonical_sha, file_digest, read_json, ANNOTATION_REL, participant

BASE='center_long70'
# These candidate rules are fixed before Stage B per-anchor scoring, not independent of earlier aggregate results.
RULES={
    'noun_margin10': {'margin':.10,'entropy':None,'kind':'noun','consensus':2},
    'noun_margin20': {'margin':.20,'entropy':None,'kind':'noun','consensus':2},
    'noun_entropy60': {'margin':None,'entropy':.60,'kind':'noun','consensus':2},
    'joint_margin10': {'margin':.10,'entropy':None,'kind':'joint','consensus':2},
    'joint_margin20': {'margin':.20,'entropy':None,'kind':'joint','consensus':2},
    'joint_entropy60': {'margin':None,'entropy':.60,'kind':'joint','consensus':2},
}
POLICIES=(BASE,'always_multiscale','always_noun',*RULES)
DIR=Path('reports/v350/stageB')
PLAN=Path('reports/v350/stageB_plan.json')
FROZEN_V340='d6459c4fffcdf30c266ec65de1ed476baafcca0bc01f8d5cfc5e07f42b4cfd4e'

def require(ok,msg):
    if not ok: raise CohortError(msg)

def margin(p):
    v=np.sort(p.reshape(-1));return float(v[-1]-v[-2])

def entropy(p):
    p=p.reshape(-1);z=p[p>0];return min(1.,max(0.,float(-np.sum(z*np.log(z))/math.log(len(p)))))

def top_pair(m):
    v=int(np.argmax(m));return v//300,v%300

def features(views):
    ps=spatial.validate_views(views);tw=spatial.TEMPORAL['long70'];sw=spatial.SPATIAL['multiscale']
    matrices={k:fusion.blend(ps[k],tw) for k in spatial.VIEWS}
    base=matrices['center']; noun=base.sum(axis=0);verb=base.sum(axis=1)
    multi=sum(w*matrices[k] for k,w in zip(spatial.VIEWS,sw))
    noun_matrix=sum(tw[i]*fusion.joint((ps['center'][i][0],sum(w*ps[k][i][1] for k,w in zip(spatial.VIEWS,sw)))) for i in range(3))
    bp=top_pair(base);others=[top_pair(matrices[k]) for k in spatial.VIEWS[1:]]
    d={'verb_margin':margin(verb),'noun_margin':margin(noun),'joint_margin':margin(base),
       'verb_entropy':entropy(verb),'noun_entropy':entropy(noun),'joint_entropy':entropy(base),
       'verb_disagreement':sum(p[0]!=bp[0] for p in others),'noun_disagreement':sum(p[1]!=bp[1] for p in others),
       'pair_disagreement':sum(p!=bp for p in others)}
    return base,multi,noun_matrix,others,d

def decide(views):
    base,multi,noun,others,f=features(views);bp=top_pair(base)
    out={BASE:(base,False,False),'always_multiscale':(multi,True,True),'always_noun':(noun,True,True)}
    for name,r in RULES.items():
        kind=r['kind'];prefix='noun' if kind=='noun' else 'joint'
        trigger=(f[prefix+'_margin']<=r['margin'] if r['margin'] is not None else f[prefix+'_entropy']>=r['entropy'])
        candidate=noun if kind=='noun' else multi;cp=top_pair(candidate)
        # Conservative noun-only switch also requires unchanged top action verb.
        if kind=='noun':
            support=sum(p[1]==cp[1] for p in others);valid=cp[0]==bp[0] and cp[1]!=bp[1]
        else:
            support=sum(p==cp for p in others);valid=cp!=bp
        switch=bool(trigger and valid and support>=r['consensus'])
        out[name]=(candidate if switch else base,bool(trigger),switch)
    return {k:{'top5':fusion.top5(m),'extra_views_requested':t,'switched':s} for k,(m,t,s) in out.items()},f

def rows_for(vid,pid,records,gt):
    require(gt and all(g.video_id==vid and 0<=g.verb_class<97 and 0<=g.noun_class<300 for g in gt),'Invalid training labels')
    require(participant(vid)==pid,'Participant mismatch')
    result=[]
    for i,x in enumerate(records):
        a,b=x['interval'];require(math.isfinite(a) and math.isfinite(b) and 0<=a<b,'Invalid interval')
        predictions,f=decide(x['views']) # inference routing has no annotation input
        g,reason=_gt_alignment({'window_start':a,'window_end':b},gt)
        row={'video_id':vid,'participant_id':pid,'anchor':i,'start':a,'end':b,'alignment':reason,'features':f,'predictions':predictions,
             'truth':[g.verb_class,g.noun_class] if g else None,'duration':g.end-g.start if g else None}
        result.append(row)
    return result

def pair(top):return top['verb_class'],top['noun_class']

def stats(rows,policy):
    n=Counter();bins=[{'n':0,'confidence_sum':0.,'correct':0} for _ in range(10)];brier=0.;nll=0.
    for r in rows:
        p=r['predictions'][policy];b=r['predictions'][BASE];n['anchors']+=1;n['triggered']+=p['extra_views_requested'];n['switched']+=p['switched']
        if r['truth'] is None: n[r['alignment']]+=1;continue
        truth=tuple(r['truth']);t=p['top5'][0];correct=pair(t)==truth;old=pair(b['top5'][0])==truth;c=float(t['confidence'])
        n.update({'eligible':1,'correct':correct,'verb_correct':t['verb_class']==truth[0],'noun_correct':t['noun_class']==truth[1],
                  'top5_correct':truth in {pair(x) for x in p['top5']},'corrected':correct and not old,'introduced':old and not correct})
        z=bins[min(9,int(c*10))];z['n']+=1;z['confidence_sum']+=c;z['correct']+=correct
        brier+=(c-int(correct))**2;nll-=math.log(max(1e-12,c if correct else 1-c))
    e=n['eligible'];keys=('anchors','eligible','correct','verb_correct','noun_correct','top5_correct','corrected','introduced','triggered','switched','unannotated','ambiguous_gt')
    out={k:n[k] for k in keys};out['net_correct']=n['corrected']-n['introduced'];out['agreement']=n['correct']/e if e else None
    out['estimated_forwards']=3*n['anchors']+9*n['triggered'];out['always_four_view_forwards']=12*n['anchors']
    out['binary_correctness_brier']=brier/e if e else None;out['binary_correctness_log_loss']=nll/e if e else None
    out['ece_10']=sum(abs(z['confidence_sum']-z['correct']) for z in bins)/e if e else None
    out['confidence_bins']=[{'lower':i/10,'upper':(i+1)/10,'n':z['n'],'mean_score':z['confidence_sum']/z['n'] if z['n'] else None,'empirical_correctness':z['correct']/z['n'] if z['n'] else None} for i,z in enumerate(bins)]
    return out

def lopo(rows):
    ids=sorted({r['participant_id'] for r in rows});require(len(ids)>=2,'Need disjoint participants')
    folds=[]
    for pid in ids:
        tr=[r for r in rows if r['participant_id']!=pid];te=[r for r in rows if r['participant_id']==pid]
        scores={k:stats(tr,k) for k in (BASE,*RULES)}
        winner=min(scores,key=lambda k:(-scores[k]['correct'], k!=BASE,scores[k]['estimated_forwards'],k))
        gain=scores[winner]['correct']-scores[BASE]['correct']
        if gain<2:winner=BASE
        a=stats(te,winner);b=stats(te,BASE)
        folds.append({'participant_id':pid,'selected_policy':winner,'other_participants_gain':gain,'eligible':b['eligible'],'baseline_correct':b['correct'],'selected_correct':a['correct'],'net_correct':a['correct']-b['correct'],'estimated_forwards':a['estimated_forwards']})
    return {'minimum_training_gain':2,'folds':folds,'eligible':sum(f['eligible'] for f in folds),'correct':sum(f['selected_correct'] for f in folds),'baseline_correct':sum(f['baseline_correct'] for f in folds),'net_correct':sum(f['net_correct'] for f in folds)}

def atlas(rows):
    counts=Counter();confusion=Counter()
    for r in rows:
        if r['truth'] is None:continue
        true=tuple(r['truth']);pred=pair(r['predictions'][BASE]['top5'][0]);top5={pair(x) for x in r['predictions'][BASE]['top5']}
        for kind,t,p in [('verb',true[0],pred[0]),('noun',true[1],pred[1]),('pair',str(true),str(pred))]:
            counts[kind,t,'support']+=1;counts[kind,t,'correct']+=t==p
            if t!=p:confusion[kind,t,p]+=1
        counts['pair',str(true),'outside_top5']+=true not in top5
    classes=[{'kind':k,'class_id':t,'support':counts[k,t,'support'],'correct':counts[k,t,'correct'],'recall':counts[k,t,'correct']/counts[k,t,'support'],'outside_top5':counts[k,t,'outside_top5'] if k=='pair' else None} for k,t in sorted({(k,t) for k,t,_ in counts},key=str)]
    errors=[{'kind':k,'truth':t,'predicted':p,'count':n} for (k,t,p),n in sorted(confusion.items(),key=lambda x:(-x[1],str(x[0])))]
    return classes,errors

def analyze(rows):
    require(rows and len({(r['video_id'],r['anchor']) for r in rows})==len(rows),'Duplicate or empty anchors')
    policies={k:stats(rows,k) for k in POLICIES};base=policies[BASE];classes,confusions=atlas(rows)
    per=[{'participant_id':pid,'policy':k,**{n:v for n,v in stats([r for r in rows if r['participant_id']==pid],k).items() if n!='confidence_bins'}} for pid in sorted({r['participant_id'] for r in rows}) for k in POLICIES]
    strata=[]
    for tag,fn in [('lt_2s',lambda d:d<2),('2_to_4s',lambda d:2<=d<=4),('gt_4s',lambda d:d>4)]:
        subset=[r for r in rows if r['duration'] is not None and fn(r['duration'])]
        for k in POLICIES: strata.append({'duration':tag,'policy':k,**{n:v for n,v in stats(subset,k).items() if n!='confidence_bins'}})
    diagnostics=[]
    for feature in ('verb_disagreement','noun_disagreement','pair_disagreement'):
        for val in range(4):
            subset=[r for r in rows if r['features'][feature]==val]
            for k in POLICIES:diagnostics.append({'feature':feature,'value':val,'policy':k,**{n:v for n,v in stats(subset,k).items() if n!='confidence_bins'}})
    confidence=[]
    for feature in ('verb_margin','noun_margin','joint_margin','verb_entropy','noun_entropy','joint_entropy'):
        for i in range(5):
            subset=[r for r in rows if min(4,int(r['features'][feature]*5))==i];m=stats(subset,BASE)
            confidence.append({'feature':feature,'lower':i/5,'upper':(i+1)/5,'anchors':m['anchors'],'eligible':m['eligible'],'correct':m['correct'],'agreement':m['agreement']})
    return {'status':'TRAIN_ADAPTIVE_SPATIAL_COMPLETE_NO_PROMOTION','reference':BASE,'rules':RULES,'policies':policies,'participant_comparison':per,'duration_strata':strata,'spatial_disagreement':diagnostics,'confidence_features':confidence,'class_recall':classes,'confusions':confusions,'lopo':lopo(rows),'recommendation':'RETAIN_CENTER_LONG70_PENDING_NEW_PARTICIPANTS','weights_updated':False,'development_labels_scored':False,'automatic_promotion':False,'independent_test':False,'temporal_map_measured':False,'new_gpu_inference':False,'limitations':['Previously inspected training cohort; thresholds exploratory.','Forward counts simulated: 3 center forwards and 9 extra forwards per triggered anchor; not measured latency or savings.','Scores are uncalibrated joint probabilities; Brier/ECE/log loss describe top-1 correctness, not multiclass calibration.','Sparse midpoint anchors cannot support temporal localization or highlight F1.','Crops are not hand/object detections.']}

def evidence(root,prior):
    plan=read_json(root/spatial.PLAN);require(canonical_sha(plan)==FROZEN_V340==prior['plan_sha256'],'Unexpected v340 plan')
    require(file_digest(root/ANNOTATION_REL)==plan['annotation_sha256'],'Training annotations changed')
    pids=set();rows=[];receipt_hashes={}
    for row in plan['videos']:
        e=row['entry'];vid=e['video_id'];pid=participant(vid)
        require(e['role']=='additional_train' and pid==e['participant_id'] and pid not in pids,'Invalid training participant cohort');pids.add(pid)
        path=pilot.safe_path(root,spatial.DIR/f'{vid}_spatial.json');digest=file_digest(path)
        require(digest==prior['per_video'][vid]['receipt_sha256'],'Spatial receipt changed')
        r=read_json(path);require(canonical_sha(r['records'])==r['records_sha256'] and len(r['records'])==64,'Invalid receipt records')
        gt=read_actions(root/ANNOTATION_REL,vid);rows.extend(rows_for(vid,pid,r['records'],gt));receipt_hashes[vid]=digest
        require(file_digest(path)==digest,'Receipt changed during analysis')
    require(len(pids)==5 and len(rows)==320,'Unexpected spatial cohort')
    base=stats(rows,BASE);hist=prior['aggregate'][BASE]
    for k in ('eligible','correct','verb_correct','noun_correct','top5_correct'):require(base[k]==hist[k],'Historical baseline parity failed: '+k)
    for k,h in [('always_multiscale','multiscale_long70'),('always_noun','noun_spatial_long70')]:
        for f in ('eligible','correct','verb_correct','noun_correct','top5_correct'):require(stats(rows,k)[f]==prior['aggregate'][h][f],'Historical control parity failed: '+k+'/'+f)
    return rows,receipt_hashes

def csv_write(path,rows):
    if not rows:return
    with path.open('x',encoding='utf-8',newline='') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)

def render(report):
    lines=['<!doctype html><meta charset="utf-8"><title>ActionLens Stage B</title><style>body{font:16px system-ui;max-width:1100px;margin:35px auto;padding:0 20px;color:#172436}table{border-collapse:collapse;width:100%}td,th{padding:8px;border-bottom:1px solid #ddd;text-align:left}bar{display:block;height:12px;background:#356789}small{color:#4d5966}</style><h1>ActionLens | Stage B recognition diagnostics</h1><p>Exploratory training cohort only. Default unchanged. No temporal detection or highlight claims.</p><h2>Paired policy comparison</h2><table><tr><th>Policy</th><th>Correct / eligible</th><th>Agreement</th><th>Net</th><th>Estimated forwards</th></tr>']
    for k,m in report['policies'].items():
        pct=100*(m['agreement'] or 0);lines.append(f'<tr><td>{html.escape(k)}</td><td>{m["correct"]}/{m["eligible"]}</td><td>{pct:.2f}%<bar style="width:{pct:.3f}%"></bar></td><td>{m["net_correct"]:+d}</td><td>{m["estimated_forwards"]}</td></tr>')
    lo=report['lopo'];lines+=['</table><h2>Participant-disjoint selection</h2>',f'<p>{lo["correct"]}/{lo["eligible"]} vs {lo["baseline_correct"]}/{lo["eligible"]}; net {lo["net_correct"]:+d}.</p>','<h2>Most frequent baseline confusions</h2><table><tr><th>Type</th><th>True class</th><th>Predicted</th><th>Count</th></tr>']
    for r in report['confusions'][:25]:lines.append('<tr>'+''.join(f'<td>{html.escape(str(r[k]))}</td>' for k in ('kind','truth','predicted','count'))+'</tr>')
    lines+=['</table><h2>Limitations</h2><ul>']+[f'<li>{html.escape(x)}</li>' for x in report['limitations']]+['</ul>'];return '\n'.join(lines)

def timeline(rows):
    """Local, prediction-only sparse review. Intervals are input windows, not event boundaries."""
    head='''<!doctype html><meta charset="utf-8"><title>ActionLens local anchor review</title>
<style>body{font:15px system-ui;margin:25px;color:#172436}table{border-collapse:collapse;width:100%}th,td{padding:7px;border-bottom:1px solid #ddd;text-align:left}input,select{padding:6px;margin:5px}tr[hidden]{display:none}thead{position:sticky;top:0;background:#fff}small{color:#46566b}</style>
<h1>ActionLens | Sparse prediction review</h1><p>Local training-only windows. These are sampled clip predictions, not detected action boundaries or highlight segments. Class IDs are EPIC verb/noun IDs. No ground truth shown.</p>
<label>Video <select id="video"><option value="">All</option>'''
    for vid in sorted({r['video_id'] for r in rows}):head+=f'<option>{html.escape(vid)}</option>'
    head+='''</select></label><label>Policy <select id="policy">'''
    for k in POLICIES:head+=f'<option>{html.escape(k)}</option>'
    head+='''</select></label><label>Class / search <input id="query" placeholder="e.g. verb 2"></label><label><input type="checkbox" id="switched"> Switched only</label><p id="count"></p><table><thead><tr><th>Video</th><th>Window (s)</th><th>Policy</th><th>Verb / noun</th><th>Joint score</th><th>Extra views</th><th>Switched</th></tr></thead><tbody>'''
    body=[]
    for r in rows:
        for k,p in r['predictions'].items():
            x=p['top5'][0];vid=html.escape(r['video_id']);pol=html.escape(k);sw='yes' if p['switched'] else 'no'
            vals=[vid,f'{r["start"]:.2f} – {r["end"]:.2f}',pol,f'verb {x["verb_class"]} / noun {x["noun_class"]}',f'{x["confidence"]:.4f}',str(p['extra_views_requested']),sw]
            body.append(f'<tr data-video="{vid}" data-policy="{pol}" data-switch="{sw}">'+''.join(f'<td>{v}</td>' for v in vals)+'</tr>')
    tail='''</tbody></table><script>const video=document.getElementById('video'),policy=document.getElementById('policy'),query=document.getElementById('query'),switched=document.getElementById('switched');function filter(){let n=0;for(const r of document.querySelectorAll('tbody tr')){r.hidden=!!((video.value&&r.dataset.video!==video.value)||r.dataset.policy!==policy.value||(switched.checked&&r.dataset.switch!=='yes')||!r.textContent.toLowerCase().includes(query.value.toLowerCase()));if(!r.hidden)n++;}document.getElementById('count').textContent=n+' windows shown';}for(const x of [video,policy,query,switched])x.addEventListener('input',filter);filter();</script>'''
    return head+'\n'.join(body)+tail

def run(root,mode):
    require(mode in ('run','audit'),'Invalid mode')
    # Full original media, cache, checkpoint, annotation and receipt replay audit; CPU only.
    require((root/spatial.PLAN).is_file() and (root/spatial.RESULT).is_file(),'Completed v340 plan and result required')
    prior=spatial.run(root,'audit')
    with cache.acq.run_lock(root):
        source=pilot.safe_path(root,spatial.RESULT);before=file_digest(source);require(read_json(source)==prior,'Source report changed')
        sp=read_json(root/spatial.PLAN)
        frozen={'release':'0.35.0','v340_plan_sha256':FROZEN_V340,'v340_result_sha256':before,'annotation_sha256':sp['annotation_sha256'],'rules':RULES,'minimum_training_gain':2,'implementation_sha256':file_digest(Path(__file__)),'promotion':False}
        path=pilot.safe_path(root,PLAN)
        if path.exists():require(read_json(path)==frozen,'Stage B frozen plan changed')
        else:
            require(mode=='run','Stage B plan missing');path.parent.mkdir(parents=True,exist_ok=True)
            with path.open('x',encoding='utf-8') as f:json.dump(frozen,f,indent=2,sort_keys=True)
        rows,hashes=evidence(root,prior);report=analyze(rows)
        require(file_digest(source)==before and file_digest(root/ANNOTATION_REL)==sp['annotation_sha256'],'Evidence changed')
        report.update({'plan_sha256':canonical_sha(frozen),'v340_result_sha256':before,'receipt_sha256':hashes})
        target=pilot.safe_path(root,DIR)
        with tempfile.TemporaryDirectory(prefix='stageB_',dir=target.parent) as tmp:
            out=Path(tmp)
            (out/'result.json').write_text(json.dumps(report,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
            csv_write(out/'policies.csv',[{'policy':k,**{n:v for n,v in m.items() if n!='confidence_bins'}} for k,m in report['policies'].items()])
            for k in ('participant_comparison','duration_strata','spatial_disagreement','confidence_features','class_recall','confusions'):csv_write(out/(k+'.csv'),report[k])
            csv_write(out/'lopo.csv',report['lopo']['folds']);csv_write(out/'reliability.csv',[{'policy':k,**b} for k,m in report['policies'].items() for b in m['confidence_bins']])
            (out/'review.html').write_text(render(report),encoding='utf-8')
            (out/'local_timeline.html').write_text(timeline(rows),encoding='utf-8')
            # Local-only per-anchor review; never part of publication export.
            (out/'local_anchor_review.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n',encoding='utf-8')
            # Aggregate-only publication candidate; no raw annotation rows, video IDs, paths, or model assets.
            pub={k:report[k] for k in ('status','reference','rules','policies','duration_strata','spatial_disagreement','confidence_features','recommendation','limitations','weights_updated','development_labels_scored','automatic_promotion','independent_test','temporal_map_measured','new_gpu_inference')}
            pub['lopo']={k:v for k,v in report['lopo'].items() if k!='folds'};pub['plan_sha256']=report['plan_sha256']
            (out/'publication_aggregate.json').write_text(json.dumps(pub,indent=2,sort_keys=True,allow_nan=False)+'\n',encoding='utf-8')
            names=sorted(p.name for p in out.iterdir());(out/'SHA256SUMS.txt').write_text(''.join(f'{file_digest(out/n)}  {n}\n' for n in names),encoding='utf-8')
            if target.exists():
                require(target.is_dir() and sorted(p.name for p in target.iterdir())==sorted(p.name for p in out.iterdir()),'Stage B output inventory changed')
                require(all(file_digest(p)==file_digest(target/p.name) for p in out.iterdir()),'Stage B report changed')
            else:
                require(mode=='run','Stage B output missing');out.rename(target)
    return report
