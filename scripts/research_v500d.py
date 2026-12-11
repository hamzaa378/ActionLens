import argparse,json,sys
from pathlib import Path
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT/'src'));sys.path.insert(0,str(ROOT/'scripts'))
from actionlens import validation_v500d as v
from actionlens.training_cohort_v160 import write_report
p=argparse.ArgumentParser();sp=p.add_subparsers(dest='command',required=True)
a=sp.add_parser('inventory');a.add_argument('--output',type=Path,required=True)
a=sp.add_parser('freeze');a.add_argument('--folder',type=Path,required=True);a.add_argument('--confirm-unused',action='store_true');a.add_argument('--inventory',type=Path,required=True);a.add_argument('--inventory-sha',required=True);a.add_argument('--max-videos',type=int,default=v.MAX_VIDEOS);a.add_argument('--max-anchors',type=int,default=v.MAX_ANCHORS)
a=sp.add_parser('predict');a.add_argument('--folder',type=Path,required=True);a.add_argument('--protocol-sha',required=True);a.add_argument('--authorize-inference',action='store_true')
a=sp.add_parser('score');a.add_argument('--folder',type=Path,required=True);a.add_argument('--protocol-sha',required=True);a.add_argument('--predictions-sha',required=True)
a=sp.add_parser('review');a.add_argument('--folder',type=Path,required=True);a.add_argument('--predictions-sha',required=True);a.add_argument('--video',required=True);a.add_argument('--output',type=Path,required=True);a.add_argument('--reviewer',default='reviewer01');a.add_argument('--seed',type=int,default=500)
a=sp.add_parser('collect');a.add_argument('--folder',type=Path,required=True);a.add_argument('--ratings',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
a=sp.add_parser('bundle');a.add_argument('--folder',type=Path,required=True);a.add_argument('--output',type=Path,required=True)
if __name__=='__main__':
    args=p.parse_args()
    try:
        if args.command=='inventory':
            v.require(not args.output.exists(),'Inventory output exists');r=v.inventory(ROOT);args.output.mkdir(parents=True);write_report(args.output/'inventory.json',r);r={k:x for k,x in r.items() if k!='candidates'} | {'candidate_count':len(r['candidates'])}
        elif args.command=='freeze':r=v.freeze(ROOT,args.folder.resolve(),args.confirm_unused,args.max_videos,args.max_anchors,args.inventory,args.inventory_sha)
        elif args.command=='predict':r=v.infer(ROOT,args.folder.resolve(),args.protocol_sha,args.authorize_inference)
        elif args.command=='score':
            r=v.score(ROOT,args.folder.resolve(),args.protocol_sha,args.predictions_sha);r={k:r[k] for k in ('status','eligible','per_video','paired_factorized_reference','independent_test')}
        elif args.command=='review':r=v.review_pack(args.folder,args.predictions_sha,args.video,args.output,args.reviewer,args.seed)
        elif args.command=='collect':r=v.review.collect(args.folder,args.ratings,args.output)
        else:r=v.bundle(args.folder,args.output)
        print(json.dumps(r,indent=2,allow_nan=False))
    except (ValueError,RuntimeError,KeyError,TypeError,OSError,ImportError) as e:print('V500D_BLOCKED:',e,file=sys.stderr);sys.exit(2)
