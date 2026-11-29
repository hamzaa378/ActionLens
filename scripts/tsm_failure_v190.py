"""ActionLens v0.19: read-only failure diagnostics + TRAIN-only frozen LOPO.

No P05/P06/P01 annotations or original MP4 data are used to fit/adjust any
candidate. Native LOPO (P02/P03/P04 only) requires explicit local authorization.
"""
from __future__ import annotations
import argparse
from pathlib import Path
import json
import sys

ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from actionlens.head_failure_v190 import (
    ImprovementError,read_only_failure_postmortem,class_coverage_atlas,
    conservative_lopo_plan,audit_frozen_lopo,write_once,report_html,
    DIAGNOSTIC_REL,TRAIN_COVERAGE_REL,PLAN_REL,
    native_train_and_score_lopo,audit_lopo_receipts,FOLDS,
)
from actionlens.training_cohort_v160 import read_json


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--mode',choices=('postmortem','plan','audit','fit-lopo','audit-lopo'),required=True)
    p.add_argument('--heldout',choices=FOLDS)
    p.add_argument('--authorize',choices=('LOPO',))
    args=p.parse_args()
    try:
        if args.mode=='postmortem':
            existing=read_only_failure_postmortem(ROOT)
            write_once(ROOT/DIAGNOSTIC_REL,existing)
            print('V190_DIAG: READ_ONLY_FAILED_HEAD_EVIDENCE_VERIFIED')
            print('HEAD_MEAN_PAIR_DELTA:',existing['mean_participant_pair_delta'])
            print('HEAD_MEAN_MAP_DELTA:',existing['mean_participant_temporal_map_delta'])
            print('OLD_CHECKPOINT_UNCHANGED: True')
        elif args.mode=='plan':
            if not (ROOT/DIAGNOSTIC_REL).is_file():raise ImprovementError('Run read-only postmortem before planning')
            old=read_only_failure_postmortem(ROOT)
            if read_json(ROOT/DIAGNOSTIC_REL)!=old:raise ImprovementError('Old head failure receipt modified')
            coverage=class_coverage_atlas(ROOT)
            plan=conservative_lopo_plan(ROOT)
            write_once(ROOT/TRAIN_COVERAGE_REL,coverage)
            write_once(ROOT/PLAN_REL,plan)
            page=report_html(old,coverage,plan)
            target=ROOT/'reports/v190/head_failure_diagnostics.html'
            target.parent.mkdir(parents=True,exist_ok=True)
            if target.exists():
                if target.read_text(encoding='utf8')!=page:raise ImprovementError('Report HTML differs from frozen evidence')
            else:target.write_text(page,encoding='utf8')
            print('V190_DIAG: TRAIN_ONLY_EXPANDED_LOPO_PLAN_FROZEN')
            print('ORIGINAL_CLIPS:',coverage['original_total_clips'])
            print('EXPANDED_CLIPS:',coverage['expanded_total_clips'])
            print('ORIGINAL_JOINT_PAIRS:',coverage['original_joint_pairs'])
            print('EXPANDED_JOINT_PAIRS:',coverage['expanded_joint_pairs'])
            print('LOPO_NATIVE_GPU_DONE: False')
        elif args.mode=='audit':
            old=read_only_failure_postmortem(ROOT)
            coverage=class_coverage_atlas(ROOT)
            plan=conservative_lopo_plan(ROOT)
            audit_frozen_lopo(ROOT,plan)
            if not (read_json(ROOT/DIAGNOSTIC_REL)==old and read_json(ROOT/TRAIN_COVERAGE_REL)==coverage and read_json(ROOT/PLAN_REL)==plan):
                raise ImprovementError('Frozen v0.19 diagnostics/source changed')
            if (ROOT/'reports/v190/head_failure_diagnostics.html').read_text(encoding='utf8')!=report_html(old,coverage,plan):
                raise ImprovementError('v0.19 HTML does not match source evidence')
            print('V190_DIAG: READ_ONLY_POSTMORTEM_AND_TRAIN_ONLY_PLAN_REPRODUCIBLE')
            print('TRAIN_ONLY_FOLDS:',','.join(f['heldout_participant'] for f in plan['folds']))
        elif args.mode=='fit-lopo':
            if args.authorize!='LOPO':raise ImprovementError('Explicit LOPO authorization required for GPU train-only experiment')
            if args.heldout not in FOLDS:raise ImprovementError('Specify exactly one TRAIN heldout participant')
            plan=read_json(ROOT/PLAN_REL)
            audit_frozen_lopo(ROOT,plan)
            result=native_train_and_score_lopo(ROOT,plan,args.heldout)
            print('V190_TRAIN_ONLY_LOPO:',result['status'])
            print('HELDOUT_TRAIN_PARTICIPANT:',result['heldout_train_participant'])
            print('DELTA_PAIR:',result['delta_pair_agreement'])
            print('DELTA_INTERNAL_MAP:',result['delta_internal_temporal_map'])
            print('MODEL_PROMOTED: False')
        else:
            plan=read_json(ROOT/PLAN_REL)
            result=audit_lopo_receipts(ROOT,plan)
            print('V190_TRAIN_ONLY_LOPO:',result['status'])
            print('COMPLETED:',','.join(x['participant_id'] for x in result['completed']))
            print('MISSING:',','.join(result['missing']))
            completed_ids='_'.join(x['participant_id'] for x in result['completed']) or 'none'
            write_once(ROOT/'reports/v190'/('train_only_lopo_audit_'+completed_ids+'.json'),result)
        return 0
    except (ImprovementError,ValueError,RuntimeError,TypeError,KeyError,FileNotFoundError,OSError) as exc:
        print('V190_DIAG_BLOCKED:',str(exc),file=sys.stderr)
        return 2

if __name__=='__main__':raise SystemExit(main())
