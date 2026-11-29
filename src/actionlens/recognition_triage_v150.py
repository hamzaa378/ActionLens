"""V0.15 retrospective, non-training error budget and research priorities.
All values are from the already inspected P01_11 outputs. No candidate selection.
"""
from __future__ import annotations
import html
import json
import math

class TriageError(ValueError):pass

def triage(model:dict, evaluation:dict, temporal:dict)->dict:
    if (model.get('video_id'),evaluation.get('video_id'),temporal.get('video_id'))!=('P01_11',)*3:
        raise TriageError('Expected the established inspected P01_11 analysis')
    if (model.get('release'),evaluation.get('release'),temporal.get('release'))!=('0.14.0','0.14.0','0.13.0'):
        raise TriageError('Source report release mismatch')
    if model.get('source_model_report_sha256')!=evaluation.get('source_model_report_sha256'):
        raise TriageError('Model-only and annotated reports belong to different model sources')
    n=evaluation['eligible_midpoint_windows'];error=evaluation['recognition_error_attribution']
    total=sum(error.values())
    if total!=n or not n:raise TriageError('Corrupt recognition error accounting')
    correct=error['both correct'];wrong=n-correct
    recover=int(evaluation['top5_pair_recoverable_wrong_top1']);miss=int(evaluation['unrecoverable_outside_top5'])
    if recover+miss!=wrong:raise TriageError('Top-five error accounting disagrees with eligible errors')
    change=evaluation['frozen_candidate_recognition']
    if change['candidate_correct']!=change['original_correct']+change['corrected_original_errors']-change['introduced_new_errors']:
        raise TriageError('Sequence decoder correction accounting mismatch')
    b=evaluation['temporal_detection']['baseline']['internal_map']
    c=evaluation['temporal_detection']['frozen_candidate']['internal_map']
    confusion=temporal['methods']['V080_STRIDE_DERIVED_EVENTS']['thresholds']
    at03=next((t for t in confusion if abs(t['tiou']-.3)<1e-6),None)
    if at03 is None:raise TriageError('Missing the original IoU 0.3 diagnostic')
    fp=at03['false_positives'];types=at03['false_positive_reasons']
    if sum(types.values())!=fp:raise TriageError('False-positive taxonomy inconsistent')
    out={
      'release':'0.15.0','status':'P01_11_EXPLORATORY_TRIAGE_NO_NEW_MODEL_TRAINING',
      'source_model_sha256':model['source_model_report_sha256'],
      'eligible_windows':n,'original_correct':correct,'original_wrong':wrong,
      'wrong_noun_only':error['wrong noun only'],'wrong_verb_only':error['wrong verb only'],
      'both_wrong':error['both verb and noun wrong'],
      'wrong_top1_recoverable_in_top5':recover,'wrong_top1_unrecoverable_outside_top5':miss,
      'top5_recovery_oracle_upper_bound_if_all_recovered':round((correct+recover)/n,6),
      'frozen_decoder':{
         'baseline_correct':change['original_correct'],
         'candidate_correct':change['candidate_correct'],
         'corrected_errors':change['corrected_original_errors'],
         'new_errors':change['introduced_new_errors'],
         'baseline_internal_map':b,'candidate_internal_map':c,
         'delta_internal_map':round(c-b,6),
         'not_promoted':True},
      'internal_iou_03_false_positives':fp,
      'internal_iou_03_wrong_pair_false_positives':types['wrong_pair_overlapping_annotated_action'],
      'internal_iou_03_boundary_false_positives':types['same_pair_boundary_or_overlap_error'],
      'empirical_top1_correctness_proxy_ece':evaluation['reliability']['ten_bin_empirical_score_gap_ece'],
      'empirical_top1_correctness_proxy_brier':evaluation['reliability']['top1_binary_correctness_brier'],
      'research_workstreams':[
       {'workstream':'training_only_top5_reranking',
        'potentially_addressable_mistakes':recover,
        'caution':'An oracle upper bound, not expected model improvement'},
       {'workstream':'improve_backbone_recognition_with_train_data',
        'unrecoverable_mistakes':miss,
        'caution':'Requires genuinely new training data/model training; no such work completed by this report'},
       {'workstream':'higher_temporal_IoU',
        'boundary_related_false_positives':types['same_pair_boundary_or_overlap_error'],
        'caution':'Boundary improvements alone cannot correct wrong verb/noun predictions'},
       {'workstream':'train_only_correctness_calibration',
        'descriptive_ece':evaluation['reliability']['ten_bin_empirical_score_gap_ece'],
        'caution':'Reliability improvement does not imply greater recognition accuracy'}],
      'selection_rule':'NO_P01_11_MODEL_SELECTION',
      'heldout_evidence':False,
      'limitations':['Inspected single validation video; no generalization or causal improvement claim',
                     'Overlapping clips are not independent samples',
                     'Oracle top5 recall is an upper bound, not measured performance',
                     'mAP here is not the official challenge scorer']}
    return out

def dashboard(r:dict)->str:
    def cell(value):return html.escape(str(value))
    stat=[('Eligible annotated windows',r['eligible_windows']),
          ('Correct original top-1',r['original_correct']),
          ('Incorrect original top-1',r['original_wrong']),
          ('Recoverable within top-5 (oracle)',r['wrong_top1_recoverable_in_top5']),
          ('Correct pair absent from top-5',r['wrong_top1_unrecoverable_outside_top5']),
          ('Wrong noun only',r['wrong_noun_only']),('Wrong verb only',r['wrong_verb_only']),('Both wrong',r['both_wrong']),
          ('Baseline temporal mAP (internal)',r['frozen_decoder']['baseline_internal_map']),
          ('Frozen decoder temporal mAP (internal)',r['frozen_decoder']['candidate_internal_map'])]
    rows=''.join(f'<tr><th>{cell(k)}</th><td>{cell(v)}</td></tr>' for k,v in stat)
    todo=''.join(f'<tr><td>{cell(x["workstream"])}</td><td>{cell(x.get("potentially_addressable_mistakes", x.get("unrecoverable_mistakes",x.get("boundary_related_false_positives",x.get("descriptive_ece")))))}</td><td>{cell(x["caution"])}</td></tr>' for x in r['research_workstreams'])
    return ('<!doctype html><html lang="en"><head><meta charset="utf-8"><title>ActionLens v0.15: Research decision audit</title>'
       '<style>body{font:15px/1.6 system-ui;background:#f5f7fa;color:#19324d;margin:32px auto;max-width:960px;padding:16px}'
       'main{background:white;border:1px solid #dae2ea;border-radius:14px;padding:25px}table{border-collapse:collapse;width:100%}'
       'td,th{text-align:left;padding:9px;border-bottom:1px solid #e1e7ee}h1{font-size:26px}.note{color:#8d302b}</style></head><body><main>'
       '<h1>ActionLens · Recognition improvement opportunity</h1>'
       '<p class="note">P01_11 was repeatedly inspected. No model was selected or trained using these results.</p>'
       '<h2>What the existing evaluation actually shows</h2><table>'+rows+'</table>'
       '<h2>Research workstreams</h2><table><tr><th>Workstream</th><th>Observed opportunity</th><th>Interpretation</th></tr>'+todo+'</table>'
       '<p><strong>Guard:</strong> The original pretrained TSM, accepted MP4, and official challenge results are unchanged. '
       'A training-only top-5 reranker and correctness calibrator are available separately, pending new participant-disjoint train-split predictions.</p></main></body></html>')
