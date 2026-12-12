#!/usr/bin/env python3
"""Create small JSON replay fixtures for fixed and mid-sentence block plans."""
from __future__ import annotations
import json,os,sys
sys.path.insert(0,os.path.dirname(os.path.abspath(__file__)))
from svstream import blocks as B,manifest as M

def main():
 cases=[]
 for n,label in [(4800,'exact_300ms'),(4801,'one_sample_tail'),(14480,'short_tail_after_300ms')]:
  p=B.plan_blocks(n,300,recording_id='synthetic-'+label); cases.append({'case':label,'num_samples':n,'blocks':[b.as_dict() for b in p.blocks],'coverage':p.covering_samples()==n})
 p=B.plan_blocks_varying(32000,[960,300,960],recording_id='synthetic-switch'); cases.append({'case':'dynamic_big_small_big','num_samples':32000,'block_ms_per_block':[960,300,960],'blocks':[b.as_dict() for b in p.blocks],'coverage':p.covering_samples()==32000})
 w=B.Word('AT_BOUNDARY',250,300); q=B.plan_blocks(9600,300,words=[w],recording_id='synthetic-word-boundary'); cases.append({'case':'word_end_exact_internal_boundary','boundary_sample':4800,'owner_block':q.words[0].owner_block,'start_block':q.words[0].start_block,'bisect_right_expected_owner':1,'blocks':[b.as_dict() for b in q.blocks]})
 formula=[]
 for n in [0,399,400,879,880,1839,1840,14800,14880,14960]:
  mel=max(0,(n-400)//160+1)
  formula.append({'samples':n,'committed_nonfinal':max(0,(n-880)//960+1),'fbank_frames':mel,'lfr_frames_at_final':(mel+5)//6})
 cases.append({'case':'feature_frame_count_edges','formula':formula,'contract':{'commit_offset_samples':880,'commit_stride_samples':960,'final_flush':'ceil(fbank_frames/6)','900ms_plus_5ms_nonfinal_delta':0,'900ms_plus_35ms_nonfinal_delta':1}})
 utt=next(M.iter_split('dev-clean')); fixed=B.plan_blocks(utt.num_samples,300,words=utt.words,recording_id=utt.recording_id,seed=17,epoch=0); dynamic=B.plan_blocks_varying(utt.num_samples,[960,300,960,600],words=utt.words,recording_id=utt.recording_id,seed=17,epoch=0)
 cases.append({'case':'real_dev_clean_fixed_and_switch','utterance_id':utt.utterance_id,'num_samples':utt.num_samples,'audio_path':utt.audio_path,'transcript':utt.transcript,'fixed_seed':17,'fixed_300ms':fixed.as_dict(),'dynamic_960_300_960_600ms':dynamic.as_dict()})
 out=os.path.join(os.path.dirname(os.path.abspath(__file__)),'replay_cases.json'); json.dump({'version':1,'sample_rate':16000,'cases':cases},open(out,'w',encoding='utf-8'),ensure_ascii=False,indent=2); print('wrote',out,'cases',len(cases))
if __name__=='__main__': main()
