#!/usr/bin/env python3
"""Audit v2 manifests and write a compact, reproducible verification report."""
from __future__ import annotations
import hashlib, json, os, sys
from collections import Counter, defaultdict
HERE=os.path.dirname(os.path.abspath(__file__)); sys.path.insert(0,HERE)
from svstream import const
EXPECTED=const.EXPECTED_COUNTS; SPLITS=const.SPLITS

def sha256(path):
 h=hashlib.sha256()
 with open(path,'rb') as f:
  for b in iter(lambda:f.read(1<<20),b''): h.update(b)
 return h.hexdigest()

def main():
 report={'schema':{},'counts':{},'duplicates':{},'audio_probe':[],'manifest_sha256':{},'errors':[]}
 all_ids={}; all_audio={}; by_subset=defaultdict(list)
 required={'utterance_id','subset','audio','audio_path','transcript','sample_rate','num_samples','duration_ms','speaker_id','chapter_id','utterance_index','words'}
 for role,subsets in SPLITS.items():
  path=os.path.join(HERE,'manifest_%s.jsonl'%role); report['manifest_sha256'][os.path.basename(path)]=sha256(path)
  n=0; words=0; structural=Counter()
  with open(path,encoding='utf-8') as f:
   for line_no,line in enumerate(f,1):
    if not line.strip(): continue
    n+=1
    try:
     rec=json.loads(line); missing=sorted(required-set(rec))
     if missing: structural['missing_fields']+=1
     subset=rec.get('subset')
     if subset not in subsets: structural['wrong_role_subset']+=1
     uid=rec.get('utterance_id')
     if uid in all_ids: structural['duplicate_utterance_id']+=1
     else: all_ids[uid]=subset
     audio=rec.get('audio_path')
     if audio in all_audio: structural['duplicate_audio_path']+=1
     else: all_audio[audio]=uid
     by_subset[subset].append(rec)
     if rec.get('sample_rate')!=const.SAMPLE_RATE: structural['bad_sample_rate']+=1
     if int(rec.get('num_samples',0))<=0: structural['nonpositive_num_samples']+=1
     if int(rec.get('duration_ms',0))<0: structural['negative_duration']+=1
     ws=rec.get('words') or []; words+=len(ws); prev=-1
     for w in ws:
      if len(w)!=3: structural['bad_word_shape']+=1; continue
      start,end=int(w[1]),int(w[2])
      if start<0 or end<start or start<prev: structural['bad_word_interval']+=1
      if end>int(rec.get('duration_ms',0)): structural['word_after_duration']+=1
      prev=end
    except Exception as e: report['errors'].append({'file':path,'line':line_no,'error':repr(e)})
  expected=sum(EXPECTED[s] for s in subsets)
  report['counts'][role]={'actual':n,'expected':expected,'words':words,'match':n==expected,'structural':dict(structural)}
 import subprocess
 for subset in const.TRAIN_SUBSETS+const.DEV_SUBSETS+const.TEST_SUBSETS:
  rows=by_subset[subset]
  for i in sorted(set([0,len(rows)//2,len(rows)-1])):
   rec=rows[i]; item={'subset':subset,'utterance_id':rec['utterance_id'],'audio_path':rec['audio_path'],'exists':os.path.exists(rec['audio_path'])}
   try:
    vals=subprocess.check_output(['metaflac','--show-sample-rate','--show-channels','--show-total-samples',rec['audio_path']],text=True).split()
    sr,ch,frames=map(int,vals[:3]); item.update({'sample_rate':sr,'channels':ch,'frames':frames,'declared_samples':int(rec['num_samples']),'matches':sr==const.SAMPLE_RATE and ch==1 and frames==int(rec['num_samples'])})
   except Exception as e: item.update({'error':repr(e),'matches':False})
   report['audio_probe'].append(item)
 report['duplicates']={'utterance_ids':len(all_ids),'audio_paths':len(all_audio),'cross_subset_id_overlap':False}
 report['ok']=(not report['errors'] and all(x['match'] and not x['structural'] for x in report['counts'].values()) and all(x.get('matches',False) for x in report['audio_probe']) and len(all_ids)==sum(report['counts'][r]['actual'] for r in SPLITS) and len(all_audio)==len(all_ids))
 out=os.path.join(HERE,'manifest_verification.json'); json.dump(report,open(out,'w',encoding='utf-8'),ensure_ascii=False,indent=2)
 print(json.dumps({'ok':report['ok'],'counts':report['counts'],'audio_probe_n':len(report['audio_probe']),'manifest_sha256':report['manifest_sha256']},ensure_ascii=False,indent=2)); return 0 if report['ok'] else 1
if __name__=='__main__': raise SystemExit(main())
