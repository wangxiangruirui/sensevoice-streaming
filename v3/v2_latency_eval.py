"""Full raw-wave v2 single-stream latency evaluation.

This measures one utterance at a time on the public forward_online API. The
reported timeline replays audio at its source clock and adds measured feature,
encoder, and CTC argmax time to each block. Word confirmation is assigned to
the block containing the final SentencePiece token of each predicted word.
"""
from __future__ import annotations
import argparse, hashlib, json, math, re, sys, time
from pathlib import Path
import numpy as np


def digest(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(1<<20),b''): h.update(b)
    return h.hexdigest()

def frame_count(samples, final):
    if final:
        mel=max(0,1+(samples-400)//160)
        return (mel+5)//6
    return max(0,1+(samples-880)//960)

def words(text):
    return re.findall(r"[A-Z]+(?:'[A-Z]+)?",str(text or '').upper().replace('-',' ').replace('/',' '))

def align(ref,hyp):
    n,m=len(ref),len(hyp); d=[[0]*(m+1) for _ in range(n+1)]; op=[[None]*(m+1) for _ in range(n+1)]
    for i in range(1,n+1): d[i][0]=i; op[i][0]='del'
    for j in range(1,m+1): d[0][j]=j; op[0][j]='ins'
    for i in range(1,n+1):
        for j in range(1,m+1):
            cand=[(d[i-1][j-1]+(ref[i-1]!=hyp[j-1]),'match' if ref[i-1]==hyp[j-1] else 'sub'),(d[i-1][j]+1,'del'),(d[i][j-1]+1,'ins')]
            d[i][j],op[i][j]=min(cand,key=lambda x:(x[0],{'match':0,'sub':1,'del':2,'ins':3}[x[1]]))
    i,j=n,m; pairs=[]; sub=ins=dele=match=0
    while i or j:
        kind=op[i][j]
        if kind in ('match','sub'):
            pairs.append((i-1,j-1,kind)); match+=kind=='match'; sub+=kind=='sub'; i-=1; j-=1
        elif kind=='del': dele+=1; pairs.append((i-1,None,kind)); i-=1
        else: ins+=1; pairs.append((None,j-1,kind)); j-=1
    return {'errors':sub+ins+dele,'sub':sub,'ins':ins,'del':dele,'match':match,'pairs':list(reversed(pairs))}

def token_words(ids,tokens,blocks,finish_ms):
    out=[]; cur=''; last_block=0; last_time=0.0
    for tid,bidx in zip(ids,blocks):
        if tid in (0,1,2) or tid<0 or tid>=len(tokens): continue
        p=tokens[tid]; last_block=int(bidx); last_time=float(finish_ms[last_block])
        if p.startswith('▁'):
            if cur: out.append((cur,last_block,last_time))
            cur=p[1:]
        else: cur+=p
    if cur: out.append((cur,last_block,last_time))
    return out

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--root',type=Path,required=True); ap.add_argument('--checkpoint',type=Path,required=True)
    ap.add_argument('--checkpoint-sha256',required=True); ap.add_argument('--subset',choices=['test-clean','test-other'],required=True)
    ap.add_argument('--tier-ms',type=int,choices=[300,660,960],required=True); ap.add_argument('--history-multiplier',type=int,choices=[2,3,4],required=True)
    ap.add_argument('--out',type=Path,required=True); ap.add_argument('--max-utts',type=int,default=0)
    a=ap.parse_args(); root=a.root.resolve(); original=root.parents[1]
    sys.path[:0]=[str(root),str(root/'model'),str(root/'data'),str(root/'train'),str(original/'eval')]
    import torch, soundfile as sf
    from streaming_sensevoice import load_streaming_sensevoice
    from svstream.features import StreamingFeatureExtractor
    from svstream import manifest
    from sv_stream_lib import SpTokenizer
    ck=a.checkpoint.resolve(); assert digest(ck)==a.checkpoint_sha256
    payload=torch.load(ck,map_location='cpu',mmap=True,weights_only=False); cfg=payload['config']; model_dir=Path(cfg['model_dir'])
    sv=load_streaming_sensevoice(str(model_dir),device='cpu',pos_offset=4,attention_mode='block_bidirectional',history_multiplier=a.history_multiplier,verbose=False)
    sv.model.load_state_dict(payload['model'],strict=True); del payload
    device='cuda' if torch.cuda.is_available() else 'cpu'; assert device=='cuda','full latency requires CUDA'
    sv.to(device).eval(); torch.set_num_threads(2)
    tok=SpTokenizer(str(model_dir/'chn_jpn_yue_eng_ko_spectok.bpe.model'),str(model_dir/'tokens.json'))
    fe=StreamingFeatureExtractor(cmvn_file=str(model_dir/'am.mvn'),dither=0.0)
    manifest_path=root/'data'/'manifest_test.jsonl'; utts=[u for u in manifest.read_manifest_jsonl(str(manifest_path)) if u.subset==a.subset]
    if a.max_utts: utts=utts[:a.max_utts]
    tier=a.tier_ms//60; packet=a.tier_ms*16; rows=[]; block_delays=[]; first_tokens=[]; word_times=[]; t0=time.perf_counter()
    with torch.inference_mode():
      for ni,utt in enumerate(utts):
        wave,sr=sf.read(utt.audio_path,dtype='float32',always_2d=False); assert sr==16000 and wave.ndim==1 and len(wave)==utt.num_samples
        fst=fe.new_state(); state=sv.init_state(1,tier_frames=tier,max_tier_frames=16,device=device,attention_mode='block_bidirectional',history_multiplier=a.history_multiplier)
        frames=[]; frame_blocks=[]; finishes=[]; records=[]; prev_finish=0.0; nblocks=math.ceil(len(wave)/packet)
        for ib in range(nblocks):
            start=ib*packet; end=min(start+packet,len(wave)); final=ib==nblocks-1
            tfeat=time.perf_counter(); feat,n,fst=fe.push(wave[start:end],final,fst); feat_s=time.perf_counter()-tfeat
            assert n==frame_count(end,final)-frame_count(start,False)
            x=torch.from_numpy(feat).to(device).unsqueeze(0)
            if device=='cuda': torch.cuda.synchronize()
            tfwd=time.perf_counter(); out=sv.forward_online(x,state,is_final=final,tier_frames=tier,with_ctc=True); torch.cuda.synchronize(); fwd_s=time.perf_counter()-tfwd
            tdecode=time.perf_counter(); ids=out.ctc_logits[0].argmax(-1).cpu().tolist(); decode_s=time.perf_counter()-tdecode
            frames.extend(ids); frame_blocks.extend([ib]*len(ids)); audio_end=end/16.0
            finish=max(audio_end,prev_finish)+(feat_s+fwd_s+decode_s)*1000.0; prev_finish=finish; finishes.append(finish)
            block_delays.append(finish-audio_end); records.append({'block':ib,'start_sample':start,'end_sample':end,'n_feat':n,'audio_end_ms':audio_end,'feature_ms':feat_s*1000,'encoder_ms':fwd_s*1000,'ctc_argmax_ms':decode_s*1000,'finish_ms':finish,'is_final':final})
        collapsed=[]; cblocks=[]; previous=None
        for tid,bidx in zip(frames,frame_blocks):
            if tid!=previous and tid!=0: collapsed.append(tid); cblocks.append(bidx)
            previous=tid
        pred_words=token_words(collapsed,tok.tokens,cblocks,finishes); ref_words=words(utt.transcript); hyp_words=[x[0].upper() for x in pred_words]; al=align(ref_words,hyp_words)
        for ri,hi,kind in al['pairs']:
            if kind=='match':
                # Report confirmation latency after the reference word end,
                # matching the v1 audit rather than absolute utterance time.
                word_times.append(pred_words[hi][2] - float(utt.words[ri].end_ms))
        if pred_words: first_tokens.append(pred_words[0][2])
        rows.append({'utterance_id':utt.utterance_id,'subset':utt.subset,'n_samples':len(wave),'n_frames':len(frames),'reference_words':len(ref_words),'hypothesis_words':len(hyp_words),'scores':{k:v for k,v in al.items() if k!='pairs'},'blocks':records,'predicted_words':pred_words})
        if (ni+1)%100==0: print(json.dumps({'event':'progress','done':ni+1,'total':len(utts)}),flush=True)
    pred_path=a.out.with_suffix('.jsonl'); pred_path.parent.mkdir(parents=True,exist_ok=True); pred_path.write_text('\n'.join(json.dumps(r,ensure_ascii=False) for r in rows)+'\n')
    def pct(v,q):
        if not v:return None
        z=sorted(v); x=(len(z)-1)*q; lo=int(x); hi=min(lo+1,len(z)-1); return z[lo]+(z[hi]-z[lo])*(x-lo)
    total_ref=sum(r['scores']['match']+r['scores']['sub']+r['scores']['del'] for r in rows); total_err=sum(r['scores']['errors'] for r in rows)
    out={'status':'completed','subset':a.subset,'tier_ms':a.tier_ms,'history_multiplier':a.history_multiplier,'checkpoint_sha256':a.checkpoint_sha256,'device':torch.cuda.get_device_name(),'torch_version':torch.__version__,'manifest_sha256':digest(manifest_path),'model_source_sha256':digest(root/'model/streaming_sensevoice.py'),'utterances':len(rows),'ref_words':total_ref,'errors':total_err,'wer_percent':100*total_err/max(1,total_ref),'block_finish_delay_ms':{'p50':pct(block_delays,.5),'p90':pct(block_delays,.9),'p99':pct(block_delays,.99),'n':len(block_delays)},'first_nonblank_finish_ms':{'p50':pct(first_tokens,.5),'p90':pct(first_tokens,.9),'p99':pct(first_tokens,.99),'n':len(first_tokens)},'correct_word_confirmation_ms':{'p50':pct(word_times,.5),'p90':pct(word_times,.9),'p99':pct(word_times,.99),'n':len(word_times)},'wall_s':time.perf_counter()-t0,'predictions_sha256':digest(pred_path)}
    a.out.parent.mkdir(parents=True,exist_ok=True); a.out.write_text(json.dumps(out,indent=2)); print(json.dumps(out))
if __name__=='__main__': main()
