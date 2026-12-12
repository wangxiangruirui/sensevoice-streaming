"""Extend an already evaluated e36 in an isolated directory on the same eight devices."""
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from policy import decide

BASE = Path(__file__).resolve().parent
OUT = BASE/'overnight'
STEPS = 2197
def read(p):
    return json.loads(p.read_text())
def save(name,v):
    p=OUT/name
    tmp=p.with_suffix('.tmp')
    tmp.write_text(json.dumps(v,ensure_ascii=False,indent=2,allow_nan=False)+'\n')
    tmp.replace(p)
def digest(p):
    with open(p,'rb') as f:
        return hashlib.file_digest(f,'sha256').hexdigest()
def mark(phase,**fields):
    save('state.json',dict(phase=phase,at=time.time(),**fields))

def prepare():
    assert (BASE/'job.status').read_text().strip()=='0'
    assert (BASE/'control/VERIFIED_DONE').is_file()
    assert read(BASE/'smoke.json')['passed']
    assert len(read(BASE/'test_wer.json')['cells'])==36
    assert len(read(BASE/'paired_latency.json')['cells'])==9
    assert read(BASE/'progress.json')['phase']=='verified'
    assert not (OUT/'decision_e36.json').exists()
    for e in range(32,37):
        f=f'dev_e{e}.json'
        shutil.copyfile(BASE/f,OUT/f)
        if e>32:
            (OUT/f'e{e}.pt').symlink_to(BASE/f'e{e}.pt')
    (OUT/'e32_archive').symlink_to(BASE/'e32_archive',target_is_directory=True)
    for f in ['calibration.json','smoke.json','config.json']:
        shutil.copyfile(BASE/f,OUT/f)
    assert digest(BASE/'e36.pt')==read(BASE/'dev_e36.json')['sha256']
    for r in range(8):
        f=f'rank{r}.jsonl'
        shutil.copyfile(BASE/f,OUT/f)
        assert json.loads((OUT/f).read_text().splitlines()[-1])['step']==4*STEPS

def stage(epoch):
    os.chdir(OUT)
    os.environ['V3_RESULTS']=str(OUT)
    import arm
    arm.OUT=OUT
    arm.EPOCHS=epoch-32
    # Preserve the original schedule boundary for the four completed epochs.
    arm.TOTAL=STEPS*arm.EPOCHS
    return arm

def train(epoch):
    arm=stage(epoch)
    import train_tab as train
    import torch
    plan=read(OUT/f'decision_e{epoch-1}.json')
    assert plan['next_epoch']==epoch
    os.environ['SV_TAB_RESUME_EPOCH']=str(epoch-1)
    def rate(step):
        k=step-(epoch-33)*STEPS
        if k<=0:
            return 1e-6
        hi,lo=plan['lr_high'],plan['lr_low']
        if epoch==37 and k<=150:
            return 1e-6+(hi-1e-6)*(k-1)/149
        return lo+(hi-lo)*.5*(1+math.cos(math.pi*(k-1)/(STEPS-1)))
    raw_update,raw_snapshot=train.update,train.snapshot
    def update(net,opt,teacher,alpha,*args,**kwargs):
        weights=(alpha[0],plan['beta_next'])
        record=raw_update(net,opt,teacher,weights,*args,**kwargs)
        record.update(alpha=weights[0],beta=weights[1])
        return record
    def snapshot(net,opt,step,alpha,rank):
        return raw_snapshot(net,opt,step,(alpha[0],plan['beta_next']),rank)
    train.lr_at,train.update,train.snapshot=rate,update,snapshot
    train.main()

def score_stage(epoch):
    arm=stage(epoch)
    import score
    plan=read(OUT/f'decision_e{epoch}.json')
    best=plan['best_distilled']
    def freeze():
        path=OUT/f'e{best}.pt'
        fingerprint=digest(path)
        assert fingerprint==read(OUT/f'dev_e{best}.json')['sha256']
        tmp=OUT/'best_streaming_ctc.tmp'
        shutil.copyfile(path,tmp)
        assert digest(tmp)==fingerprint
        tmp.replace(OUT/'best_streaming_ctc.pt')
        save('selection.json',dict(epoch=best,sha256=fingerprint,source_sha256=fingerprint,
             mean18={e:r['wer'] for e,r in plan['metrics'].items()},
             recommended=plan['recommended'],scoring='dev-only policy.py; evaluate strongest distilled model even if e32 retained'))
    score.freeze=freeze
    score.main()

def launch(mode,epoch):
    subprocess.run(['torchrun','--standalone','--nnodes=1','--nproc-per-node=8',
                    str(BASE/'follow.py'),mode,str(epoch)],cwd=BASE,check=True)

def finish(plan):
    epoch=plan['epoch']
    arm=stage(epoch)
    import report
    report.main()
    report_path=OUT/'REPORT.md'
    lines=report_path.read_text().splitlines()
    lines[4]='前四轮内容和时间权重见 calibration.json，此后各轮使用的权重与学习率见 schedule.json。'
    lines[5]='按开发集词错误率与整词延迟共同选出蒸馏候选。即使保留第 32 轮基线，也单列最优蒸馏候选的测试结果。'
    schedule={36:dict(alpha=read(OUT/'calibration.json')['alpha'],beta=read(OUT/'calibration.json')['beta'])}
    for e in range(37,epoch+1):
        p=read(OUT/f'decision_e{e-1}.json')
        schedule[e]=dict(alpha=schedule[36]['alpha'],beta=p['beta_next'],high=p['lr_high'],low=p['lr_low'])
    save('schedule.json',schedule)
    best=plan['best_distilled']
    lines[0]='# v3.1 蒸馏与延迟约束复评'
    lines[2]=f"截至第 {epoch} 轮。蒸馏候选 e{best}，开发集建议保留 e{plan['recommended']}。"
    report_path.write_text('\n'.join(lines)+'\n')
    recipe=read(OUT/'recipe.json')
    recipe.update(stage3='See schedule.json for time penalty and decision_e*.json for stopping.',
                  beta=schedule[max(36,best)]['beta'],recommended=plan['recommended'])
    save('recipe.json',recipe)
    test=read(OUT/'test_wer.json')
    paired=read(OUT/'paired_latency.json')
    assert len(test['cells'])==36 and test['utterances']==5559
    assert len(paired['cells'])==9 and len(set(paired['sample_ids']))==400
    assert paired['epoch']==best==read(OUT/'selection.json')['epoch']
    assert digest(OUT/'best_streaming_ctc.pt')==paired['sha256']==read(OUT/f'dev_e{best}.json')['sha256']
    assert paired['e32_sha256']==read(OUT/'dev_e32.json')['sha256']
    for r in range(8):
        with (OUT/f'rank{r}.jsonl').open() as fp:
            for count,line in enumerate(fp,1):
                record=json.loads(line)
                assert record['step']==count and math.isfinite(record['loss'])
        assert count==(epoch-32)*STEPS
    save('final.json',dict(epoch=epoch,best_distilled=best,recommended=plan['recommended'],
           stop=plan['stop'],sha256=paired['sha256'],at=time.time(),verified=True))

def main():
    mark('checking_e36')
    prepare()
    epoch=36
    while True:
        decision=decide(OUT,epoch)
        save(f'decision_e{epoch}.json',decision)
        print('Decision:',epoch,decision['stop'],decision['gains'][epoch],flush=True)
        if decision['stop']:
            break
        if epoch==36:
            shutil.copyfile(BASE/'latest.pt',OUT/'latest.pt')
        epoch+=1
        mark('training',epoch=epoch,beta=decision['beta_next'])
        launch('train',epoch)
        assert read(OUT/f'dev_e{epoch}.json')['epoch']==epoch
    mark('testing',epoch=epoch,candidate=decision['best_distilled'])
    if read(BASE/'selection.json')['epoch']==decision['best_distilled']:
        for name in ('best_streaming_ctc.pt','selection.json','test_wer.json','paired_latency.json',
                     'test_wer_and_audio_latency.json','e32_test_audio.json','recipe.json'):
            shutil.copyfile(BASE/name,OUT/name)
        sel=read(OUT/'selection.json')
        sel.update(mean18={str(e):r['wer'] for e,r in decision['metrics'].items()},
                   scoring='Reused e36-stage test of same dev-selected model',recommended=decision['recommended'])
        save('selection.json',sel)
    else:
        launch('score',epoch)
    finish(decision)
    mark('verified',epoch=epoch)

if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    if len(sys.argv)==1:
        main()
    elif sys.argv[1]=='train':
        train(int(sys.argv[2]))
    elif sys.argv[1]=='score':
        score_stage(int(sys.argv[2]))
    else:
        raise SystemExit(2)
