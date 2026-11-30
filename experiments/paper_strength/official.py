"""Original released SE-infinity model, with explicitly verified native feature encoding."""
import json
import time
from pathlib import Path
import numpy as np
import torch
from sgfmill import boards
from experiments.strength.data import save
from experiments.strength.engine import sha
from experiments.strength.go import point

def encode_native(states,colors,device='cpu'):
    # Stored arrays are top-left based. MiniZero's pos = row*19+col is bottom-left based.
    a=torch.as_tensor(np.ascontiguousarray(states[:,:,::-1,:]),device=device)
    white=torch.as_tensor(colors,device=device).bool().view(-1,1,1,1)
    own=torch.where(white,2,1);opp=3-own
    x=torch.stack((a==own,a==opp),dim=2).flatten(1,2).float()
    w=white.float().expand(-1,1,19,19)
    return torch.cat((x,1-w,w),dim=1)

def after_snapshot(state,move,color):
    board=boards.Board(19)
    black=[(18-int(r),int(c)) for r,c in np.argwhere(state[0]==1)]
    white=[(18-int(r),int(c)) for r,c in np.argwhere(state[0]==2)]
    if not board.apply_setup(black,white,[]):raise ValueError('Invalid pre-state snapshot')
    pos=point(move,19)
    if pos is not None:board.play(*pos,color.lower())
    after=np.zeros((19,19),dtype=np.uint8)
    for c,(r,col) in board.list_occupied_points():after[18-r,col]=1 if c=='b' else 2
    return np.concatenate((after[None],state[:7]),axis=0)

def run(config):
    out=Path(config['output_dir']);protocol_path=Path('experiments/paper_strength/official_protocol.json')
    protocol=json.loads(protocol_path.read_text(encoding='utf-8'))
    if (out/'official_summary.json').exists():return
    if (out/'evaluation.json').exists():raise RuntimeError('Cannot add original-model variants after test evaluation')
    installation=json.loads(Path(protocol['installation']).read_text(encoding='utf-8'))
    model_hash=sha(protocol['model'])
    if model_hash!=installation['model_sha256']:raise RuntimeError('Official model hash mismatch')
    save(out/'official_frozen_protocol.json',{'protocol':protocol,'model_sha256':model_hash,'installation':installation,
        'frozen_before_test':True,'source_files':{str(p):sha(p) for p in Path('tools/strength-estimator/source').rglob('*') if p.is_file()}})
    with np.load(out/'positions.npz') as archive:data={k:archive[k] for k in archive.files if k in ('states','colors','gameids','turns')}
    rows=json.loads((out/'manifest.json').read_text(encoding='utf-8'))
    selected=np.flatnonzero(np.isin(data['gameids'],[i for i,r in enumerate(rows) if r['role']!='se_train']))
    # Only actual sampled decisions are scored. Source SGFs supply the actual move.
    from experiments.strength.go import parse_sgf
    games={i:parse_sgf(r['sgf']) for i,r in enumerate(rows) if r['role']!='se_train'}
    n=len(data['colors']);result={'pre':np.full(n,np.nan,dtype=np.float32),'post':np.full(n,np.nan,dtype=np.float32)}
    torch.set_num_threads(4);torch.backends.cudnn.benchmark=True
    net=torch.jit.load(protocol['model'],map_location='cuda').eval();start=time.perf_counter()
    assert net.get_num_input_channels()==18 and net.get_num_blocks()==20 and net.get_type_name()=='bt'
    check=selected[np.linspace(0,len(selected)-1,16,dtype=int)]
    # Precision calibration only on meta_train, never test/validation values.
    check=np.array([i for i in selected if rows[int(data['gameids'][i])]['role']=='meta_train'])[np.linspace(0,sum(rows[int(data['gameids'][i])]['role']=='meta_train' for i in selected)-1,16,dtype=int)]
    x=encode_native(data['states'][check],data['colors'][check],'cuda')
    with torch.inference_mode():fp32=net(x)['score'].flatten().cpu().numpy()
    net=net.half()
    with torch.inference_mode():fp16=net(x.half())['score'].flatten().float().cpu().numpy()
    max_delta=float(np.max(np.abs(fp32-fp16)))
    save(out/'official_precision_check.json',{'n':16,'source':'meta_train only','max_absolute_beta_delta':max_delta,'mean_absolute_beta_delta':float(np.mean(np.abs(fp32-fp16)))})
    if max_delta>.05:raise RuntimeError('FP16 discrepancy exceeds registered 0.05 beta threshold')
    checkpoint=out/'official_partial.npz';offset=0
    if checkpoint.exists():
        with np.load(checkpoint) as a:
            offset=int(a['completed']);result['pre']=a['pre'];result['post']=a['post']
    batch=protocol['batch_size']
    with torch.inference_mode():
        for lo in range(offset,len(selected),batch):
            idx=selected[lo:lo+batch];states=data['states'][idx];colors=data['colors'][idx]
            x=encode_native(states,colors,'cuda').half()
            result['pre'][idx]=net(x)['score'].flatten().float().cpu().numpy()
            post=np.stack([after_snapshot(state,games[int(data['gameids'][i])].moves[int(data['turns'][i])][1],rows[int(data['gameids'][i])]['color']) for state,i in zip(states,idx)])
            x=encode_native(post,1-colors,'cuda').half()
            result['post'][idx]=net(x)['score'].flatten().float().cpu().numpy()
            if lo%4096==0 or lo+batch>=len(selected):
                tmp=out/'official_partial.tmp.npz';np.savez(tmp,pre=result['pre'],post=result['post'],completed=min(lo+batch,len(selected)));tmp.replace(checkpoint)
                print(f'official SE {min(lo+batch,len(selected))}/{len(selected)} positions, {time.perf_counter()-start:.1f}s',flush=True)
    for key,value in result.items():
        assert np.isfinite(value[selected]).all()
        np.save(out/f'official_scores_{key}.npy',value)
    save(out/'official_summary.json',{'positions':len(selected),'model_sha256':model_hash,'blocks':20,'channels':256,
        'parameters':sum(p.numel() for p in net.parameters()),'seconds_this_run':time.perf_counter()-start,
        'precision':'FP16','max_fp32_fp16_beta_delta':max_delta,'alignments':['native_pre','mover_post'],
        'score_semantics':'Official scalar output from state history. Public evaluator uses pre-move state; separate post-move control includes actual target action via resulting board.',
        'no_test_retuning':True})

if __name__=='__main__':run(json.loads(Path('experiments/paper_strength/config.json').read_text()))
