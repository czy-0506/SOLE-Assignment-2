"""Verify L8 evidence and reproduce the calculations without install or cluster access."""
import argparse
from array import array
import csv
import hashlib
import json
import math
from pathlib import Path
import statistics
import struct
import sys
from source.vector_rescale_model import f32, squared_norm

ROOT = Path(__file__).resolve().parent
CASE = 'VectorRescaleIntensityImageFilter'
EPS = 1e-5
PHASES = ('timed_initial_sync_and_invalidation_ms','timed_update_and_sync_ms','timed_download_and_sync_ms')
MODES = ('cpu','off','on')
COUNT = 2 * 1024 * 1024

def read(path):
    return json.loads(path.read_text(encoding='utf-8'))

def sha(path):
    h = hashlib.sha256()
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()

def require(condition, message):
    if not condition:
        raise ValueError(message)

def verify_inventory():
    rows=(ROOT/'evidence/data.sha256').read_text(encoding='utf-8').splitlines()
    for row in rows:
        expected, name = row.split('  ',1)
        path=(ROOT/name).resolve()
        require(ROOT in path.parents and path.is_file() and sha(path)==expected, f'File hash mismatch: {name}')
    return len(rows)

def load_array(path, expected):
    require(path.stat().st_size==8*COUNT, f'Wrong array size: {path}')
    require(sha(path)==expected, f'Wrong array SHA-256: {path}')
    data=array('d')
    with path.open('rb') as stream:
        data.fromfile(stream,COUNT)
    if sys.byteorder != 'little':
        data.byteswap()
    require(all(math.isfinite(x) for x in data), f'Non-finite output: {path}')
    return data

def compare(reference, candidate):
    count = len(reference)
    require(count == len(candidate) == COUNT, 'Image dimensions differ')
    max_abs = abs_sum = squared = norm = 0.0
    outside = 0
    for x, y in zip(reference, candidate):
        diff = abs(x-y)
        max_abs = max(max_abs, diff)
        abs_sum += diff
        squared += diff*diff
        norm += x*x
        outside += diff>EPS
    return {'components':count,'max_abs':max_abs,'mean_abs':abs_sum/count,
            'rmse':math.sqrt(squared/count),'relative_l2':math.sqrt(squared/norm) if norm else None,
            'n_abs_gt_1e_5':outside,'pass':outside==0}

def timing(values):
    require(len(values)>1 and all(math.isfinite(x) and x>0 for x in values),'Invalid timing samples')
    ordered=sorted(values)
    pos=0.95*(len(ordered)-1)
    lo,hi=math.floor(pos),math.ceil(pos)
    return {'n':len(values),'mean_ms':statistics.mean(values),'median_ms':statistics.median(values),
            'sd_ms':statistics.stdev(values),'min_ms':ordered[0],'max_ms':ordered[-1],
            'p95_ms':ordered[lo]+(pos-lo)*(ordered[hi]-ordered[lo])}

def ratios(t):
    a,b,c=(t[m]['mean_ms'] for m in MODES)
    return {'cpu_off':a/b,'off_on':b/c,'cpu_on':a/c}

def load_metric(path, mode):
    m=read(path)
    require(m['function']==CASE and m['status']=='VALID' and m['shape']==[1024,1024] and m['mode']==mode,path)
    require(m['output_components']==COUNT and m['output_finite'], f'Expected a full finite output in {path}')
    return m

def current(root):
    p=root/'cases'/CASE
    batches=sorted(p.glob('batch_*'))
    require(bool(batches),'No GPU batches')
    ref=load_metric(p/'reference/reference.json','reference')
    cpu=load_metric(p/'cpu/cpu.json','cpu')
    t={'cpu':cpu['samples'],'off':[],'on':[]}
    ref_values=load_array(p/'reference/reference.f64',ref['output_sha256'])
    cpu_values=load_array(p/'cpu/cpu.f64',cpu['output_sha256'])
    checks, phases, samples = {}, {m:{x:[] for x in PHASES} for m in ('off','on')}, []
    samples.extend(['cpu','all',i,value,'','',''] for i,value in enumerate(cpu['samples'],1))
    for batch in batches:
        values={}
        for mode in ('off','on'):
            m=load_metric(batch/(mode+'.json'),mode)
            require(all(c==0 for c in m['timed_compile_counts']) and m['build_mixed']==(mode=='on'), f'Invalid runtime build in {batch}')
            require(len(m['samples'])==len(m['launch_counts']) and all(c>0 for c in m['launch_counts']), f'No launches in {batch}')
            t[mode].extend(m['samples'])
            values[mode]=load_array(batch/(mode+'.f64'),m['output_sha256'])
            for phase in PHASES:
                phases[mode][phase].extend(m[phase])
            for i,v in enumerate(m['samples']):
                samples.append([mode,batch.name,i+1,v,*[m[k][i] for k in PHASES]])
        checks[batch.name]={'cpu64_off':compare(ref_values,values['off']),'cpu64_on':compare(ref_values,values['on']),
                            'off_on':compare(values['off'],values['on']),
                            'cpu32_off':compare(cpu_values,values['off']),'cpu32_on':compare(cpu_values,values['on'])}
    stats={m:timing(s) for m,s in t.items()}
    row=read(p/'result.json')
    for m in MODES:
        require(math.isclose(stats[m]['mean_ms'],row[m+'_ms'],rel_tol=1e-12), f'{m} mean does not match archived result')
    for name, source in (('cpu_off_max_abs','cpu64_off'),('cpu_on_max_abs','cpu64_on'),('max_abs_on_off','off_on')):
        maximum=max(g[source]['max_abs'] for g in checks.values())
        require(math.isclose(row[name],maximum,rel_tol=1e-12,abs_tol=1e-14), f'Max error mismatch: {name}')
    require(all(q['pass'] for group in checks.values() for q in group.values()),'At least one correctness check failed')
    return {'timing':stats, 'speedup':ratios(stats),'correctness':checks,
            'phases':{m:{k:statistics.mean(v) for k,v in p.items()} for m,p in phases.items()}},samples

def historical():
    root=ROOT/'data/history_1016498'
    acceptance=read(root/'acceptance.json')
    dump=root/'representative_output.f64'
    digest=sha(dump)
    load_array(dump,digest)
    groups=sorted(root.glob('group_*'))
    values={m:[] for m in MODES}
    require(len(groups)==100,'Historical 100-group dataset is incomplete')
    for i,group in enumerate(groups,1):
        require(group.name==f'group_{i:03}', 'Historical group numbering changed')
        for m in MODES:
            p=load_metric(group/(m+'.json'),m)
            require(p['round']==i and len(p['samples'])==1 and p['output_sha256']==digest,f'Historical group mismatch: {group}')
            values[m].append(p['samples'][0])
    for m in MODES:
        require(math.isclose(math.fsum(values[m]),acceptance['totals_ms'][m],rel_tol=1e-12),f'Historical total mismatch: {m}')
    stats={m:timing(s) for m,s in values.items()}
    return {'timing':stats,'speedup':ratios(stats),
            'groups_cpu_gt_off_gt_on':sum(a>b>c for a,b,c in zip(*values.values()))},values

def write_csv(path, header, rows):
    with path.open('w',encoding='utf-8-sig',newline='') as stream:
        w=csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)

def check_fixed_input():
    values=(ROOT/'data/input/brain_pd.u8').read_bytes()
    require(len(values)==1024*1024 and min(values)==0 and max(values)==253, 'Fixed scalar fixture changed')
    pixels={p:(float(p),p*0.5) for p in set(values)}
    square64={p:squared_norm(v,False) for p,v in pixels.items()}
    square32={p:squared_norm(v,True) for p,v in pixels.items()}
    require(square32==square64,'FP32 rounding in the frozen scalar domain is no longer exact')
    maximum=max(square64.values())
    alpha=1/math.sqrt(maximum)
    table32={p:struct.pack('<dd',f32(v[0]*alpha),f32(v[1]*alpha)) for p,v in pixels.items()}
    table64={p:struct.pack('<dd',v[0]*alpha,v[1]*alpha) for p,v in pixels.items()}
    modeled32=hashlib.sha256(b''.join(table32[p] for p in values)).hexdigest()
    modeled64=hashlib.sha256(b''.join(table64[p] for p in values)).hexdigest()
    case=ROOT/'data/latest/raw/cases'/CASE
    same32=all(modeled32==sha(case/p) for p in ('cpu/cpu.f64','batch_01/off.f64','batch_01/on.f64'))
    same64=modeled64==sha(case/'reference/reference.f64')
    require(same32 and same64,'Fixed input mathematical model disagrees with the archived arrays')
    return {'pixels':len(values),'component_count':COUNT,'max_squared_norm':maximum,'scale':alpha,
            'model_fp32_output_sha256':modeled32,'model_fp64_output_sha256':modeled64,
            'matches_all_four_native_outputs':True}

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,required=True,help='A new directory for regenerated files')
    parser.add_argument('--raw',type=Path,default=ROOT/'data/latest/raw',help='Use an alternate native single-case result root')
    args=parser.parse_args()
    require(not args.out.exists(), f'Choose a new output directory: {args.out}')
    verified=verify_inventory()
    new,samples=current(args.raw)
    old,history=historical()
    job=read(args.raw/'submission.json')['job'] if (args.raw/'submission.json').is_file() else read(args.raw/'plan.json')['job']
    args.out.mkdir(parents=True,exist_ok=False)
    model=check_fixed_input()
    result={'job':job,'verified_evidence_files':verified,'latest':new,'historical_1016498':old,'fixed_input_model':model}
    (args.out/'summary.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n',encoding='utf-8')
    write_csv(args.out/'samples_latest.csv',['path','batch','sample','total_ms','initial_ms','update_sync_ms','download_sync_ms'],samples)
    write_csv(args.out/'samples_1016498.csv',['group','cpu_ms','off_ms','on_ms'],
              ((i,*v) for i,v in enumerate(zip(*history.values()),1)))
    for title,r in [(job,new),('1016498',old)]:
        print('JOB',title)
        for m,v in r['timing'].items(): print(f'  {m.upper():3}  n={v["n"]:3d}  mean={v["mean_ms"]:.6f} ms')
        print('  speedup:',', '.join(f'{m}={v:.4f}x' for m,v in r['speedup'].items()))
    print('PASS: full outputs, timing and package checksums. Results:',args.out.resolve())

if __name__=='__main__':
    main()
