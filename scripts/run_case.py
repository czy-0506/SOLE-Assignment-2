"""Repeat only the VectorRescaleIntensityImageFilter case via the existing native runner."""
import argparse
import importlib.util
import json
import os
from pathlib import Path
import platform
import socket
import sys

sys.dont_write_bytecode = True
NAME = 'VectorRescaleIntensityImageFilter'

def load_driver(path):
    spec = importlib.util.spec_from_file_location('l8_once584', path)
    mod = importlib.util.module_from_spec(spec)
    sys.path.insert(0, str(path.parent))
    spec.loader.exec_module(mod)
    return mod

def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--once-dir', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--samples', type=int, default=30)
    parser.add_argument('--warmups', type=int, default=5)
    args = parser.parse_args()
    if not 3 <= args.samples <= 99 or args.samples % 3 or args.warmups < 1:
        parser.error('samples must be a multiple of 3 in 3..99 and warmups must be positive')
    if not os.getenv('SLURM_JOB_ID'):
        parser.error('run inside a Slurm allocation with one DCU and at least eight CPUs')
    once_dir = args.once_dir.resolve(strict=True)
    driver = once_dir / 'once584.py'
    once = load_driver(driver)
    config = once.load_config(once_dir/'sampling_config.json')
    root = Path(config['original_framework']).resolve()
    result = args.output.resolve()
    # Source, build and historical results are inputs. All outputs go to a new sibling tree.
    if result.is_relative_to(root.parent) or result.is_relative_to(once_dir):
        parser.error('write results outside the original yyb tree')
    result.mkdir(parents=True, exist_ok=False)
    once.environment()
    binding_path = Path(os.getenv('DCU_BINDING_FILE', str(once_dir/'installation.json')))
    install = once.installation(once_dir) if hasattr(once, 'installation') else once.read(binding_path)
    once.verify_binding(install['read_only_binding'])
    cases, context = once.prepare_runtime(root, config)
    case, = (x for x in cases if x['function'] == NAME)
    if once.skip_reason(case, context):
        raise RuntimeError('The current binding does not admit the target case')
    if NAME not in context['approved'] or NAME not in context['cpus']:
        raise RuntimeError('Missing approved CPU reference')
    p = once.pipeline(root)
    from mixed_benefit_device_preflight import probe
    from persistent_round_worker import identity
    if probe():
        raise RuntimeError('DCU runtime preflight failed')
    ident = identity()
    os.environ['V7_DEVICE_PCI_BUS_ID'] = ident['device_pci_bus_id']
    build = once.read(root/'build_verified.json')
    p.timing_policy = lambda case, mode: (args.warmups, args.samples)
    plan = {
        'job':os.environ['SLURM_JOB_ID'], 'utc':once.utc(), 'host':socket.gethostname(),
        'platform':platform.platform(), 'python':sys.version, 'identity':ident, 'case':case,
        'policy':{'gpu_samples':args.samples,'cpu_samples':args.samples,'warmups_per_native_process':args.warmups},
        'native_fingerprint':build['source_fingerprint'], 'driver_sha256':once.sha(driver),
        'installation_sha256':once.sha(binding_path),
        'cpu_control':'4 ITK threads; GPU paired native OFF/ON with alternating initial order',
    }
    once.write(result/'plan.json', plan)
    scratch = result/'scratch'
    scratch.mkdir()
    row = once.execute_case(p,case,plan['policy'],result,scratch,context)
    if row['status'] != 'MEASURED' or not row['mixed_effective']:
        raise RuntimeError('Native evidence incomplete: '+json.dumps(row,ensure_ascii=False))
    once.verify_binding(install['read_only_binding'])
    once.write(result/'completion.json',{'status':'PASS','result':row,'finished_utc':once.utc()})
    print('L8_DONE', json.dumps(row,ensure_ascii=False),flush=True)

if __name__=='__main__':
    main()
