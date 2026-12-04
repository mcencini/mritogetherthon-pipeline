#!/usr/bin/env python3
"""Compile individual diffusion EPI Pulseq files from a JSON protocol.

Run from the Pulseq repository root:
  python tools/compile_sequence.py configs/placenta_dti.json
  python tools/compile_sequence.py configs/placenta_dti.json --interactive
"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import shutil
import sys
import tempfile
import warnings

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

DEFAULT_DIRECTIONS = [[1, 1, 0], [1, -1, 0], [1, 0, 1],
                      [1, 0, -1], [0, 1, 1], [0, 1, -1]]
DEFAULT_CONFIG = {
    'geometry': {'fov_x_mm': 240, 'fov_y_mm': 120, 'nx': 128, 'ny': 64,
                 'slice_thickness_mm': 3, 'n_slices': 5, 'slice_gap_factor': 3},
    'timing': {'te_ms': 47, 'tr_s': 8, 'n_reps': 1},
    'readout': {'ramp_sampling_percent': 30, 'partial_fourier': 0.75, 'navigators': 3},
    'fat_suppression': {'enabled': False, 'method': 'none', 'field_strength_t': 1.5, 'duration_ms': 12,
                        'time_bandwidth': 2, 'flip_angle_deg': 90,
                        'chemical_shift_ppm': -3.45, 'spoiler_cycles': 4,
                        'inversion_time_ms': 243, 'spir_flip_angle_deg': 180,
                        'spair_duration_ms': 30, 'spair_beta': 200, 'spair_mu': 1.5, 'spair_adiabaticity': 4,
                        'stir_duration_ms': 6, 'stir_slice_factor': 2.0, 'stir_time_bandwidth': 8},
    'diffusion': {'b_values_s_mm2': [0, 500], 'directions': DEFAULT_DIRECTIONS},
    'output': {'directory': 'compiled_sequences', 'prefix': 'placenta_dti'},
}


def load_config(path):
    path = Path(path).expanduser().resolve()
    with path.open() as f:
        config = json.load(f)
    if not isinstance(config, dict):
        raise ValueError('Configuration must be a JSON object')
    return config, path


def _validate(config):
    allowed = set(DEFAULT_CONFIG)
    unknown = set(config) - allowed
    if unknown:
        raise ValueError(f'Unknown configuration sections: {sorted(unknown)}')
    merged = {}
    for section, defaults in DEFAULT_CONFIG.items():
        values = config.get(section, {})
        if not isinstance(values, dict):
            raise ValueError(f'{section} must be an object')
        unknown = set(values) - set(defaults)
        if unknown:
            raise ValueError(f'Unknown {section} fields: {sorted(unknown)}')
        merged[section] = {**defaults, **values}
    g, t, r, fat, diff, out = (merged[x] for x in ('geometry', 'timing', 'readout', 'fat_suppression', 'diffusion', 'output'))
    # Backward-compatible JSON: the old enabled=true meant CHESS.
    supplied_fat = config.get('fat_suppression', {})
    if not isinstance(fat['enabled'], bool):
        raise ValueError('fat_suppression.enabled must be true or false')
    if 'method' not in supplied_fat or (fat['method'] == 'none' and fat['enabled']):
        fat['method'] = 'chess' if fat['enabled'] else 'none'
    if not isinstance(fat['method'], str) or fat['method'].lower() not in ('none','chess','spir','spair','stir'):
        raise ValueError('fat_suppression.method must be none, chess, spir, spair or stir')
    fat['method'] = fat['method'].lower()
    fat['enabled'] = fat['method'] != 'none'
    if not isinstance(fat['enabled'], bool):
        raise ValueError('fat_suppression.enabled must be true or false')
    for section, names in [(g, ('fov_x_mm','fov_y_mm','slice_thickness_mm','slice_gap_factor')),
                           (t, ('tr_s',)),
                           (fat, ('field_strength_t','duration_ms','time_bandwidth','flip_angle_deg','spoiler_cycles',
                                  'inversion_time_ms','spir_flip_angle_deg','spair_duration_ms','spair_beta',
                                  'spair_mu','spair_adiabaticity','stir_duration_ms','stir_slice_factor','stir_time_bandwidth'))]:
        for name in names:
            if isinstance(section[name], bool) or not np.isfinite(section[name]) or section[name] <= 0:
                raise ValueError(f'{name} must be a positive finite number')
    te = t['te_ms']
    if isinstance(te, str):
        if te.strip().lower() != 'min':
            raise ValueError("te_ms must be a positive finite number or 'min'")
        t['te_ms'] = 'min'
    elif isinstance(te, bool) or not isinstance(te, (int, float)) or not np.isfinite(te) or te <= 0:
        raise ValueError("te_ms must be a positive finite number or 'min'")
    if not np.isfinite(fat['chemical_shift_ppm']) or fat['chemical_shift_ppm'] == 0:
        raise ValueError('fat chemical shift must be finite and nonzero')
    if fat['flip_angle_deg'] > 180 or fat['spir_flip_angle_deg'] > 180:
        raise ValueError('fat/spir flip angle must not exceed 180 degrees')
    if fat['stir_slice_factor'] < 1:
        raise ValueError('stir_slice_factor must be at least 1')
    for section, name, lower in [(g,'nx',2),(g,'ny',2),(g,'n_slices',1),(t,'n_reps',1),(r,'navigators',0)]:
        value=section[name]
        if isinstance(value,bool) or not isinstance(value,int) or value < lower:
            raise ValueError(f'{name} must be an integer >= {lower}')
    if g['nx'] % 2 or g['ny'] % 2:
        raise ValueError('nx and ny must be even for this EPI implementation')
    if not 0 <= r['ramp_sampling_percent'] < 100:
        raise ValueError('ramp_sampling_percent must be in [0, 100)')
    if not 0.5 < r['partial_fourier'] <= 1:
        raise ValueError('partial_fourier must be in (0.5, 1]')
    bvals=np.asarray(diff['b_values_s_mm2'],dtype=float)
    if bvals.ndim != 1 or len(bvals)==0 or not np.all(np.isfinite(bvals)) or np.any(bvals<0):
        raise ValueError('b_values_s_mm2 must be a nonempty list of nonnegative finite numbers')
    if len(np.unique(bvals)) != len(bvals):
        raise ValueError('b-values must be unique; use n_reps to repeat an encoding')
    directions=np.asarray(diff['directions'],dtype=float)
    if directions.ndim != 2 or directions.shape[1] != 3 or len(directions)==0 or not np.all(np.isfinite(directions)):
        raise ValueError('directions must be a nonempty array of 3D vectors')
    norms=np.linalg.norm(directions,axis=1)
    if np.any(norms < 1e-12):
        raise ValueError('Diffusion directions cannot contain zero vectors')
    directions=directions/norms[:,None]
    x,y,z=directions.T
    rank=int(np.linalg.matrix_rank(np.column_stack([x*x,y*y,z*z,2*x*y,2*x*z,2*y*z])))
    if np.any(bvals > 0) and rank < 6:
        warnings.warn(f'Diffusion design has tensor rank {rank}/6; a full DTI tensor is not identifiable.', stacklevel=2)
    if not np.any(bvals == 0):
        warnings.warn('No b=0 acquisition requested; tensor fitting usually needs a baseline.', stacklevel=2)
    if not isinstance(out['directory'],str) or not out['directory']:
        raise ValueError('output.directory must be a nonempty path')
    if not isinstance(out['prefix'],str) or not re.fullmatch(r'[A-Za-z0-9_-]+',out['prefix']):
        raise ValueError('output.prefix must contain only letters, numbers, underscores or hyphens')
    return merged,bvals,directions,rank


def compile_protocol(config, *, base_dir=None, overwrite=False):
    """Compile and validate a set of independent .seq files; return the manifest.

    Output files are generated in a private staging directory and moved only
    after every encoding passes pypulseq's timing check. No existing output is
    overwritten unless overwrite=True.
    """
    c,bvals,directions,rank=_validate(config)
    g,t,r,fat,out=(c[x] for x in ('geometry','timing','readout','fat_suppression','output'))
    outdir=Path(out['directory']).expanduser()
    if not outdir.is_absolute():
        outdir=Path(base_dir or Path.cwd())/outdir
    outdir=outdir.resolve()
    encodings=[]
    for b in bvals:
        if b==0:
            encodings.append((0.0,np.zeros(3)))
        else:
            encodings.extend((float(b),d.copy()) for d in directions)
    prefix=out['prefix']
    names=[f'{prefix}_{i:03d}_b{b:g}.seq' for i,(b,_) in enumerate(encodings)]
    extras=[f'{prefix}.bval', f'{prefix}.bvec', f'{prefix}_manifest.json']
    targets=[outdir/n for n in names+extras]
    conflicts=[str(p) for p in targets if p.exists()]
    if conflicts and not overwrite:
        raise FileExistsError('Output files already exist; use a new directory/prefix or --overwrite: '+', '.join(conflicts))
    outdir.mkdir(parents=True,exist_ok=True)
    # Avoid workshop_env restarting Python or installing packages on import.
    os.environ.setdefault('WORKSHOP_NO_VENV', '1')
    from tools.solution.tut_dw_se_epi_rs import main as build_sequence
    records=[]
    with tempfile.TemporaryDirectory(prefix='sequence_compile_') as tmp:
        tmp=Path(tmp)
        def make_sequence(b, direction, te_s, name, *, write):
            return build_sequence(
                plot=False, test_report=False, write_seq=write, seq_filename=str(tmp/name),
                fov=(g['fov_x_mm']/1000,g['fov_y_mm']/1000), n_x=g['nx'],n_y=g['ny'],
                slice_thickness=g['slice_thickness_mm']/1000,n_slices=g['n_slices'],
                slice_gap_factor=g['slice_gap_factor'],te=te_s,tr=t['tr_s'],n_reps=t['n_reps'],
                b_value=b,diff_axis=tuple(direction) if b>0 else 'x',
                ramp_sampling=r['ramp_sampling_percent'],part_fourier=r['partial_fourier'],n_nav=r['navigators'],
                fat_suppression=fat['enabled'],fat_suppression_method=fat['method'],field_strength_t=fat['field_strength_t'],
                fat_pulse_duration=fat['duration_ms']/1000,fat_time_bandwidth=fat['time_bandwidth'],
                fat_flip_angle_deg=fat['flip_angle_deg'],fat_chemical_shift_ppm=fat['chemical_shift_ppm'],
                fat_spoiler_cycles=fat['spoiler_cycles'],fat_inversion_time=fat['inversion_time_ms']/1000,
                spir_flip_angle_deg=fat['spir_flip_angle_deg'],spair_pulse_duration=fat['spair_duration_ms']/1000,
                spair_beta=fat['spair_beta'],spair_mu=fat['spair_mu'],spair_adiabaticity=fat['spair_adiabaticity'],
                stir_pulse_duration=fat['stir_duration_ms']/1000,stir_slice_factor=fat['stir_slice_factor'],
                stir_time_bandwidth=fat['stir_time_bandwidth'])
        # One shared TE prevents the signal changes across b-values from also
        # including different T2 weighting. Determine the minimum for each
        # encoding first, then use the maximum for the whole protocol.
        if t['te_ms'] == 'min':
            minimum_tes = [float(make_sequence(b, d, 'min', name, write=False).definitions['TE'])
                           for (b, d), name in zip(encodings, names)]
            common_te = max(minimum_tes)
        else:
            common_te = t['te_ms'] / 1000
        for i,((b,direction),name) in enumerate(zip(encodings,names)):
            seq=make_sequence(b, direction, common_te, name, write=True)
            ok,errors=seq.check_timing()
            if not ok:
                raise ValueError(f'Timing check failed for {name}: {errors}')
            records.append({'index':i,'file':name,'b_s_mm2':b,'direction_logical_xyz':direction.tolist(),
                            'repetitions':t['n_reps'], 'te_ms':float(seq.definitions['TE'])*1000})
        np.savetxt(tmp/extras[0],np.array([b for b,_ in encodings])[None,:],fmt='%.9g')
        np.savetxt(tmp/extras[1],np.stack([v for _,v in encodings]).T,fmt='%.9g')
        manifest={'config':c,'tensor_design_rank':rank,'sequence_count':len(records),'encodings':records,
                  'coordinate_system':'logical x=readout, y=phase-encode, z=slice; not transformed to patient coordinates',
                  'b_value_note':'Nominal diffusion-pair b-value; does not include imaging-gradient cross terms.',
                  'format_note':'One .seq per encoding; bval/bvec are an ordered manifest, not a concatenated acquisition.',
                  'common_te_ms':common_te*1000,
                  'fat_note':'Fat preparations are research prototypes; suppression and scanner safety are not validated.'}
        (tmp/extras[2]).write_text(json.dumps(manifest,indent=2)+'\n')
        # Recheck immediately before moving any files to reduce accidental replacement.
        if not overwrite and any(p.exists() for p in targets):
            raise FileExistsError('An output appeared while compiling; no staged files were moved.')
        for filename in names+extras:
            shutil.move(str(tmp/filename),str(outdir/filename))
    return {'output_directory':str(outdir),'manifest':str(outdir/extras[2]),'encodings':records,'tensor_design_rank':rank}


def _prompt(label, value, convert):
    response=input(f'{label} [{value}]: ').strip()
    return convert(response) if response else value


def parse_te(value):
    """Parse a numeric TE in ms or the automatic minimum-TE setting."""
    value = str(value).strip()
    return 'min' if value.lower() == 'min' else float(value)


def interactive_edit(config):
    """Optional terminal interface; notebook users can instead use the widget UI."""
    c,_,_,_=_validate(config)
    t,f,d,o=c['timing'],c['fat_suppression'],c['diffusion'],c['output']
    t['te_ms']=_prompt('TE (ms or min)',t['te_ms'],parse_te)
    t['tr_s']=_prompt('TR (s)',t['tr_s'],float)
    f['method']=_prompt('Fat preparation (none/chess/spir/spair/stir)',f['method'],str).lower()
    f['enabled']=f['method']!='none'
    f['inversion_time_ms']=_prompt('Inversion time for SPIR/SPAIR/STIR (ms)',f['inversion_time_ms'],float)
    f['field_strength_t']=_prompt('Field strength (T)',f['field_strength_t'],float)
    d['b_values_s_mm2']=_prompt('b-values (comma separated)',d['b_values_s_mm2'],lambda x:[float(v) for v in x.split(',')])
    o['directory']=_prompt('Output directory',o['directory'],str)
    return c


def main(argv=None):
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('config',type=Path,help='Path to a JSON sequence configuration')
    parser.add_argument('--interactive',action='store_true',help='Edit common settings in the terminal')
    parser.add_argument('--overwrite',action='store_true',help='Replace existing files generated with this prefix')
    args=parser.parse_args(argv)
    config,path=load_config(args.config)
    if args.interactive:
        config=interactive_edit(config)
    result=compile_protocol(config,base_dir=path.parent,overwrite=args.overwrite)
    print(f"Compiled {len(result['encodings'])} sequences to {result['output_directory']}")
    print(f"Tensor design rank: {result['tensor_design_rank']}/6; manifest: {result['manifest']}")
    return result


if __name__=='__main__':
    main()
