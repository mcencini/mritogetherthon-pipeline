"""Jupyter widget interface for the JSON-driven Pulseq protocol compiler."""
from __future__ import annotations
import copy
import json
from pathlib import Path


def show_compiler(config_path='configs/placenta_dti.json'):
    """Display controls; compilation occurs only when the user clicks the button."""
    import ipywidgets as w
    from IPython.display import display, clear_output
    from tools.compile_sequence import DEFAULT_CONFIG, load_config, compile_protocol, _validate, parse_te

    path=Path(config_path).expanduser().resolve()
    initial=load_config(path)[0] if path.exists() else copy.deepcopy(DEFAULT_CONFIG)
    # Supply defaults for any omitted sections or keys.
    config=_validate(initial)[0]
    g,t,r,f,d,o=(config[x] for x in ('geometry','timing','readout','fat_suppression','diffusion','output'))
    style={'description_width':'145px'}
    te=w.Text(value=str(t['te_ms']),description='TE (ms or min)',style=style)
    tr=w.FloatText(value=t['tr_s'],description='TR (s)',style=style)
    reps=w.IntText(value=t['n_reps'],description='Repetitions',style=style)
    nx=w.IntText(value=g['nx'],description='Nx',style=style); ny=w.IntText(value=g['ny'],description='Ny',style=style)
    fx=w.FloatText(value=g['fov_x_mm'],description='FOV x (mm)',style=style)
    fy=w.FloatText(value=g['fov_y_mm'],description='FOV y (mm)',style=style)
    sl=w.IntText(value=g['n_slices'],description='Number of slices',style=style)
    th=w.FloatText(value=g['slice_thickness_mm'],description='Slice thickness (mm)',style=style)
    gap=w.FloatText(value=g['slice_gap_factor'],description='Slice gap factor',style=style)
    pf=w.FloatText(value=r['partial_fourier'],description='Partial Fourier',style=style)
    ramp=w.FloatText(value=r['ramp_sampling_percent'],description='Ramp sampling (%)',style=style)
    nav=w.IntText(value=r['navigators'],description='Navigators',style=style)
    fat=w.Dropdown(options=[('None','none'),('CHESS','chess'),('SPIR','spir'),('SPAIR','spair'),('STIR','stir')],
                   value=f['method'],description='Fat preparation',style=style)
    field=w.FloatText(value=f['field_strength_t'],description='Field strength (T)',style=style)
    duration=w.FloatText(value=f['duration_ms'],description='CHESS/SPIR RF (ms)',style=style)
    inversion=w.FloatText(value=f['inversion_time_ms'],description='Inversion TI (ms)',style=style)
    spair_duration=w.FloatText(value=f['spair_duration_ms'],description='SPAIR RF (ms)',style=style)
    stir_duration=w.FloatText(value=f['stir_duration_ms'],description='STIR RF (ms)',style=style)
    stir_factor=w.FloatText(value=f['stir_slice_factor'],description='STIR slice factor',style=style)
    stir_tbw=w.FloatText(value=f['stir_time_bandwidth'],description='STIR time-bandwidth',style=style)
    spir_flip=w.FloatText(value=f['spir_flip_angle_deg'],description='SPIR flip (deg)',style=style)
    spair_beta=w.FloatText(value=f['spair_beta'],description='SPAIR beta (1/s)',style=style)
    spair_mu=w.FloatText(value=f['spair_mu'],description='SPAIR mu',style=style)
    spair_ad=w.FloatText(value=f['spair_adiabaticity'],description='SPAIR adiabaticity',style=style)
    tbw=w.FloatText(value=f['time_bandwidth'],description='Fat time-bandwidth',style=style)
    bvalues=w.Text(value=', '.join(map(str,d['b_values_s_mm2'])),description='b-values (s/mm²)',style=style,layout=w.Layout(width='95%'))
    dirs=w.Textarea(value=json.dumps(d['directions']),description='Directions [x,y,z]',style=style,layout=w.Layout(width='95%',height='90px'))
    directory=w.Text(value=o['directory'],description='Output directory',style=style,layout=w.Layout(width='95%'))
    prefix=w.Text(value=o['prefix'],description='Output prefix',style=style)
    overwrite=w.Checkbox(value=False,description='Overwrite matching files',indent=False)
    compile_button=w.Button(description='Compile sequences',button_style='primary',icon='play')
    save_button=w.Button(description='Save configuration',icon='save')
    message=w.Output()

    def values():
        result=copy.deepcopy(config)
        result['geometry'].update(fov_x_mm=fx.value,fov_y_mm=fy.value,nx=nx.value,ny=ny.value,
                                  slice_thickness_mm=th.value,n_slices=sl.value,slice_gap_factor=gap.value)
        result['timing'].update(te_ms=parse_te(te.value),tr_s=tr.value,n_reps=reps.value)
        result['readout'].update(ramp_sampling_percent=ramp.value,partial_fourier=pf.value,navigators=nav.value)
        result['fat_suppression'].update(enabled=fat.value!='none',method=fat.value,field_strength_t=field.value,
            duration_ms=duration.value,time_bandwidth=tbw.value,inversion_time_ms=inversion.value,
            spair_duration_ms=spair_duration.value,spair_beta=spair_beta.value,spair_mu=spair_mu.value,
            spair_adiabaticity=spair_ad.value,spir_flip_angle_deg=spir_flip.value,
            stir_duration_ms=stir_duration.value,stir_slice_factor=stir_factor.value,stir_time_bandwidth=stir_tbw.value)
        result['diffusion'].update(b_values_s_mm2=[float(x.strip()) for x in bvalues.value.split(',') if x.strip()],directions=json.loads(dirs.value))
        result['output'].update(directory=directory.value,prefix=prefix.value)
        return result

    def compile_clicked(_):
        with message:
            clear_output(wait=True)
            try:
                result=compile_protocol(values(),base_dir=path.parent,overwrite=overwrite.value)
                print('Output:',result['output_directory'])
                print('Manifest:',result['manifest'])
                print('Sequences:',len(result['encodings']),'| tensor design rank:',result['tensor_design_rank'],'/ 6')
            except Exception as exc:
                print(f'Compilation failed: {type(exc).__name__}: {exc}')

    def save_clicked(_):
        with message:
            clear_output(wait=True)
            try:
                # Validate before writing a user-selected configuration file.
                from tools.compile_sequence import _validate
                result=values(); _validate(result)
                path.parent.mkdir(parents=True,exist_ok=True)
                path.write_text(json.dumps(result,indent=2)+'\n')
                print('Configuration saved:',path)
            except Exception as exc:
                print(f'Could not save configuration: {type(exc).__name__}: {exc}')

    compile_button.on_click(compile_clicked); save_button.on_click(save_clicked)
    display(w.VBox([
        w.HTML(f'<b>Pulseq compiler configuration:</b> {path}'),
        w.HBox([w.VBox([te,tr,reps,pf,ramp,nav]),w.VBox([fx,fy,nx,ny,sl,th,gap])]),
        w.HBox([w.VBox([fat,field,inversion,duration,tbw,spir_flip,spair_duration,spair_beta,spair_mu,spair_ad,stir_duration,stir_factor,stir_tbw]),w.VBox([bvalues,dirs])]),
        directory,prefix,overwrite,w.HBox([compile_button,save_button]),message,
    ]))
