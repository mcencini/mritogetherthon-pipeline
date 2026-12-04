"""Plot actual exported RF envelopes and KomaMRI pre-excitation frequency responses."""
from pathlib import Path
import os
import numpy as np
import pypulseq as pp
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

OUT=Path(os.environ.get('FAT_COMPARE_DIR','/tmp/fat_methods_study'))
METHODS=('chess','spir','spair','stir')
fig,axes=plt.subplots(2,4,figsize=(17,6.6),constrained_layout=True)
gamma=42.576e6
for col,method in enumerate(METHODS):
    seq=pp.Sequence();seq.read(str(OUT/'sequences'/f'{method}_000_b0.seq'))
    pulses=[]
    for idx in seq.block_events:
        block=seq.get_block(idx)
        if block.rf is not None and block.rf.use in ('saturation','inversion'):
            pulses.append(block.rf)
    if len(pulses)!=1:raise ValueError(f'Expected one {method} prep RF pulse')
    rf=pulses[0];t=np.asarray(rf.t);wave=np.asarray(rf.signal)
    tms=(t-t[0])*1000
    real=wave.real/gamma*1e6
    env=np.abs(wave)/gamma*1e6
    axes[0,col].plot(tms,real,color='#205c8b',lw=0.8,label='real baseband B1')
    axes[0,col].plot(tms,env,color='#f08b2f',ls='--',lw=1,label='|B1| envelope')
    axes[0,col].set_title(f'{method.upper()} | RF {rf.shape_dur*1000:g} ms')
    axes[0,col].set_xlabel('Time within RF pulse (ms)')
    axes[0,col].set_ylabel('B1 (µT)');axes[0,col].grid(alpha=.2)
    # For the chirped pulse, the complex-envelope phase carries frequency
    # modulation. For sinc RF, sign changes are not a swept frequency.
    if method=='spair':
        freq=rf.freq_offset+np.gradient(np.unwrap(np.angle(wave)),t)/(2*np.pi)
        freq=np.where(env>env.max()*0.03,freq,np.nan)
        axes[1,col].plot(tms,freq,color='#9b2c4d',lw=1)
        axes[1,col].set_title('Adiabatic frequency sweep')
    else:
        axes[1,col].axhline(rf.freq_offset,color='#9b2c4d')
        axes[1,col].set_title('Carrier offset (no frequency sweep)')
    axes[1,col].axhline(0,color='tab:blue',ls=':',alpha=.6)
    axes[1,col].axhline(-220.3308,color='tab:orange',ls=':',alpha=.7)
    axes[1,col].set(xlabel='Time within RF pulse (ms)',ylabel='Offset from water (Hz)', xlim=(float(tms[0]),float(tms[-1])))
    axes[1,col].grid(alpha=.2)
axes[0,0].legend(loc='upper right',fontsize=8)
fig.suptitle('Preparation RF pulses: actual exported waveform (single-slice, 1.5 T)')
fig.savefig(OUT/'fat_methods_rf_profiles.png',dpi=170)

v=np.loadtxt(OUT/'spectral_response.tsv')
if v.shape[1]!=9:raise ValueError(f'Expected frequency plus eight response columns, got {v.shape}')
freq=v[:,0]
fig,axes=plt.subplots(2,2,figsize=(12,8),constrained_layout=True,sharex=True,sharey=True)
for i,(ax,method) in enumerate(zip(axes.flat,METHODS)):
    fat_t1=v[:,1+2*i];water_t1=v[:,2+2*i]
    ax.plot(freq,fat_t1,color='tab:orange',label='T1 = 350 ms (fat-like)')
    ax.plot(freq,water_t1,color='tab:blue',ls='--',label='T1 = 1510 ms (water-like)')
    ax.axvline(-220.3308,color='tab:orange',ls=':',alpha=.8)
    ax.axvline(0,color='tab:blue',ls=':',alpha=.8)
    ax.axhline(0,color='black',lw=.7)
    ax.set_title(method.upper());ax.set_xlabel('Spin frequency relative to water (Hz)')
    ax.set_ylabel('Longitudinal magnetization Mz / M0');ax.grid(alpha=.2)
    ax.set_ylim(-1.1,1.15)
axes.flat[0].legend(loc='lower right',fontsize=8)
fig.suptitle('Idealized pre-excitation frequency response at z = 0; 1.5 T, TI = 243 ms')
fig.savefig(OUT/'fat_methods_spectral_response.png',dpi=170)
print('Saved RF waveform and frequency-response figures to',OUT)
