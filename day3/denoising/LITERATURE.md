# Classical denoising: what the literature says, and what we took from it

Targeted review (Europe PMC, title/abstract, 2 Dec 2026). Abstracts of every paper below were read; full texts were
not. AI-assisted (Claude), not yet checked by a person.

| Paper | Finding | What we use it for |
|---|---|---|
| Veraart et al. 2016, *NeuroImage* 142, doi:10.1016/j.neuroimage.2016.08.016 | MP-PCA: PCA of patch × volume matrices; components below the Marchenko-Pastur edge are noise and are removed. Better precision without losing accuracy or resolution. | Main method (DIPY `mppca`) |
| Veraart et al. 2016, *MRM* 76, doi:10.1002/mrm.26059 | The same eigenvalue spectrum gives a local noise map (σ) to about 1 %. | σ from the data |
| Henriques et al. 2023, *Imaging Neuroscience*, doi:10.1162/imag_a_00049 | MP-PCA fails with spatially correlated noise (partial Fourier, magnitude data), "almost to the point of returning the original images". Fix: threshold with an a-priori σ (GPCA / TPCA). | Our fallback, DIPY `genpca(sigma=…)`; it was needed on Hannover |
| Olesen et al. 2023, *MRM* 89, doi:10.1002/mrm.29478 | MP-PCA rank estimation is unstable for small patches; tensor MP-PCA helps. | Use 3D patches (125 voxels > 102 volumes) |
| Gudbjartsson & Patz 1995, *MRM* 34, doi:10.1002/mrm.1910340618 | Magnitude images are Rician; below SNR ≈ 2 the signal is biased upwards (noise floor). | Why bias correction is needed |
| Koay & Basser 2006, *J Magn Reson* 179, doi:10.1016/j.jmr.2006.01.016 | Exact correction from the Rician moments (fixed point in SNR). | Our correction inverts the Rician first moment with σ known |
| Manzano Patron et al. 2024, *Imaging Neuroscience*, doi:10.1162/imag_a_00060 | What a denoiser should do: less noise variance, less noise-floor bias, keep resolution, match a gold standard, improve downstream parameters. | Our evaluation criteria |
| Cieslak et al. 2024, *Hum Brain Mapp*, doi:10.1002/hbm.26570 | MP-PCA before motion correction improved Eddy's accuracy. | Denoise before registration (to agree with Josh) |
| Reischauer & Gutzeit 2017, *PLoS One*, doi:10.1371/journal.pone.0175106 | Denoising (incl. local PCA) substantially improved accuracy and precision of IVIM parameters. | Evidence for IVIM |
| Fernandes et al. 2023, *NeuroImage*, doi:10.1016/j.neuroimage.2023.120118; Mosso et al. 2022, *NeuroImage*, doi:10.1016/j.neuroimage.2022.119634 | Large windows can spread signal; MP-PCA can correlate noise across b-values. | Keep patches small; check residual maps |
| St-Jean et al. 2020, *Med Image Anal*, doi:10.1016/j.media.2020.101758 | Multi-coil magnitude data are non-central χ, not Rician. | Limitation: our correction assumes Rician |
| Kuczera et al. 2021 (OBSIDIAN), *MRM*, doi:10.1002/mrm.28773; Moeller et al. 2021 (NORDIC), *NeuroImage*, doi:10.1016/j.neuroimage.2020.117539; Cordero-Grande et al. 2019, *NeuroImage*, doi:10.1016/j.neuroimage.2019.06.039 | Model-based bias correction; denoising complex data removes the noise floor. | Possible next steps (need complex data) |

No MP-PCA study on the placenta was found; the closest are kidney (Sigmund et al. 2023, *JMRI*) and prostate
(Lemberskiy et al. 2023, *Invest Radiol*: noise floor down 5.8×).
