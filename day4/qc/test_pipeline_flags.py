"""Test pipeline_flags.py: quiet on a clean run, each flag fires on a deliberately broken one (task 11 done-check).

Needs a clean organiser-style run in ~/data/team05_run_merge and the Day 3 breathing output in
~/data/p5b/breathing_new (from the problem 5 tests). Builds 10 cases in /tmp/qc_cases and prints PASS/FAIL for each.
REPO below is the checkout to test.
"""
import json, os, shutil, subprocess, sys
import nibabel as nib, numpy as np

REPO, D, T = "/tmp/mchk", os.path.expanduser("~/data"), "/tmp/qc_cases"
QC = [sys.executable, f"{REPO}/day4/qc/pipeline_flags.py", "--run"]
shutil.rmtree(T, ignore_errors=True)
clean = f"{D}/team05_run_merge"


def make(name, post_from=clean + "/post", labels=True):
    r = f"{T}/{name}"
    shutil.copytree(post_from, f"{r}/post")
    if labels:
        shutil.copy(f"{clean}/labels.nii.gz", r)
    return r


def analyze(r, mask=None):
    cmd = [sys.executable, f"{REPO}/day4/analysis/analyze.py", "--in", f"{r}/post", "--out", f"{r}/analysis"]
    if os.path.exists(f"{r}/labels.nii.gz"):
        cmd += ["--labels", f"{r}/labels.nii.gz"]
    if mask:
        cmd += ["--mask", mask]
    subprocess.run(cmd, check=True, capture_output=True)


def qc(r):
    subprocess.run(QC + [r], check=True, capture_output=True)
    return json.load(open(f"{r}/analysis/qc.json"))


def edit_dwi(r, fn):
    img = nib.load(f"{r}/post/dwi.nii.gz")
    d, b = np.asarray(img.dataobj, float), np.loadtxt(f"{r}/post/bvals").ravel()
    d, b = fn(d, b)
    nib.save(nib.Nifti1Image(d.astype(np.float32), img.affine), f"{r}/post/dwi.nii.gz")
    np.savetxt(f"{r}/post/bvals", b[None], fmt="%g")
    bv = np.loadtxt(f"{r}/post/bvecs").reshape(3, -1)
    if bv.shape[1] != b.size:
        bv = np.concatenate([bv, np.zeros((3, b.size - bv.shape[1]))], 1)
    np.savetxt(f"{r}/post/bvecs", bv, fmt="%g")


def add_b0s(scales):
    def fn(d, b):
        v0 = d[..., [0]]
        return np.concatenate([d] + [v0 * s for s in scales], -1), np.concatenate([b, np.zeros(len(scales))])
    return fn


cases = {}

r = make("clean"); analyze(r); cases["clean"] = (r, set())

r = make("breathing", f"{D}/p5b/breathing_new", labels=False); analyze(r); cases["breathing (real motion, 34 mm)"] = (r, {"motion"})

r = make("many_rejected"); analyze(r)
z = dict(np.load(f"{r}/post/transforms.npz")); z["rejected"] = np.arange(12)
np.savez(f"{r}/post/transforms.npz", **z); cases["12 of 52 rejected"] = (r, {"rejected"})

r = make("tiny_mask"); m = np.zeros((64, 64, 1), np.uint8); m[30:32, 30:32] = 1
nib.save(nib.Nifti1Image(m, nib.load(f"{clean}/post/dwi.nii.gz").affine), f"{T}/tiny_mask.nii.gz")
analyze(r, f"{T}/tiny_mask.nii.gz"); cases["4-voxel mask"] = (r, {"mask_size"})

r = make("low_snr")
edit_dwi(r, lambda d, b: (np.abs(d + np.random.default_rng(1).normal(0, 6 * d[..., 0].max() / 25, d.shape)), b))
analyze(r); cases["noise x6 (SNR ~4)"] = (r, {"snr", "fit_coverage", "static_bias"})  # cascade: fits fail, Rician floor biases S(b)/S(0)

r = make("b0_consistent"); edit_dwi(r, add_b0s([1.0, 1.0, 1.0])); analyze(r)
cases["4 identical b0"] = (r, set())
r = make("b0_drift"); edit_dwi(r, add_b0s([1.0, 1.03, 1.0])); analyze(r)
cases["4 b0, one +3 %"] = (r, {"b0_consistency"})

r = make("static_bias")
edit_dwi(r, lambda d, b: (np.concatenate([d[..., :-1], d[..., -1:] * 1.10], -1), b)); analyze(r)
cases["+10 % on one b>0 volume"] = (r, {"static_bias"})

r = make("no_labels", labels=False); analyze(r); cases["no labels (real data)"] = (r, set())

r = make("no_transforms"); analyze(r); os.remove(f"{r}/post/transforms.npz")
cases["transforms.npz missing"] = (r, {"motion", "rejected"})

ok = True
for name, (r, want) in cases.items():
    q = qc(r)
    got = set(q["flagged"])
    good = got == want
    ok &= good
    extra = "" if name != "no labels (real data)" else f"  static_bias={q['checks']['static_bias']['status']}"
    print(f"{'PASS' if good else 'FAIL'}  {name:28s} expected {sorted(want)!s:28s} got {sorted(got)}{extra}")
print("ALL PASS" if ok else "SOME FAILED")
