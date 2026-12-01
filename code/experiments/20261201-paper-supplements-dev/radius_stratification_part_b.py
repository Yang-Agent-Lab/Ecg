import os
os.environ['CUDA_VISIBLE_DEVICES'] = ''
for key in ('OMP_NUM_THREADS', 'OPENBLAS_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

from pathlib import Path

base = Path('<SERVER_DATA_ROOT>')
out = base / '07_paper_supplements_dev/part_b_af_pac_radius_cases'
source = (base / '05_wuke_step1_cpu_check/partial_stratified_check.py').read_text()
old = "def main():\n rng="
new = """radii = np.load(R/'07_paper_supplements_dev/part_b_af_pac_radius_cases/radius_dev7112.npz')
assert np.array_equal(rows, radii['rows'])
z = {k: z[k] for k in z.files}
for key in ('radius_p50', 'radius_p90'):
 z[key] = radii[key]
valid = valid & np.isfinite(z['radius_p50']) & np.isfinite(z['radius_p90'])
contrasts = {k: contrasts[k] for k in ('J_local_on_euc_base', 'J_local_on_riem_base', 'H_riem_vs_euc')}
def main():
 rng="""
assert old in source
source = source.replace(old, new, 1)
source = source.replace("for metric in ('comm_p90','comm_norm_p90'):", "for metric in ('radius_p50','radius_p90'):")
source = source.replace("(O/'partial_stratified_check.json').write_text", "(R/'07_paper_supplements_dev/part_b_af_pac_radius_cases/radius_stratification_partial.json').write_text")
exec(compile(source, str(out/'radius_stratification_part_b.py'), 'exec'), {'__name__': '__main__'})
