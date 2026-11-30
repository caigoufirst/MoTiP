"""Verify delivery coverage and immutable scientific inputs; seal diagnosis only."""
from diagnose import *
import re
from PIL import Image

def main():
    receipt = jread(OUT/'report_receipt.json')
    verification = jread(OUT/'verification.json')
    registered = jread(OUT/'run_registration.json')
    identities = jread(OUT/'input_identity_manifest.json')
    assert receipt['status'] == 'rendered' and verification['status'] == 'passed'
    assert receipt['code_sha256'] == sha(CODE/'make_report.py')
    assert registered['code_sha256'] == verification['code_sha256'] == sha(CODE/'diagnose.py')
    for path, original in identities.items():
        assert identity(path) == original, path
    for path, expected in registered['input_sha256'].items():
        assert sha(path) == expected, path
    report = OUT/'DIAGNOSIS_REPORT.md'
    assert sha(report) == receipt['report_sha256']
    body = report.read_text()
    reg = tsv(ROOT/'protocol/v16_pure_tissue_ecology_20261008.models.tsv')
    expected = reg[reg.role == 'new_procedure'].model_id.tolist()
    final_table = body.split('**全部 84 个新流程，保留负结果。**')[-1]
    names = [line.split('|')[1].strip() for line in final_table.splitlines()
             if line.startswith('| T_PTE_') or line.startswith('| CT_PTE_')]
    assert names == expected and len(set(names)) == 84
    links = re.findall(r'\]\((/[^)]+)\)', body)
    assert all(Path(link).is_file() for link in links)
    a = pd.read_csv(OUT/'all_procedure_summary.tsv', sep='\t')
    assert len(a) == 168 and set(a.model) == set(expected)
    assert not a.stable_gain.any() and (a.paired_CI_low <= 0).all()
    groups = pd.read_csv(OUT/'patient_coverage_groups.tsv', sep='\t')
    assert len(groups) == 345 and groups.patient_id.nunique() == 345
    for column in ['D_area_mm2_quartile', 'windows_quartile', 'coverage_q50_quartile']:
        assert groups[column].value_counts().to_dict() == {1:87, 2:86, 3:86, 4:86}
    figures = ['inner_outer_transfer', 'block_backbone_correlation', 'joint_coverage_contributions',
               'joint_source_contributions', 'joint_fusion_coefficients']
    for name in figures:
        with Image.open(OUT/(name+'.png')) as img:
            assert min(img.size) > 600
            img.verify()
        assert (OUT/(name+'.pdf')).read_bytes().startswith(b'%PDF-')
        assert '<svg' in (OUT/(name+'.svg')).read_text()[:1000]
    assert ctypes.CDLL(None).prctl(42, 0, 0, 0, 0) == 1
    assert os.sched_getaffinity(0) == {32}
    assert all(t['num_threads'] == 1 for t in threadpool_info())
    assert not FIT_CALLS
    outputs = {}
    for p in sorted(OUT.iterdir()):
        if p.is_file() and p.name not in ['delivery_manifest.json', 'COMPLETE.json']:
            outputs[p.name] = dict(bytes=p.stat().st_size, sha256=sha(p))
    write(OUT/'delivery_manifest.json', dict(
        status='complete', utc=datetime.now(timezone.utc).isoformat(), artifacts=outputs,
        diagnostic_sources={str(p):sha(p) for p in sorted(CODE.glob('*.py'))},
        protocol_sha256=sha(ROOT/'protocol/diagnosis_20261009.md'),
        scientific_inputs_unchanged=len(identities), all_report_links_valid=len(links),
        models_in_full_report=len(names), figures_verified=figures,
        visual_review='five figures reviewed; colorbar spacing corrected before final delivery',
        code_fits_prohibited=True, new_fits=0, PT4_started=False,
        final_affinity=[32], library_threads=1, THP_disabled=True))
    write(OUT/'COMPLETE.json', dict(status='complete', diagnosis_complete=True,
        report=str(ROOT/'results/diagnosis_20261009/DIAGNOSIS_REPORT.md'),
        recommendation='retain_original_backbones_and_historical_peaks; no_expanded_search; no_direct_full_PT4_for_Cindex_optimization',
        new_models=0, new_fits=0, PT4_started=False,
        original_results_unchanged=True, all_negative_results_retained=True,
        manifest_sha256=sha(OUT/'delivery_manifest.json')))
    stamp('DELIVERY_VERIFIED', scientific_inputs_unchanged=len(identities), procedures=len(names),
          figures=len(figures), bytes=sum(v['bytes'] for v in outputs.values()), PT4_started=False)

if __name__ == '__main__':
    main()
