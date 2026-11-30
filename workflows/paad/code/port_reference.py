"""Export explicitly reviewed pure definitions; never import a historical runner."""
from pathlib import Path
import argparse, ast, hashlib, json

COMMON = '''from __future__ import annotations
from pathlib import Path
from typing import Any, Mapping, Sequence
from dataclasses import dataclass
from collections import Counter, defaultdict, OrderedDict
from functools import lru_cache
import itertools, math, json, hashlib, os, time
import numpy as np
import pandas as pd
'''

def export(bundle, destination):
    source = bundle / 'reference_code'
    destination.mkdir(parents=True, exist_ok=True)
    records = []
    specs = [
        ('encoder_primitives.py', 'route_src/contextmotifsurv_v16/v16_1_single_patch/engineering.py',
         ['ReadBox','physical_read_box','grid_shape','QcMetrics','tissue_mask','_laplacian',
          'measure_image_qc','core_qc_reasons','pack_support','unpack_support','normalize_core',
          'exact_distinct_rows','canonical_sample_indices','nearest_centers','all_member_descriptors',
          'slide_header','_read_box_rgb','build_uni2','_image_transform','infer_rgb_batch'],
         'DIMENSION=1536\nDESCRIPTOR_DIMENSION=3072\nTARGET_PX=224\nCORE_UM=112.0\nTARGET_MPP=0.5\nQC_METRIC_NAMES=("tissue_fraction","focus_laplacian_variance","brightness_dynamic_range_p95_p05","dark_fraction","extreme_chroma_fraction")\n'),
        ('global_primitives.py','route_src/contextmotifsurv_v16/v16_3/global_validation.py',
         ['scaler_and_within_residual','project'], ''),
        ('svd_primitives.py','route_src/contextmotifsurv_v16/v16_2/pipeline.py',
         ['_canonicalize_svd_rows'], ''),
        ('motif_primitives.py','external_crossed/original_numeric.py',
         ['canonical_lookup','decode_type','iter_numeric_window','_window_locus_components'],
         'from scipy.sparse import coo_matrix\nfrom scipy.sparse.csgraph import connected_components\nVIEWS=["C","P","U"]\n'),
        ('geometry_primitives.py','external_crossed/original_geometry_functions.py',
         ['rectangles_by_region','contact_segments','rect_witness'], ''),
        ('nearest_primitives.py','external_crossed/exact_geometry.py',
         ['nearest_minimum','_nearest_complete_families'],
         'import shapely\nfrom shapely.strtree import STRtree\nfrom .geometry_primitives import rect_witness\n'),
        ('decoder_primitives.py','identification_efficiency/recover_only.py',['recover'], ''),
        ('cox_primitives.py','training_core/methods.py',['CoxObjective','RidgeCox','standardizer'],
         'from scipy.optimize import minimize\nfrom scipy.special import logsumexp\n'),
        ('baseline_primitives.py','training_core/stable_baseline.py',['LogBreslow'],
         'from sksurv.functions import StepFunction\n'),
    ]
    for output, relative, names, prefix in specs:
        path=source/relative; raw=path.read_text(); tree=ast.parse(raw)
        nodes={n.name:n for n in tree.body if isinstance(n,(ast.FunctionDef,ast.ClassDef))}
        parts=[]
        for name in names:
            n=nodes[name]; start=min([n.lineno]+[d.lineno for d in n.decorator_list])-1
            segment='\n'.join(raw.splitlines()[start:n.end_lineno])+'\n'
            parts.append(segment)
            records.append(dict(output=output,name=name,source='reference_code/'+relative,
                source_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                first_line=start+1,last_line=n.end_lineno,
                definition_sha256=hashlib.sha256(segment.encode()).hexdigest(),modification='none'))
        (destination/output).write_text(COMMON+prefix+'\n\n'.join(parts))
    (destination/'__init__.py').write_text('"""Reviewed algorithm definitions with no historical execution side effects."""\n')
    (destination/'PROVENANCE.json').write_text(json.dumps(records,indent=2)+'\n')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('bundle',type=Path);p.add_argument('destination',type=Path)
    a=p.parse_args();export(a.bundle,a.destination)
