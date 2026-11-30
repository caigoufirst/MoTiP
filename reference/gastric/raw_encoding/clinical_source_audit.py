"""Literal source completeness and Sheet2 version/ID coherence, without OS inference."""
from runlib import *
import collections, math, datetime

def norm(v):
    if v is None:return ''
    if isinstance(v,(int,float)) and not isinstance(v,bool) and math.isfinite(v) and float(v).is_integer():return str(int(v))
    return str(v).strip().upper()
def literal(v):
    if isinstance(v,(datetime.date,datetime.datetime)):return v.isoformat()
    return '' if v is None else str(v)

def main():
    import openpyxl
    path=Path(read(PLAN/'CONFIG.json')['clinical_workbook']);assert sha(path)==read(RUN/'results/CLINICAL_DICTIONARY.json')['source_sha256']
    wb=openpyxl.load_workbook(path,read_only=True,data_only=True);data={};headers={}
    for name in ['Sheet1','Sheet2']:
        it=wb[name].iter_rows(values_only=True);h=list(next(it));headers[name]=h;data[name]=collections.defaultdict(list)
        for rn,v in enumerate(it,2):
            if norm(v[0]):data[name][norm(v[0])].append((rn,dict(zip(h,v))))
    selected=rows(PLAN/'SELECTED_300_PATIENTS_WSI.tsv');comp=[];complete=[];shared=['Sex (1=M. 2=F)','age','tumor stage','Follow-up Status  (1=dead, 0=alive)','Follow-up time','Survival time end 36months']
    exact_by_field=collections.Counter();rowmatch=0
    for r in selected:
        pid=r['patient_id'];a=data['Sheet1'][pid];b=data['Sheet2'].get(pid,[]);assert len(a)==1
        detail=dict(patient_id=pid,Sheet1_row=a[0][0],Sheet2_rows=';'.join(str(x[0]) for x in b),Sheet2_unique_ID_match=len(b)==1,Sheet2_36month_event='NA',status='no_unique_Sheet2_match')
        if len(b)==1:
            mism=[]
            for field in shared:
                same=literal(a[0][1].get(field))==literal(b[0][1].get(field));exact_by_field[field]+=same
                if not same:mism.append(field)
            detail.update(Sheet2_36month_event=literal(b[0][1].get('Status end 36months (1=dead, 0=alive)')),mismatched_shared_fields='|'.join(mism),status='all_shared_fields_exact' if not mism else 'source_version_field_differences')
            rowmatch+=not mism
        comp.append(detail)
    for h in headers['Sheet1']:
        values=[data['Sheet1'][r['patient_id']][0][1].get(h) for r in selected];nonempty=sum(v is not None and str(v).strip()!='' for v in values)
        complete.append(dict(field=h,selected_patients=300,source_nonempty=nonempty,source_empty=300-nonempty,clinical_semantics='source literal only; empty does not resolve unknown definitions'))
    tsv(RUN/'results/CLINICAL_SOURCE_COMPLETENESS.tsv',complete);tsv(RUN/'results/SHEET2_IDENTIFIER_VERSION_CHECK.tsv',comp)
    js(RUN/'results/CLINICAL_SOURCE_COHERENCE.json',dict(at=now(),source_sha256=sha(path),selected=300,unique_Sheet2_ID_matches=sum(r['Sheet2_unique_ID_match'] for r in comp),all_six_shared_fields_exact_patients=rowmatch,field_exact_counts=dict(exact_by_field),source_codings={'sex':'1=M 2=F','full_followup_status':'1=dead 0=alive','Sheet2_36month_status':'1=dead 0=alive'},OS_time_event_pair_constructed=False,OS_metrics_admitted=False,CT_mapping_admitted=False,remaining_definitions=['all-cause death','followup unit and origin','exact 36-month event/truncation rule','age unit and measurement time','stage system/version c/p/yp','patient identity semantics','hospital count/ID'],Sheet2_event_values_retained_for_later_source_admission=True))
    wb.close();log('CLINICAL_SOURCE_AUDIT_COMPLETE',unique_sheet2_matches=sum(r['Sheet2_unique_ID_match'] for r in comp),all_shared_fields_exact=rowmatch)
if __name__=='__main__':main()
