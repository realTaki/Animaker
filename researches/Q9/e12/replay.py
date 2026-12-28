"""Read the exact numeric source-census CSV and regenerate the source-free chart."""
import argparse, csv, hashlib, json, subprocess, sys
from pathlib import Path
from statistics import median

HERE=Path(__file__).resolve().parent
CATS=('face_skin','oral','optics','brow_lash_face_detail','ordinary_ear','head_mixed','hair','hair_mixed','body_skin','clothing','accessory','animal_ears','tail','unclassified')
META=json.loads((HERE/'receipts/provenance.json').read_text())
AG=json.loads((HERE/'receipts/aggregate.json').read_text())

def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def require(p, digest):
    if sha(p)!=digest:raise ValueError(f'Unexpected bytes: {p.name}')

def read_rows():
    require(HERE/'reference-census.csv',META['csv_sha256'])
    require(HERE/'receipts/aggregate.json',META['aggregate_sha256'])
    rows=list(csv.DictReader((HERE/'reference-census.csv').open(newline='')))
    assert len(rows)==23
    for row in rows:
        assert sum(int(row[c]) for c in CATS)==int(row['native_triangle_total']), row['model']
    main=rows[:16]
    assert len({r['model'] for r in main})==16
    assert [r['model'] for r in rows[16:]]==['Akane']*4+['Sick','SiroinoSotai','SiroinoSotai']
    assert [r['variant'] for r in rows[-2:]]==['PC','Mobile']
    return rows,main

def desc(seq):
    vals=[float(x) for x in seq]
    return None if not vals else {'n':len(vals),'median':float(median(vals)),'min':min(vals),'max':max(vals)}

def summarize(rows):
    num=lambda r,k:int(r[k])
    pure=[r for r in rows if num(r,'hair')>0 and num(r,'hair_mixed')==0]
    complete=[r for r in rows if r['head_complete_estimate_available']=='True']
    full=[r for r in rows if num(r,'unclassified')==0]
    return {'characters':len(rows),
      'native_total_T':desc(num(r,'native_triangle_total') for r in rows),
      'head_known_T':desc(num(r,'head_known_T') for r in complete),
      'face_skin_T':desc(num(r,'face_skin') for r in rows if num(r,'face_skin')>0),
      'pure_hair_T':desc(num(r,'hair') for r in pure),
      'hair_percent_of_total':desc(100*num(r,'hair')/num(r,'native_triangle_total') for r in pure),
      'hair_exact_vertex_masses':desc(num(r,'hair_exact_vertex_masses') for r in pure),
      'hair_exact_edge_islands':desc(num(r,'hair_exact_edge_islands') for r in pure),
      'body_skin_T_fully_classified_only':desc(num(r,'body_skin') for r in full if num(r,'body_skin')>0),
      'clothing_T_fully_classified_only':desc(num(r,'clothing') for r in full if num(r,'clothing')>0),
      'active_positive_skin_bones':desc(num(r,'active_positive_skin_bones') for r in rows if r['active_positive_skin_bones']),
      'native_nonzero_position_targets':desc(num(r,'native_nonzero_position_targets_per_mesh_node_sum') for r in rows if r['native_nonzero_position_targets_per_mesh_node_sum'])}

def stats(main):
    animal=lambda r:int(r['animal_ears'])+int(r['tail'])>0
    types=sorted({r['source_class'] for r in main})
    return {'all_representative':summarize(main),
      'source_classes':{k:summarize([r for r in main if r['source_class']==k]) for k in types},
      'explicit_animal_appendage_roles':summarize([r for r in main if animal(r)]),
      'other_or_unclassified_appendage_roles':summarize([r for r in main if not animal(r)])}

def verify_stats():
    rows,main=read_rows()
    result=stats(main)
    assert result==AG['descriptive_statistics'], 'Census descriptive aggregate differs from exact CSV'
    return rows,main,result

def plot_rows(main):
    return {'representative_character_records':[
        {'model':r['model'],'source_class':r['source_class'],'native_triangle_total':int(r['native_triangle_total']),
         'head_known_T':int(r['head_known_T']),'semantic_T':{c:int(r[c]) for c in CATS},
         'hair_connectivity':{'raw':{'vertex_masses':int(r['hair_raw_vertex_masses'])},
             'exact_position_weld':{'vertex_masses':int(r['hair_exact_vertex_masses']),'edge_islands':int(r['hair_exact_edge_islands'])}}}
        for r in main]}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--out',type=Path,required=True,help='Fresh local output directory; no source assets needed')
    a=p.parse_args()
    rows,main,result=verify_stats()
    require(HERE/'figures/reference-census-board.png',META['chart_sha256'])
    require(HERE/'code/census_board.py',META['archived_code_lineage']['census_board.py']['archive_sha256'])
    a.out.mkdir(parents=True,exist_ok=False)
    mock=a.out/'plot-numeric-input.json'
    mock.write_text(json.dumps(plot_rows(main),indent=2)+'\n')
    img=a.out/'reference-census-board.png'
    subprocess.run([sys.executable,str(HERE/'code/census_board.py'),str(mock),str(img)],check=True)
    actual=sha(img)
    receipt={'scope':'Independent arithmetic from original exact CSV; regenerated source-free numeric chart; no raw-source parsing',
        'rows_checked':len(rows),'representative_rows':len(main),'all_category_sums_exact':True,
        'all_descriptive_statistics_exact':True,'chart_expected_sha256':META['chart_sha256'],
        'chart_actual_sha256':actual,'chart_exact':actual==META['chart_sha256']}
    (a.out/'scalar-replay-receipt.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt,indent=2))
    if not receipt['chart_exact']:raise SystemExit('Chart bytes differ; retain original figure and inspect environment before claiming exact replay.')

if __name__=='__main__':main()
