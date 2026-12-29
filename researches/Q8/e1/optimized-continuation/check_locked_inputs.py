"""Read-only verified reuse of exact prior actual pure source/native cache; no measurement."""
from pathlib import Path
import hashlib,json
D=Path(__file__).resolve().parent;R=D.parent
H=lambda p:hashlib.sha256(Path(p).read_bytes()).hexdigest()
J=lambda p:json.loads(Path(p).read_text())
assets={'source.glb':'3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751',
 'owner_raster.so':'d2b43e8aabd968c10d66799541ec9da4d9806ba63aab22170bc831d62043d8cb',
 'indexed_owner_raster.so':'c7bb4e102dd371211e65279141b42d12201e2a6a78751809414e0f5cc44c7779',
 'inverse-input/cache-receipt.json':'1b28f50a653abdd60d94fa7673ed1f74ba22b3eb301f13301971b196ad469616',
 'inverse-input/pure-data.json':'62895685fe30fc35944a6b520389e333af38409aec794a223ec9ae562f9e647e',
 'inverse-input/native-decoder-73.npz':'21bb7ffdbde2f9e1899a4850faa6853080a258e94cd8919fbc3f6443efde311d'}
assert all(H(D/p)==h for p,h in assets.items())
assert H(R/'run-final-receipt.json')=='b4f0b36929ad2719845b6862672991a1c3068d4b95f2b1c5b6d5cab5932b50b0'
assert H(R/'static-cache-qualification/qualification-result.json')=='20be09f4e5f10c8530e4c3b0d8b5ef63936bbec67061e2953a9597d1298fb62c'
assert H(R/'tie-native-qualification/qualification-result.json')=='57635119aed7f01b1e20c1d5c5c1a5effc6ebf928e59a20db2e03f63f43b8cec'
assert H(R/'tie-native-qualification/VISIBILITY-WITNESS-READBACK.json')=='b065b1f50c1494c49582fd00b2b339d794b40692f497d23ff4180669d67d688f'
prior=J(R/'static-cache-qualification/qualification-result.json');tie=J(R/'tie-native-qualification/qualification-result.json')
assert not prior['qualified']and sum(prior['gates'].values())==5 and not prior['gates']['actual_equal_depth_mobile_tie_and_earlier_original_id_witness']
assert tie['qualified']and all(tie['gates'].values())and tie['actual_earlier_anchor_tie_witness_count']==24
assert prior['new_indexed_binary_sha256']==assets['indexed_owner_raster.so']
p=J(D/'inverse-input/pure-data.json')
assert len(p['rows'])==41 and sum(x['split']=='train'for x in p['rows'])==21 and sum(x['split']=='development'for x in p['rows'])==20
assert all(len(x['feature'])==73 and len(x['author_coeff'])==4 and sum(v!=0 for v in x['author_coeff'])<=1 for x in p['rows'])
assert J(D/'mouth-curve-qualification.json')['qualified']
out={'scope':'Read-only identity and source receipt verification, original actual source cache and raster binary reused; no original41 rerender or candidate/held.', 'actual_asset_hashes':assets,'actual_original_source_cache_41_rows':len(p['rows']),'actual_original_73_source_qualification':True,'historical_source_cache_formal_5_of_6_STOP_retained':True,'separate_real_tie_diagnostic_6_of_6_PASS':True,'source_input_unchanged':True}
with (D/'source-cache-readback.json').open('x')as f:json.dump(out,f,indent=2);f.write('\n')
print(json.dumps(out,indent=2),flush=True)
