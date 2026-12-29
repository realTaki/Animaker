"""Source-only rest qualification; exact authored pair roster. No owner edit or held pose."""
from owner_source import *
if __name__=='__main__':
 cfg=json.load(open(D/'config.json'));g,p=get_source();r={};priv={}
 for n in NAMES:
    z=part(g,p,n);q=native_source_qualify(z);rr,qq=paired_rows(z,cfg['maximumRawRestPairDistanceM']);priv[n]=rr
    r[n]={'nativeOriginalTopology':q,'nativeRestWorldOriginal':smry(z['P'],z['F']),'exactPairAndRimQualification':qq}
    print(n,qq,flush=True)
 (D/'private-owner-input.json').write_text(json.dumps({'scope':'Exact actual source native original pair/owner roster, no assignment','sourceSHA256':SH,'maximumRawRestDistanceM':cfg['maximumRawRestPairDistanceM'],'shells':priv},separators=(',',':'))+'\n')
 (D/'qualification-python.json').write_text(json.dumps({'actualSourceSHA256':SH,'actualSourceFileBytes':SRC.stat().st_size,'actualPrivateSourceOwnerInputSHA256':S(D/'private-owner-input.json'),'scope':'Actual untouched native source rest, all true physical original outer-inner pairs and seam duplicate groups. No B allocation, no held native poses read. Material-field intention not separately authored/known.','shells':r},indent=2,allow_nan=False)+'\n')
