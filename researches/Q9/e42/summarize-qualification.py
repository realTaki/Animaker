from glb import *
n=Path('qualification-python.json');a=json.load(open(n));b=json.load(open('qualification-owner.json'));assert a['actualPrivateSourceOwnerInputSHA256']==b['actualPrivateInputSHA256']
for k,v in a['shells'].items():assert v['exactPairAndRimQualification']['actualTotalLegalRawTargetRows']==b['shells'][k]['actualQualifiedExplicitSourceOwnerQueries']
Path('qualification.json').write_text(json.dumps({'actualOriginalPythonSourceQualificationSHA256':S(n),'actualOwnerSourceQualificationSHA256':S('qualification-owner.json'),'nativeSource':a,'nativeExplicitOwnerLookup':b},indent=2)+'\n')
