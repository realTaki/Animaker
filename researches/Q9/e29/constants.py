from pathlib import Path
ROOT=Path(__file__).resolve().parent
CANON=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
SOURCE=CANON/'dist/willow/willow-wardrobe.glb'
SOURCE_SHA='3a81d9959714a92691ab2fdb69aae35304d35587ec9a7019f0e108cb8414d751'
CLIP='Cloth turn and rest'
PANEL='Open mantle panel l/0'
TRIMS=[f'Mantle facing l{j}/0'for j in (0,1)]+['Mantle hem l/0','Broad mantle facing l/0']+[f'Falling tail dart l{j}/0'for j in range(4)]
OWNED=[PANEL]+TRIMS
FIRST=18;LAST=150;FRAMES=list(range(FIRST,LAST+1));HELD=[22,29,41,52,66,82,110,126,147];REST_CHECK=[FIRST,LAST]
CAMERAS=[0,90,180,270];CENTER=(0.,.76,0.);SPAN=1.35;SIZE=640
N=1188;W=36;LOW=612;DT=1/60.;ITER=6
