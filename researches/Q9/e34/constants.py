from pathlib import Path
D=Path(__file__).resolve().parent;C=Path('${ANIMAKE_HISTORICAL_REPO_ROOT}')
SOURCE=C/'dist/pilot/anime-pilot-quad.glb';SOURCE_SHA='debe36af559354a29572f48dccbe0bfddf70018e7152dc8594b22494dd884ede'
CLIPS={'Guard':[5,7,10,17,35,67,81],'Run_Guard':[5,6,8,13,22,35]}
NAME='Torso/0';BONE0='lowerarm_r';BONE1='hand_r';LEVELS=[.25,.5];READ_TOL_MM=.05;MID_TOL_MM=.15
