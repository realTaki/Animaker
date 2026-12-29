import argparse
from pathlib import Path
import source_capture as native
from camera_roster import QUAL,HELD
native.QUAL=QUAL;native.HELD=HELD
if __name__=='__main__':
 p=argparse.ArgumentParser();p.add_argument('source');p.add_argument('out');p.add_argument('split',choices=['qual','held']);a=p.parse_args();native.run(a.source,a.out,a.split)
