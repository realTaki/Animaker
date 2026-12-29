"""Fixed actual native diagnostic knee poses and fresh held camera roster."""
HELD={'knee35':{'LowerLeg_L':[('x',35)]},'knee70':{'LowerLeg_L':[('x',70)]},'knee95':{'LowerLeg_L':[('x',95)]},'thigh20_knee60':{'UpperLeg_L':[('x',20)],'LowerLeg_L':[('x',60)]}}
VIEWS=[(y,0)for y in (15,75,135,195,255,315)]+[(105,15),(285,-15)]
STOCK_STATES=('rest','knee70','knee95','thigh20_knee60')
STOCK_VIEWS=[{'pose':'rest','yaw':15,'tilt':0},{'pose':'knee70','yaw':75,'tilt':0},{'pose':'knee95','yaw':105,'tilt':15},{'pose':'thigh20_knee60','yaw':285,'tilt':-15}]
NAMES=['StockingBand','SockContext','SiroinoSotai_PC','Skirt','Panties','Cloth']
CENTER=(.055,.427,.015);SPAN=.34;S=800
