import unittest
from geometry_receipt import geometry_receipt,geometry_receipt_bytes,verify_geometry_receipt
class GeometryReceiptTests(unittest.TestCase):
    def setUp(self):
        self.records=[dict(name='front',positions=[-1,0,0,1,0,0,0,1,0],indices=[0,1,2]),dict(name='后',positions=[0,0,-0.0,.25,0,1,0,.5,0],indices=[0,2,1])]
        self.expected=dict(protocol='indexed-geometry-le-v1',meshCount=2,bytes=128,sha256='866f16a9f251bdc3b70628ae4005cd03b64d1234ffda6aa12283246c789524b2')
    def test_exact_bytes(self):
        self.assertEqual(geometry_receipt(self.records),self.expected)
        verify_geometry_receipt(self.expected,geometry_receipt(self.records))
    def test_order_float_sign_index_and_host_normalization(self):
        self.assertNotEqual(geometry_receipt(self.records[::-1])['sha256'],self.expected['sha256'])
        q=[dict(self.records[0],positions=[-1.,0.,-0.,1.,0.,0.,0.,1.,0.]),self.records[1]]
        self.assertNotEqual(geometry_receipt(q)['sha256'],self.expected['sha256'])
        q=[dict(self.records[0],indices=[0,2,1]),self.records[1]]
        self.assertNotEqual(geometry_receipt(q)['sha256'],self.expected['sha256'])
        self.assertEqual(geometry_receipt([dict(self.records[0],indices=[0.,1.,2.]),self.records[1]]),self.expected)
    def test_reject_invalid_geometry(self):
        r=self.records[0]
        for bad in [[],[r,r],[dict(r,name='')],[dict(r,name='\ud800')],[dict(r,positions=[0,1])],[dict(r,positions=[])],[dict(r,positions=[1e300,0,0])],[dict(r,positions=[float('nan'),0,0])],[dict(r,positions=['0',0,0])],[dict(r,indices=[0,1,3])],[dict(r,indices=[0,1,1.25])],[dict(r,indices=[0,-1,1])],[dict(r,indices=[])]]:
            with self.subTest(bad=bad),self.assertRaises(ValueError):geometry_receipt_bytes(bad)
    def test_reject_identical_impossible_metadata(self):
        for d in [dict(meshCount=4294967296,bytes=1),dict(meshCount=2**53,bytes=2**52),dict(meshCount=2,bytes=1),dict(meshCount=3,bytes=110),dict(meshCount=1,bytes=0x100000000)]:
            q=dict(self.expected,**d)
            with self.assertRaises(ValueError):verify_geometry_receipt(q,q)
    def test_reject_wrong_receipt(self):
        for change in [dict(sha256='0'*64),dict(meshCount=True),dict(protocol='not-v1'),dict(bytes=129)]:
            with self.assertRaises(ValueError):verify_geometry_receipt(self.expected,dict(self.expected,**change))
if __name__=='__main__':unittest.main()
