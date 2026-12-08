import unittest

from verifier import BARCODE, CAPACITY, RPM, anchored, identifier, numbers, schema, typed, np, FEATURES, EXTRA


class TypedVerifierTest(unittest.TestCase):
    def test_wdc_schema_and_typed_slots(self):
        source={"Part Number":"WD-1000X","Capacity":"1 TB","Spindle Speed":"7,200RPM",
                "id":"supplier-key","recId":"gold-group","cluster_id":"same"}
        data,conflict=schema(source,{"part number","capacity","spindle speed"})
        self.assertEqual(conflict,[])
        self.assertEqual(set(data),{"part number","capacity","spindle speed"})
        row=typed(data,"WD Red HDD")
        self.assertEqual(row[1],{"wd1000x"})
        self.assertEqual(row[7:9],(1000.,7200.))

    def test_conflicting_canonical_key_abstains(self):
        fields,conflict=schema({"Part Number":"AB12","part number":"AB13"},{"part number"})
        self.assertEqual(fields,{})
        self.assertEqual(conflict,["part number"])

    def test_typed_quantity_ambiguity_and_units(self):
        self.assertEqual(numbers({"capacity":"1000 GB"},CAPACITY,{"tb","gb"}),1000)
        self.assertEqual(numbers({"capacity":"1 TB / 500 GB"},CAPACITY,{"tb","gb"}),0)
        self.assertEqual(numbers({"capacity":"7200 rpm"},CAPACITY,{"tb","gb"}),0)
        self.assertEqual(numbers({"spindle speed":"7200"},RPM,{"rpm"},"rpm"),7200)

    def test_weak_text_does_not_anchor_and_typed_ids_do(self):
        x=np.zeros((4,len(FEATURES)+len(EXTRA)))
        x[:,0]=.99
        x[1,len(FEATURES)]=1
        x[2,len(FEATURES)+2]=1
        self.assertEqual(anchored(x,np.asarray([False,False,False,True])).tolist(),
                         [False,True,True,True])

    def test_barcode_checksum(self):
        self.assertTrue(identifier("4006381333931",catalogue=True))
        self.assertFalse(identifier("4006381333930",catalogue=True))


if __name__=="__main__":
    unittest.main()

