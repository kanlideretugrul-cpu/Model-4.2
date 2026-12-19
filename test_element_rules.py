import unittest
from element_rules import decide, width_grade, skip_cracks, buckling_grade, pending_types

class TestRules(unittest.TestCase):
    def test_crack_only(self):
        for raw in "OABCD":
            for w,g in ((.3,"A"),(.5,"A"),(.501,"B"),(3,"B"),(3.01,"C")):
                d=decide(raw,raw,w,only=True)
                self.assertEqual((d["sinif_41"],d["izinli_siniflar"]),(g,[g]))
    def test_buckling(self):
        for raw in "OABC":
            d=decide(raw,raw,.3,["rebar_buckling"],rbm="C")
            self.assertEqual(d["sinif_41"],"C")
            self.assertEqual(d["izinli_siniflar"],["C","D"])
        self.assertIsNone(decide("A","A",accepted=["rebar_buckling"])["sinif_41"])
        self.assertEqual(decide("A","A",accepted=["rebar_buckling"],rbm="D")["sinif_41"],"D")
    def test_cover(self):
        for k in ("exposed_rebar","cover_spalling","cover_crushing"):
            self.assertEqual(decide("A","A",.3,[k])["sinif_41"],"B")
            self.assertEqual(decide("A","A",3.1,[k])["sinif_41"],"C")
    def test_combination(self):
        self.assertEqual(decide("A","A",.3,["rebar_buckling","core_crushing"],rbm="C")["sinif_41"],"D")
        self.assertEqual(decide("D","D",.3)["sinif_41"],"D")
    def test_reject(self):
        self.assertIsNone(decide("DEGERLENDIRILEMEZ","DEGERLENDIRILEMEZ",.3,only=True)["sinif_41"])
    def test_pending(self):
        rows=[{"class":"concrete_crack"},{"class":"rebar_buckling"}]
        p=pending_types(rows)
        self.assertTrue(skip_cracks(None,[],p))
        self.assertIsNone(decide("A","A",pending=p)["sinif_41"])
        self.assertFalse(pending_types(rows,dismissed=p))
    def test_rbm(self):
        for dp,sp,sm,g in [(4,100,200,"C"),(5,100,200,None),(6,100,200,"D"),(4,100,400,"D"),(4,100,None,None),(3,100,500,None)]:
            self.assertEqual(buckling_grade(dp,sp,sm)[2],g)
    def test_invalid(self):
        for w in (-1,float("nan"),float("inf")):
            with self.assertRaises(ValueError):width_grade(w)
        with self.assertRaises(ValueError):decide("B","B",.3,["exposed_rebar"],only=True)
    def test_skip(self):
        self.assertTrue(skip_cracks(None,["rebar_buckling"],[]))
        self.assertTrue(skip_cracks(.3,[],[]))
        self.assertFalse(skip_cracks(None,[],[]))
        self.assertEqual(decide("A","A",auto=3.5)["sinif_41"],"C")
