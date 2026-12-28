import random,unittest,itertools
from axiom_gtc.exact_measurement_partition import commuting_subsets,exact_partition
from axiom_gtc.joint_observable_compiler import plan_score

def brute(obs,table,cap,obj):
    n=len(obs);mask=(1<<n)-1;out=[]
    def f(rest,groups,items):
        if not rest:
            out.append({"cx":sum(x["cx"] for x in items),"total_gates":sum(x["total_gates"] for x in items),
                        "max_depth":max((x["max_depth"] for x in items),default=0),
                        "depth_sum":sum(x["max_depth"] for x in items),"settings":len(items)})
            return
        if len(items)>=cap:return
        anchor=rest&-rest
        for g,rs in table.items():
            if g&anchor and g&rest==g:
                for route in rs:
                    if route["verified"]:f(rest^g,groups+[g],items+[route])
    f(mask,[],[])
    return min(out,key=lambda a:plan_score(a,obj)) if out else None

class PartitionTest(unittest.TestCase):
    def test_exact_vs_enumeration(self):
        r=random.Random(92124)
        for n in range(2,7):
            obs=tuple((0,1<<i) for i in range(n)) # all subsets commute
            table={}
            for m in commuting_subsets(obs):
                table[m]=[{"route":str(j),"cx":r.randrange(15),"total_gates":r.randrange(15,35),
                           "max_depth":r.randrange(1,16),"settings":1,"verified":True} for j in range(2)]
            for cap in (2,n):
                for obj in ("cx","depth","settings","duration"):
                    exact=exact_partition(obs,table,max_settings=cap,objective=obj)
                    ref=brute(obs,table,cap,obj)
                    self.assertTrue(exact["admitted"])
                    self.assertEqual(plan_score(exact["best"],obj),plan_score(ref,obj))
    def test_noncommuting_and_budget(self):
        obs=((1,0),(0,1))
        self.assertEqual(commuting_subsets(obs),(1,2))
        d={"route":"base","cx":0,"total_gates":1,"max_depth":1,"settings":1,"verified":True}
        self.assertFalse(exact_partition(obs,{1:[d],2:[d]},max_settings=1)["admitted"])
        self.assertTrue(exact_partition(obs,{1:[d],2:[d]},max_settings=2)["admitted"])
        with self.assertRaises(ValueError):exact_partition(obs,{3:[d]},max_settings=2)
        self.assertFalse(exact_partition(obs,{1:[d],2:[d]},max_settings=2,work_cap=1)["admitted"])
    def test_unverified_candidates_excluded(self):
        obs=((0,1),(0,2))
        d={"route":"bad","cx":0,"total_gates":0,"max_depth":0,"settings":1,"verified":False}
        self.assertFalse(exact_partition(obs,{3:[d]},max_settings=1)["admitted"])
if __name__=="__main__":unittest.main()
