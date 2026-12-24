"""Recompute the four-arm decisions and compare transfer with two controls."""
from bench_layout_transfer import (json, ArgumentParser, Path, transfer, profile, median, mean,
                                   CONTROL, OPTIONS, digest, evaluate, batches, ROOT, FILES,
                                   sha256, check_minimum, schedule)
from validate_prefix_switch import summary, OVERLAP, batches as switch_batches


def require(condition):
    if not condition:
        raise ValueError("inconsistent evidence")


def replay(report, validation):
    docs = [(ROOT/(name+".md")).read_bytes() for name in FILES]
    train = b"\n".join(docs[:3])
    require(report["documents"] == {k:sha256(v).hexdigest() for k,v in zip(FILES,docs)})
    corpus = b"\n".join(docs[4:])
    fixtures = {flag:batches(corpus, flag, [train, docs[3]]) for flag in (True, False)}
    records = report["records"]
    expected = {(w,n,b) for w in (64,128,256) for n in (12,24,35,48) for b in (256,512)}
    require(len(records)==24 and {tuple(r["shape"]) for r in records}==expected)
    for r in records:
        n = r["shape"][1]
        require(str(r["shape"][2]) == r["device"])
        for j,t in enumerate(r["trials"]):
            require(t["input"] == sha256(docs[3][n*j:n*(j+1)]).hexdigest())
    proposals = transfer(records)
    require(digest(proposals)==digest(report["recommendations"]))
    chosen = {tuple(p["shape"]):p["pick"] for p in proposals}
    rows = profile(records)
    simple = []
    for r in rows:
        other = [dict(t["times"]) for t in rows if t["device"]!=r["device"]]
        costs = dict(r["times"])
        top = sorted((o for o in OPTIONS if o != CONTROL),
                     key=lambda o:mean(z[o]/z[CONTROL] for z in other))[:3]
        simple.append(min(costs[o] for o in top)/costs[chosen[tuple(r["shape"])]])
    shapes = set()
    for study in report["studies"]:
        key, flag, plan = study["key"], study["shared"], study["plan"]
        shape = key["width"],48,key["bits"]
        require(tuple(study["option"]) == chosen[shape])
        shapes.add((shape,flag))
        require(study["candidate_binary"] == sha256(
            (report["binary"]+"/"+str(OPTIONS.index(chosen[shape]))).encode()).hexdigest())
        for m in plan["methods"]:
            binary = key["binary"] if m in ("control","prefix") else study["candidate_binary"]
            require(plan["methods"][m] == digest([key,binary,m in ("prefix","both")]))
        require(set(plan["inputs"])==set(fixtures[flag]))
        for row in study["rows"]:
            batch = fixtures[flag][row["input"]]
            require(row["positions"]==check_minimum(batch, schedule(batch)))
        require(evaluate(plan, study["lock"], study["rows"])==study["result"])
    require(len(report["studies"])==8 and shapes=={((w,48,b),s) for w in (64,256)
                                                  for b in (256,512) for s in (False,True)})
    test = (ROOT/"optimal_design_packed_network.md").read_bytes()
    require(sha256(test).hexdigest()==validation["corpus"])
    jobs = switch_batches(test,train)
    require([s["key"]["width"] for s in validation["studies"]]==[64,256])
    for s in validation["studies"]:
        require(digest(s["rows"])==s["checksum"] and summary(s["rows"])==s["result"])
        for row,(n,prompts,first) in zip(s["rows"], jobs):
            require(n==row["shared"] and first==row["auto_first"] and
                    sha256(b"".join(prompts)).hexdigest()==row["input"])
    return dict(shortlist_hits=sum(p["regret"]==1 for p in proposals),
                random_over_model=median(p["random_over_model"] for p in proposals),
                simple_over_model=median(simple), ties_with_simple=simple.count(1.),
                selected=[s["result"]["eligible"] for s in report["studies"]],
                validation_ratios={str(s["key"]["width"]):[v["speedup"] for v in s["result"]]
                                   for s in validation["studies"]})


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    folder = parser.parse_args().directory
    print(json.dumps(replay(json.loads((folder/"study.json").read_text()),
                            json.loads((folder/"validation.json").read_text())), indent=2))
