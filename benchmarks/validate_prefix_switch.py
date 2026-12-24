"""Fresh model seed and batch windows. Audit the fixed 25% work-saving rule."""
from bench_layout_transfer import (os, clock, pretrain, json, ROOT, FILES, NativeDecoder,
                                   Prefill, batch, fingerprint, reference, random, sha256,
                                   median, identity, ArgumentParser, Path, schedule, check_minimum)
from axiom_gtc.tile_prefill import runtime
from metrology.blind_pairs import digest

OVERLAP = (0, 8, 16, 24, 32, 40)


def batches(corpus, excluded):
    rng = random.Random(9384)
    seen = set()
    jobs = []
    for n in OVERLAP:
        for i in range(12):
            for _ in range(500):
                offset = rng.randrange(0, len(corpus)-n)
                prefix = corpus[offset:offset+n]
                offsets = rng.sample(range(len(corpus)-48+n), 4)
                prompts = [prefix+corpus[j:j+48-n] for j in offsets]
                if (len({x[n] for x in prompts}) == 4 and
                        not any(x in seen or x in excluded for x in prompts)):
                    break
            else:
                raise ValueError("could not construct unique fixture")
            seen.update(prompts)
            jobs.append((n, prompts, bool(i%2)))
    rng.shuffle(jobs)
    return jobs


def summary(rows):
    if len(rows) != 72 or len({r["input"] for r in rows}) != 72:
        raise ValueError("incomplete audit")
    table = []
    for n in OVERLAP:
        group = [r for r in rows if r["shared"] == n]
        if len(group) != 12 or sum(r["auto_first"] for r in group) != 6:
            raise ValueError("unbalanced measurements")
        for r in group:
            if (r["positions"] != (192-3*n if n >= 16 else 192)
                    or len(r["ns"]) != 2 or any(type(v) is not int or v < 1 for v in r["ns"])
                    or len(r["outputs"]) != 2 or r["outputs"][0] != r["outputs"][1]):
                raise ValueError("invalid post-selection record")
        table.append(dict(shared=n, speedup=median(r["ns"][0]/r["ns"][1] for r in group),
                          wins=sum(r["ns"][0]>r["ns"][1] for r in group)))
    return table


def run():
    if hasattr(os,"sched_getaffinity"):
        cores = sorted(os.sched_getaffinity(0))
        os.sched_setaffinity(0, {cores[len(cores)//2]})
    runtime()
    docs = [(ROOT/(name+".md")).read_bytes() for name in FILES[:3]]
    data = b"\n".join(docs)
    corpus = (ROOT/"optimal_design_packed_network.md").read_bytes()
    jobs = batches(corpus, data)
    studies = []
    for width, layers, rate in ((64,2,.002), (256,4,.0005)):
        weights, _ = pretrain(data, width=width, layers=layers, context=48, batch=4,
                              learning_rate=rate, steps=240, seed=817)
        d = NativeDecoder(weights, packed=True, blocked=True, int8=True)
        s = Prefill(d, maximum=6)
        for choice in (False, "auto"):
            batch(s, [b"j"*48]*4, share=choice)
        rows = []
        for n, prompts, auto_first in jobs:
            target = reference(d, prompts)
            lower = check_minimum(prompts, schedule(prompts))
            if lower != 192-3*n:
                raise ArithmeticError("unexpected overlap")
            times, outputs = [0,0], [None,None]
            for j in ((1,0) if auto_first else (0,1)):
                start = clock()
                out, count = batch(s, prompts, share="auto" if j else False)
                times[j] = clock()-start
                outputs[j] = fingerprint(out)
                if outputs[j] != target:
                    raise ArithmeticError("incorrect output")
                if j:
                    selected = count
            rows.append(dict(input=sha256(b"".join(prompts)).hexdigest(), shared=n, auto_first=auto_first,
                             ns=times, outputs=outputs, positions=selected))
        studies.append(dict(key=identity(s,48), rows=rows, result=summary(rows), checksum=digest(rows)))
        print(width, studies[-1]["result"],flush=True)
    return dict(seed=817, corpus=sha256(corpus).hexdigest(), studies=studies)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.parse_args().output.write_text(json.dumps(run(), allow_nan=False)+"\n")
