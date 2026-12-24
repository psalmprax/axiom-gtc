"""Compare complete compiler logits and next-token loss with pinned upstream C."""
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from time import perf_counter_ns
import numpy as np
from axiom_gtc.llama2_binary import Llama2Binary
from axiom_gtc.stream_graph import run
from scientia_x.causal_compiler import root, improve

PINS = ("b0a507e7ad0f626624f17112325e66691f9076d622e1d3274d103d00299f2696",
        "037cb335abb25d1fa9e8ecae30ed2a3a8ace9302862ebcdc05d51a6bbb10c312",
        "9c4f2d5c6ae01b71726d1cc37530d71e60bff0ec7cc012565f16a43c1ca658bd")
WRAPPER = r"""
#define TESTING
#include "run.c"
int main(int argc, char **argv) {
    if (argc != 4) return 2;
    Transformer t = {0};
    Tokenizer tok = {0};
    build_transformer(&t, argv[1]);
    build_tokenizer(&tok, argv[2], t.config.vocab_size);
    int *ids = calloc(strlen(argv[3])+4,sizeof(int)), count=0;
    if (!ids) return 3;
    encode(&tok, argv[3], 1, 0, ids, &count);
    if (count > t.config.seq_len) return 4;
    fwrite(&count,sizeof(int),1,stdout);
    fwrite(ids,sizeof(int),count,stdout);
    for (int i=0;i<count;i++) {
        float *y=forward(&t,ids[i],i);
        fwrite(y,sizeof(float),t.config.vocab_size,stdout);
    }
    free(ids); free_tokenizer(&tok); free_transformer(&t);
    return ferror(stdout);
}
"""
STARTS = ["Once upon a time there was a little girl who",
          "Every morning the old man walked down the hill and",
          "In the garden a small bird sat on a stone and"]
ENDS = [" waited quietly for a friend to come back home.",
        " looked for the red ball beside the green tree.",
        " saw something shiny floating on the blue water.",
        " found a tiny box with a yellow ribbon around it."]


def measure(weights, tokenizer, reference):
    for path, digest in zip([weights,tokenizer,reference], PINS):
        if hashlib.sha256(path.read_bytes()).hexdigest() != digest:
            raise ValueError(f"unexpected input digest for {path.name}")
    model = Llama2Binary(weights)
    cases = []
    with tempfile.TemporaryDirectory() as work:
        directory = Path(work)
        (directory/"run.c").write_bytes(reference.read_bytes())
        (directory/"probe.c").write_text(WRAPPER)
        exe = directory/"probe"
        subprocess.run(["cc","-O2","-std=gnu11",str(directory/"probe.c"),"-lm","-o",str(exe)],check=True)
        for start in STARTS:
            group = []
            for end in ENDS:
                raw = subprocess.check_output([exe,weights,tokenizer,start+end])
                count = int(np.frombuffer(raw[:4],dtype=np.int32)[0])
                ids = np.frombuffer(raw,offset=4,count=count,dtype=np.int32).tolist()
                logits = np.frombuffer(raw,offset=4+4*count,dtype=np.float32).reshape(count,-1)
                group.append((ids,logits))
            cases.append(group)
    # Also include prompts with different beginnings in the same batch.
    cases.append([cases[i%3][i] for i in range(4)])
    rows = []
    for case,group in enumerate(cases):
        limit = min(len(ids)-1 for ids,_ in group)
        for length in sorted({4,8,limit//2,limit}):
            batch = [ids[:length] for ids,_ in group]
            target = [ids[length] for ids,_ in group]
            oracle = np.stack([logits[length-1] for _,logits in group])
            results = {}
            elapsed = {"dense":[],"common":[]}
            for repeat in range(4):
                order = ("dense","common") if repeat%2==0 else ("common","dense")
                for name in order:
                    tick = perf_counter_ns()
                    plan = root(batch)
                    if name=="common":
                        plan = improve(plan)
                    actual = run(model,batch,[plan])[0][0]
                    elapsed[name].append(perf_counter_ns()-tick)
                    def losses(scores):
                        scores = scores.astype(np.float64)
                        return np.logaddexp.reduce(scores,axis=1)-scores[np.arange(len(target)),target]
                    results[name] = dict(max_error=float(np.max(np.abs(actual-oracle))),
                        top1_matches=int(np.sum(actual.argmax(1)==oracle.argmax(1))),
                        mean_nll=float(losses(actual).mean()),oracle_nll=float(losses(oracle).mean()),
                        max_loss_delta=float(np.max(np.abs(losses(actual)-losses(oracle)))))
                    if (not np.isfinite(actual).all() or results[name]["max_error"]>0.001 or
                        results[name]["max_loss_delta"]>0.001 or results[name]["top1_matches"]!=len(batch)):
                        raise ValueError(f"reference parity failure {case} {length} {name} {results[name]}")
            rows.append(dict(case=case,length=length,targets=target,quality=results,wall_ns=elapsed))
    return dict(model="TinyStories 260K",parameters=model.parameters,sha256=PINS,
                positions=sum(len(r["targets"]) for r in rows),rows=rows,
                speedup=sum(median(r["wall_ns"]["dense"]) for r in rows)/
                        sum(median(r["wall_ns"]["common"]) for r in rows))


if __name__=="__main__":
    p=argparse.ArgumentParser(description=__doc__)
    for name in ("weights","tokenizer","reference","output"):
        p.add_argument(name,type=Path)
    a=p.parse_args()
    a.output.write_text(json.dumps(measure(a.weights,a.tokenizer,a.reference),indent=2,allow_nan=False)+"\n")
