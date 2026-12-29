"""Recompute actual KMB resource comparisons and verify representative archive."""
import argparse,hashlib,json,zipfile
from pathlib import Path
def main():
    a=argparse.ArgumentParser();a.add_argument("folder",type=Path);args=a.parse_args();p=args.folder
    def load(name):return json.loads((p/(name+".json")).read_text())
    def replay(r):
        assert r["replay"]["value_errors"]==r["replay"]["phase_errors"]==0
        assert r["replay"]["runtime_masks_preserved"] and r["replay"]["helper_bits_restored"]
        assert r["native_instructions"]==r["official_native_instructions"]
        assert r["replay"]["observed_phase_mask"]==r["replay"]["expected_phase_mask"]
    roots=[load("root-"+x+"-summary") for x in ("baseline","subspace","subspace-linear")]
    for r in roots:
        replay(r)
        assert r["replay"]["output_sha256"]==roots[0]["replay"]["output_sha256"] and r["replay"]["observed_phase_mask"]==roots[0]["replay"]["observed_phase_mask"]
        assert r["official_qubits"]==851 and r["official_toffoli_like"]==45045 and r["official_reaction_depth"]==11
    rows=[load("extract-m35-"+arm+"-"+d) for arm in ("r45","r46") for d in ("fwd","rev")]
    for r in rows:replay(r)
    for i in (0,1):assert rows[i]["replay"]["output_sha256"]==rows[i+2]["replay"]["output_sha256"]
    root_metrics=[{k:r[k] for k in ("name","official_qubits","official_classical_bits","official_native_instructions","official_toffoli_like","official_native_counts","official_kmb_sha256","official_kmb_bytes","official_reaction_depth")} for r in roots]
    extracts=[dict(arm=arm,total_ops=sum(r["official_native_instructions"] for r in rows[2*i:2*i+2]),total_T=sum(r["official_toffoli_like"] for r in rows[2*i:2*i+2]),total_HMR=sum(r["official_native_counts"]["HMR"] for r in rows[2*i:2*i+2]),reaction_depths=[r["official_reaction_depth"] for r in rows[2*i:2*i+2]]) for i,arm in enumerate(("r45","r46"))]
    with zipfile.ZipFile(p/"representative-kmb.zip") as z:
        assert z.testzip() is None
        members=json.loads(z.read("manifest.json"))
        assert set(z.namelist())=={r["name"] for r in members}|{"manifest.json"}
        for r in members:
            data=z.read(r["name"]);assert len(data)==r["size"] and hashlib.sha256(data).hexdigest()==r["sha256"]
            receipt=load(r["name"].removesuffix(".kmb"));assert receipt["official_kmb_sha256"]==r["sha256"];replay(receipt)
    result=dict(scope="matched official Kickmix module receipts; not complete decoder",root_scan=root_metrics,extraction=extracts,
       root_native_instruction_reduction=1-roots[2]["official_native_instructions"]/roots[0]["official_native_instructions"],
       root_cx_reduction=1-roots[2]["official_native_counts"]["CX"]/roots[0]["official_native_counts"]["CX"],
       verified_archive_members=len(members),archive_sha256=hashlib.sha256((p/"representative-kmb.zip").read_bytes()).hexdigest())
    (p/"comparison-receipt.json").write_text(json.dumps(result,indent=2)+"\n")
    print("verified root/extraction comparisons and",len(members),"archive members")
if __name__=="__main__":main()
