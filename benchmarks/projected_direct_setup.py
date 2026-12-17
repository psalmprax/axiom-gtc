"""Paired setup measurements for direct vs parent-derived projections."""
import argparse
import gc
import json
from time import perf_counter_ns

from axiom_gtc import prepare_coordinate_contraction, prepare_coordinate_selected_values
from projected_sparse_plan import exact_oracle, load_cases, tensor


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--rounds", default=8, type=int)
    args = parser.parse_args()
    for name, case in load_cases().items():
        _, ash, bsh, a_slots, b_slots, request, frames = case

        def build(direct):
            a = tensor(ash, a_slots, (1,)*len(a_slots))
            b = tensor(bsh, b_slots, (1,)*len(b_slots))
            if direct:
                return prepare_coordinate_selected_values(a, b, (1,), (0,), output_coordinates=request)
            return prepare_coordinate_contraction(a, b, (1,), (0,),
                                                  output_coordinates=request).selected_values_plan()

        inherited, direct = build(False), build(True)
        if inherited != direct:
            raise RuntimeError(f"values-only packed plans differ for {name}")
        for a, b in frames:
            if direct.execute(a, b) != exact_oracle(case, a, b):
                raise RuntimeError(f"oracle mismatch for {name}")
        del inherited, direct
        samples = []
        for i in range(args.rounds):
            pair = {}
            for direct in (bool(i % 2), not bool(i % 2)):
                gc.collect()
                t0 = perf_counter_ns()
                result = build(direct)
                pair["direct_ns" if direct else "derived_ns"] = perf_counter_ns()-t0
                payload = result.packed_payload_bytes
                del result
            samples.append(pair)
        print(json.dumps({"case":name,"packed_bytes":payload,"samples":samples},separators=(",",":")))


if __name__ == "__main__":
    main()
