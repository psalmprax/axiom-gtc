from .core import chain_plan, crt, planar_shared_bit_cost, padic_abs


def main():
    p = chain_plan([1024, 8, 1024, 8])
    print(f"matrix-chain scalar multiplications: {p.multiplications}; tree: {p.tree}")
    print(f"3-4-5 triangle shared-bit cost: {planar_shared_bit_cost([(0,0),(3,0),(0,4)])}")
    print(f"72: 2-adic magnitude {padic_abs(72,2)}, 3-adic magnitude {padic_abs(72,3)}")
    moduli = [1009,1013,1019]
    result, modulus = crt([(123456 % p)*(789 % p) % p for p in moduli], moduli)
    print(f"CRT result: {result}; modulus: {modulus}")

if __name__ == '__main__':
    main()
