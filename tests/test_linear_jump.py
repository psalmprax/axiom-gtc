from unittest import TestCase
from axiom_gtc.linear_jump import polynomial_jump,bostan_mori,matrix_jump,P,prepare_compact,compact_jump,cache_bytes
import random


class JumpTests(TestCase):
    def test_random_recurrences(self):
        rng=random.Random(632)
        for k in (0,1,2,7,16):
            for _ in range(3):
                lag=[rng.randrange(P) for _ in range(k)]
                initial=[rng.randrange(P) for _ in range(k)]
                c=dict(lag=lag,initial=initial,modulus=P)
                A=[[-x%P for x in lag]]+[[int(j==i-1) for j in range(k)] for i in range(1,k)]
                seq=initial[:]
                for n in range(k,70):
                    seq.append(-sum(lag[j]*seq[n-j-1] for j in range(k))%P)
                compiled=prepare_compact(c,63)
                for n in range(70):
                    self.assertEqual(polynomial_jump(c,n),seq[n])
                    self.assertEqual(bostan_mori(c,n),seq[n])
                    self.assertEqual(compact_jump(compiled,n),seq[n])
                if k:
                    s=dict(matrix=A,left=[0]*(k-1)+[1],right=initial[::-1],modulus=P)
                    for n in (10**6,2**60+17):
                        self.assertEqual(polynomial_jump(c,n),matrix_jump(s,n))
                        self.assertEqual(bostan_mori(c,n),matrix_jump(s,n))
                        self.assertEqual(compact_jump(compiled,n),matrix_jump(s,n))
    def test_zero_tail_transient(self):
        c=dict(lag=[0],initial=[11],modulus=P)
        for fn in (polynomial_jump,bostan_mori):
            self.assertEqual(fn(c,0),11)
            self.assertEqual(fn(c,2**40),0)
            with self.assertRaises(ValueError):
                fn(c,-1)

    def test_compact_memory_and_horizon(self):
        c=dict(lag=[P-1,P-1],initial=[0,1],modulus=P)
        power_cache,initial,bits=prepare_compact(c,8)
        self.assertEqual(cache_bytes(power_cache),8*(8*4+4))
        with self.assertRaises(ValueError):
            compact_jump((power_cache,initial,bits),256)
