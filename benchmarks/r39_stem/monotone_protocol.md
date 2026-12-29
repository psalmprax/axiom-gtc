# R39.2 monotone verified-incumbent discovery

The first witness sieve altered the confidence frontier before finding
an incumbent, losing budget-3 admissions even as budget-10 savings
improved. Preserve this failure. New method keeps exact original
score order until first proof succeeds; witness pruning cannot remove
any genuinely equivalent candidate. Thus first acceptance requires no
more full proof calls than static search with identical scores.
After a proof succeeds, retain that verified incumbent and spend
remaining budget only on strictly cheaper still-live candidates,
ordered by (cost, original score, stable ID). Failed proofs
add separating witness constraints; remove only exact mismatches.
If no cheaper candidate remains, this certifies minimum cost in the
finite candidate pool. Budget exhaustion returns the verified incumbent,
not an unverified proposal. Failed candidates never become answers.

Fresh finite DAG seed39007 (24 cases, 4 variables ×3 bits) and
integer polynomial seed39008 (24 cases, 3 variables), same source
grammar generation as R39 primary but new expressions and proposal
assignments. Both frozen matched R37 seed panels. Same raw TV and
exact-sample baselines, candidate pools; 3/10 proof-call maximum.
For each case require monotone acceptance and no lower savings than
static route; check claim of pool minimum against independently
enumerated true candidates. Track full proof calls, witness exact
point-evaluations, minimum certificates, and false admission count.
Report additional work (extra proof attempts after first success).
No claims of faster total execution than exact algebra; this tests
reliability/quality given explicit proof-call budgets.
