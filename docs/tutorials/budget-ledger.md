# 01 · Shared budget & reservations

Every agent in a delegation tree spends from **one** `BudgetLedger`. Rather than
giving each sub-agent an independent cap, a parent carves out a child's
`Allowance` with `reserve()`, holds that slice off its own free pool while the
child runs, and calls `release()` when the child returns so unused tokens flow
back to the parent for aggregation.

## 1. Create a ledger and reserve child slices

Run this from the repository root:

```python
from delegator.budget import AllocationPolicy, BudgetLedger

policy = AllocationPolicy(
    aggregation_reserve=0.15,
    min_child_allowance=4_000,
    solve_floor=1_500,
)
ledger = BudgetLedger(total=20_000, policy=policy)
root = ledger.root_allowance("n0")

# Triage call charges 500 tokens to root
root.charge(500)
shares = root.split_for(3)
print("root remaining after triage:", root.remaining)
print("3-child split:", shares)
print("5-child split (all-or-nothing):", root.split_for(5))

children = [root.reserve(f"n{i+1}", s) for i, s in enumerate(shares)]
print("root remaining while children live:", root.remaining, "reserved:", root.reserved)

# Children spend less than reserved and are released
children[0].charge(1_200)
children[1].charge(2_000)
children[2].charge(900)
refunds = [root.release(c) for c in children]
print("refunds:", refunds)
print("root remaining for aggregation:", root.remaining, "ledger spent:", ledger.spent)
```

Output:

```text
root remaining after triage: 19500
3-child split: [5525, 5525, 5525]
5-child split (all-or-nothing): []
root remaining while children live: 2925 reserved: 16575
refunds: [4325, 3525, 4625]
root remaining for aggregation: 15400 ledger spent: 4600
```

## 2. Read the arithmetic

- After charging 500 tokens for triage, `root.remaining` is `19,500`.
- `AllocationPolicy.split(19_500, 3)` sets aside 15% (`aggregation_reserve`) for
  the parent's final synthesis call, leaving `int(19_500 * 0.85) = 16,575`
  spendable tokens.
- Dividing `16,575` across 3 children gives `[5525, 5525, 5525]`. Each is above
  `min_child_allowance = 4,000`, so the split succeeds.
- Asking for 5 children needs `5 × 4,000 = 20,000` spendable tokens, which
  exceeds `16,575`. Because allocation is **all-or-nothing**, `split_for(5)`
  returns `[]` instead of funding 4 children and silently dropping the 5th.
- While the 3 children are live, `root.reserved` is `16,575` and `root.remaining`
  is `2,925` — the aggregation reserve is protected from sibling spend.
- When the children finish after spending `1,200 + 2,000 + 900 = 4,100` tokens,
  `release()` refunds `[4325, 3525, 4625]` (`12,475` total) back to `root`,
  leaving `15,400` tokens available for aggregation and `ledger.spent == 4,600`.

## 3. Overspend is recorded, never hidden

If a model call returns slightly more tokens than `BudgetedCaller` estimated,
`Allowance.charge()` still records the full usage. `remaining` goes negative and
`allowance.overspend` reports the exact overshoot so reports never hide real
spend.

Next: [02 · Triage & stop guards](triage-guards.md).
