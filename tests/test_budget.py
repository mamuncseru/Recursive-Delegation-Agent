import threading

import pytest

from delegator.budget import AllocationPolicy, BudgetError, BudgetLedger
from delegator.journal import Journal
from delegator.models import Usage


# -- policy ---------------------------------------------------------------


def test_policy_rejects_bad_parameters():
    with pytest.raises(ValueError):
        AllocationPolicy(aggregation_reserve=1.0)
    with pytest.raises(ValueError):
        AllocationPolicy(aggregation_reserve=-0.1)
    with pytest.raises(ValueError):
        AllocationPolicy(min_child_allowance=-1)


def test_split_keeps_back_the_aggregation_reserve():
    policy = AllocationPolicy(aggregation_reserve=0.2, min_child_allowance=100)
    shares = policy.split(remaining=1000, n_children=2)
    assert sum(shares) == 800
    assert shares == [400, 400]


def test_split_distributes_the_rounding_remainder():
    policy = AllocationPolicy(aggregation_reserve=0.0, min_child_allowance=1)
    shares = policy.split(remaining=10, n_children=3)
    assert shares == [4, 3, 3]
    assert sum(shares) == 10


def test_split_is_all_or_nothing_when_children_cannot_all_be_funded():
    policy = AllocationPolicy(aggregation_reserve=0.0, min_child_allowance=500)
    assert policy.split(remaining=1400, n_children=3) == []
    assert policy.split(remaining=1500, n_children=3) == [500, 500, 500]


def test_split_of_zero_children_is_empty():
    assert AllocationPolicy().split(remaining=100_000, n_children=0) == []


# -- ledger basics --------------------------------------------------------


def test_ledger_rejects_negative_total():
    with pytest.raises(ValueError):
        BudgetLedger(total=-1)


def test_root_allowance_is_the_whole_pool_and_issued_once():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")
    assert root.limit == 1000
    assert root.remaining == 1000
    assert root.parent is None
    with pytest.raises(BudgetError):
        ledger.root_allowance("n0b")


def test_charging_reduces_both_node_and_ledger():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")

    root.charge(Usage(input_tokens=100, output_tokens=50))
    assert root.spent_self == 150
    assert root.remaining == 850
    assert ledger.spent == 150
    assert ledger.remaining == 850
    assert ledger.utilisation == pytest.approx(0.15)


def test_charge_accepts_a_raw_token_count():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")
    assert root.charge(200) == 800


def test_charge_rejects_negative_amounts():
    root = BudgetLedger(total=1000).root_allowance("n0")
    with pytest.raises(BudgetError):
        root.charge(-5)


def test_utilisation_of_empty_ledger_is_zero():
    assert BudgetLedger(total=0).utilisation == 0.0


# -- reservations ---------------------------------------------------------


def test_reservation_removes_tokens_from_the_parent_pool_immediately():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")

    child = root.reserve("n1", 400)
    assert child.limit == 400
    assert root.reserved == 400
    assert root.remaining == 600
    # Reserving is not spending — the global pool is untouched until a charge.
    assert ledger.spent == 0


def test_a_greedy_sibling_cannot_reach_into_another_reservation():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")
    greedy = root.reserve("n1", 500)
    root.reserve("n2", 500)

    greedy.charge(500)
    assert greedy.remaining == 0
    assert not greedy.can_afford(1)
    # The sibling's 500 is still intact.
    assert ledger.spent == 500


def test_cannot_reserve_more_than_remains():
    root = BudgetLedger(total=1000).root_allowance("n0")
    root.reserve("n1", 700)
    with pytest.raises(BudgetError, match="cannot reserve"):
        root.reserve("n2", 400)


def test_cannot_reserve_a_negative_amount():
    root = BudgetLedger(total=1000).root_allowance("n0")
    with pytest.raises(BudgetError):
        root.reserve("n1", -1)


def test_release_refunds_the_unspent_remainder():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")

    child = root.reserve("n1", 400)
    child.charge(120)
    refund = root.release(child)

    assert refund == 280
    assert child.closed
    assert root.reserved == 0
    assert root.remaining == 1000 - 120
    assert ledger.spent == 120


def test_release_is_idempotent():
    root = BudgetLedger(total=1000).root_allowance("n0")
    child = root.reserve("n1", 400)
    child.charge(100)

    assert root.release(child) == 300
    assert root.release(child) == 0
    assert root.remaining == 900


def test_release_rejects_a_foreign_child():
    root = BudgetLedger(total=1000).root_allowance("n0")
    a = root.reserve("n1", 200)
    b = root.reserve("n2", 200)
    grandchild = b.reserve("n3", 100)

    with pytest.raises(BudgetError, match="not a child"):
        a.release(grandchild)


def test_a_released_allowance_cannot_be_used_again():
    root = BudgetLedger(total=1000).root_allowance("n0")
    child = root.reserve("n1", 400)
    root.release(child)

    with pytest.raises(BudgetError, match="already released"):
        child.charge(1)
    with pytest.raises(BudgetError, match="already released"):
        child.reserve("n2", 10)


# -- nesting --------------------------------------------------------------


def test_grandchild_spend_rolls_up_through_the_tree():
    ledger = BudgetLedger(total=10_000)
    root = ledger.root_allowance("n0")
    child = root.reserve("n1", 6_000)
    grandchild = child.reserve("n2", 3_000)

    grandchild.charge(1_000)
    child.charge(500)

    assert grandchild.subtree_spent == 1_000
    assert child.subtree_spent == 1_500
    assert root.subtree_spent == 1_500
    assert ledger.spent == 1_500
    # The root still sees the full 6_000 as lent out until the child returns.
    assert root.remaining == 4_000

    child.release(grandchild)
    root.release(child)
    assert root.remaining == 10_000 - 1_500


def test_refunds_cascade_so_a_later_sibling_can_use_them():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")

    first = root.reserve("n1", 900)
    first.charge(100)
    root.release(first)

    # 800 came back, so a big second child is now affordable.
    second = root.reserve("n2", 800)
    assert second.limit == 800
    assert root.remaining == 100


# -- overspend and exhaustion ---------------------------------------------


def test_overspend_is_recorded_not_hidden():
    ledger = BudgetLedger(total=1000)
    root = ledger.root_allowance("n0")
    child = root.reserve("n1", 100)

    child.charge(250)
    assert child.remaining == -150
    assert child.overspend == 150
    assert ledger.spent == 250

    # The parent absorbs the overshoot when the child is released.
    root.release(child)
    assert root.remaining == 750


def test_can_solve_uses_the_policy_floor():
    policy = AllocationPolicy(solve_floor=500)
    ledger = BudgetLedger(total=1000, policy=policy)
    root = ledger.root_allowance("n0")

    assert root.can_solve()
    root.charge(600)
    assert not root.can_solve()
    assert ledger.exhausted


def test_split_for_reads_the_live_remaining():
    policy = AllocationPolicy(aggregation_reserve=0.0, min_child_allowance=100)
    ledger = BudgetLedger(total=1000, policy=policy)
    root = ledger.root_allowance("n0")

    assert root.split_for(2) == [500, 500]

    # Exactly on the floor: 200 left still funds two 100-token children.
    root.charge(800)
    assert root.split_for(2) == [100, 100]

    # A token below it, and the split fails rather than underfunding a child.
    root.charge(1)
    assert root.split_for(2) == []


# -- journal + concurrency ------------------------------------------------


def test_budget_events_reach_the_journal():
    journal = Journal("r1")
    ledger = BudgetLedger(total=1000, journal=journal)
    root = ledger.root_allowance("n0")
    child = root.reserve("n1", 400)
    child.charge(100)
    root.release(child)

    assert [e["event"] for e in journal.events] == [
        "budget_reserved", "budget_charged", "budget_released",
    ]
    assert journal.events[0]["amount"] == 400
    assert journal.events[1]["remaining"] == 900
    assert journal.events[2]["amount"] == 300
    assert journal.events[2]["used"] == 100


def test_concurrent_children_never_exceed_the_pool():
    ledger = BudgetLedger(total=10_000)
    root = ledger.root_allowance("n0")
    children = [root.reserve(f"n{i}", 1_000) for i in range(10)]

    def burn(allowance):
        for _ in range(20):
            allowance.charge(50)

    threads = [threading.Thread(target=burn, args=(c,)) for c in children]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    assert ledger.spent == 10_000
    assert ledger.remaining == 0
    for child in children:
        assert child.spent_self == 1_000
        assert child.remaining == 0


def test_concurrent_reservations_cannot_oversubscribe():
    ledger = BudgetLedger(total=1_000)
    root = ledger.root_allowance("n0")
    granted: list[int] = []
    lock = threading.Lock()

    def grab(i):
        try:
            child = root.reserve(f"n{i}", 300)
        except BudgetError:
            return
        with lock:
            granted.append(child.limit)

    threads = [threading.Thread(target=grab, args=(i,)) for i in range(20)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    # 1000 / 300 -> at most three reservations can be granted.
    assert len(granted) == 3
    assert sum(granted) == 900
    assert root.remaining == 100
