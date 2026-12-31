"""Both memories in one life: which memory a visit starts from, where the individuals go, and the paired worlds."""
import torch

from aware_mind.memory import Reader
from aware_mind.semantic import ClaimReader
from aware_mind.together import BLANK, FACTS, PLACE, REVERSED, SCORED, WARM, Copies, Memory, Recall, journey

C = dict(regions=2, warmup=8, new=8, returns=8, after_new=8, after_returns=4)


def readers():
    torch.manual_seed(0)
    a, b = Reader(8, state=16), ClaimReader(8, state=16)
    for m in (a.net[-1], b.out[-1]): torch.nn.init.normal_(m.weight); torch.nn.init.normal_(m.bias)  # anything but blank
    return Recall(a.eval(), b.eval())


def one_meal(place, region, traits, berry=2, outcome=1., visit=0):
    """What learn.live would return for a visit with a single meal, and where it happened."""
    lived = dict(ate=torch.tensor([[berry, 0]]), r=torch.tensor([[outcome, 0.]]))
    where = dict(place=torch.tensor([place]), region=torch.tensor([region]), traits=torch.tensor([traits]), visit=torch.tensor([visit]))
    return where, lived


def ask(recall, memory, place, region, traits, **kw):
    return recall.start(memory, torch.tensor([place]), torch.tensor([region]), torch.tensor([traits]), **kw)


def test_a_visit_starts_from_the_place_then_the_region_then_nothing():
    recall, memory = readers(), Memory(2)
    h, route, says = ask(recall, memory, 0, 0, [0, 1, 0])
    assert int(route) == BLANK and int(says) == 0 and not h.any()
    where, lived = one_meal(0, 0, [0, 1, 0])
    memory.add(where, lived, 0)
    h, route, says = ask(recall, memory, 0, 0, [0, 1, 0])
    assert int(route) == PLACE and int(says) == 2 and h.any()
    h2, route, _ = ask(recall, memory, 1, 0, [0, 0, 1])  # another place of the region
    assert int(route) == FACTS and h2.any() and not torch.equal(h, h2)
    _, route, _ = ask(recall, memory, 9, 1, [0, 1, 0])  # another region: nothing is known there
    assert int(route) == BLANK
    assert int(ask(recall, memory, 0, 0, [0, 1, 0], use_place=False)[1]) == FACTS
    assert int(ask(recall, memory, 1, 0, [0, 0, 1], use_facts=False)[1]) == BLANK


def test_the_wrong_memory_control_reads_another_places_meals():
    recall, memory = readers(), Memory(2)
    memory.add(*one_meal(0, 0, [0, 1, 0], berry=2), 0)
    memory.add(*one_meal(1, 0, [1, 0, 0], berry=3), 1)
    _, route, says = ask(recall, memory, 0, 0, [0, 1, 0], meals_from=torch.tensor([1]))
    assert int(route) == PLACE and int(says) == 3


def test_individuals_side_by_side_do_not_share_memory():
    recall, together, alone = readers(), Memory(4), Memory(2)
    together.add(*one_meal(100, 2, [1, 0, 1], berry=3), 0)  # the second individual: regions 2 and 3
    together.add(*one_meal(0, 0, [1, 0, 1], berry=2), 0)
    alone.add(*one_meal(100, 0, [1, 0, 1], berry=3), 0)
    for place in (100, 101):
        a, ra, sa = ask(recall, together, place, 2, [1, 0, 1])
        b, rb, sb = ask(recall, alone, place, 0, [1, 0, 1])
        assert torch.allclose(a, b) and int(ra) == int(rb) and int(sa) == int(sb) == 3


def test_memory_survives_saving():
    recall, memory = readers(), Memory(2)
    memory.add(*one_meal(0, 0, [0, 1, 0]), 0)
    back = Memory.from_data(memory.data())
    assert torch.equal(ask(recall, memory, 0, 0, [0, 1, 0])[0], ask(recall, back, 0, 0, [0, 1, 0])[0])


def test_the_journey_returns_only_to_places_seen_and_follows_the_rules():
    j = journey(3, C, 5)
    visits = 2 * (8 + 8 + 8 + 8 + 4)
    assert j["place"].shape == (visits, 3) and j["traits"].shape == (visits, 3, 3)
    assert [int((j["phase"][:, 0] == p).sum()) for p in (WARM, SCORED, REVERSED)] == [16, 32, 24]
    for who in range(3):
        seen = set()
        for v in range(visits):
            place, back = int(j["place"][v, who]), bool(j["returned"][v, who])
            assert back == (place in seen)
            assert int(j["region"][v, who]) == who * 2 + (place - who * 2 * 24) // 24
            if seen: assert int(j["other_place"][v, who]) in seen - {place}
            seen.add(place)
        for region in (who * 2, who * 2 + 1):
            at = j["region"][:, who] == region
            assert j["region_visit"][at, who].tolist() == list(range(int(at.sum())))
            # before the reversal one trait decides; after it, the same trait with the berries traded
            for phase, flip in ((SCORED, False), (REVERSED, True)):
                before, now = at & (j["phase"][:, who] == WARM), at & (j["phase"][:, who] == phase)
                trait = [t for t in range(3) if len({(int(a), int(b)) for a, b in zip(j["traits"][before, who, t], j["good"][before, who])}) == 2]
                assert trait
                rule = {int(a): int(b) for a, b in zip(j["traits"][before, who, trait[0]], j["good"][before, who])}
                assert all(int(g) == (5 - rule[int(a)] if flip else rule[int(a)]) for a, g in zip(j["traits"][now, who, trait[0]], j["good"][now, who]))
    assert torch.equal(journey(3, C, 5)["place"], j["place"]) and not torch.equal(journey(3, C, 6)["place"], j["place"])


def test_copies_start_alike():
    w = Copies(torch.tensor([2, 3, 2]), 4, 11)
    obs = w.observe()
    assert w.n == 12 and obs.shape[0] == 12
    for k in ("grid", "pos", "good"):
        x = getattr(w, k).reshape(4, 3, -1)
        assert (x == x[:1]).all()
    assert w.good[:3].tolist() == [2, 3, 2]
    for _ in range(3): obs, r, ate, over = w.step(torch.zeros(12, dtype=torch.long))
    assert obs.shape[0] == 12 and not over


def test_odd_places_keep_their_own_berry_through_a_reversal():
    C_odd = dict(C, odd_one_in=8)
    j = journey(6, C_odd, 5)
    assert not journey(6, C, 5)["odd"].any()
    for who in range(6):
        for region in (who * 2, who * 2 + 1):
            at = j["region"][:, who] == region
            rows = {}
            for v in at.nonzero()[:, 0].tolist():
                rows.setdefault(int(j["place"][v, who]), []).append(v)
            odd = [p for p, vs in rows.items() if j["odd"][vs[0], who]]
            assert len(rows) == 24 and len(odd) == 3  # one in eight of each set of eight
            # one trait, and for each of its values one berry, fits every place that is not odd, before the reversal
            usual = [vs for p, vs in rows.items() if p not in odd]
            before = [(v, j["traits"][v, who].tolist(), int(j["good"][v, who])) for vs in usual for v in vs if j["phase"][v, who] != REVERSED]
            trait = [t for t in range(3) if len({(x[t], g) for _, x, g in before}) == 2]
            assert trait
            rule = {x[trait[0]]: g for _, x, g in before}
            for p, vs in rows.items():
                goods = [int(j["good"][v, who]) for v in vs]
                phases = [int(j["phase"][v, who]) for v in vs]
                value = int(j["traits"][vs[0], who, trait[0]])
                assert all(bool(j["odd"][v, who]) == (p in odd) for v in vs)
                if p in odd:
                    assert len(set(goods)) == 1  # its own, whatever the region does
                    said = 5 - rule[value] if phases[0] == REVERSED else rule[value]
                    assert goods[0] == 5 - said  # the berry the rule did not give it when it was drawn
                else: assert all(g == (5 - rule[value] if ph == REVERSED else rule[value]) for g, ph in zip(goods, phases))
    assert torch.equal(journey(6, C_odd, 5)["good"], j["good"])


def region_with_a_rule(memory, recall):
    """Four places of one region where trait 0 decides: value 0 has berry 2, value 1 has berry 3."""
    for visit, traits in enumerate(([0, 0, 0], [1, 1, 0], [0, 1, 1], [1, 0, 1])):
        memory.add(*one_meal(visit, 0, traits, berry=2 if traits[0] == 0 else 3, visit=visit), visit)


def test_a_place_that_agreed_with_its_region_goes_by_the_region_and_one_that_did_not_by_itself():
    today, new = readers(), readers()
    new.by_agreement = True
    memory = Memory(1)
    region_with_a_rule(memory, new)
    memory.add(*one_meal(10, 0, [0, 0, 1], berry=2, visit=4), 4)  # as its region said
    memory.add(*one_meal(11, 0, [1, 1, 1], berry=2, visit=5), 5)  # the region said 3
    assert int(ask(new, memory, 10, 0, [0, 0, 1])[1]) == FACTS
    _, route, says = ask(new, memory, 11, 0, [1, 1, 1])
    assert int(route) == PLACE and int(says) == 2
    assert int(ask(today, memory, 10, 0, [0, 0, 1])[1]) == PLACE  # today's chooser never leaves a place it knows
    assert int(ask(new, memory, 0, 0, [0, 0, 0])[1]) == PLACE  # the region said nothing when it was first visited
    assert int(ask(new, memory, 10, 0, [0, 0, 1], use_facts=False)[1]) == PLACE
    assert int(ask(new, memory, 11, 0, [1, 1, 1], use_place=False)[1]) == FACTS
    for visit in range(6, 26):  # the region's rule is reversed and new places show it
        traits = [visit % 2, visit // 2 % 2, visit // 4 % 2]
        memory.add(*one_meal(visit + 20, 0, traits, berry=3 if traits[0] == 0 else 2, visit=visit), visit)
    _, route, says = ask(new, memory, 10, 0, [0, 0, 1])
    assert int(route) == FACTS and int(says) == 3  # not what it last showed, but what its region shows now
    _, route, says = ask(new, memory, 11, 0, [1, 1, 1])
    assert int(route) == PLACE and int(says) == 2  # it kept its own


def test_second_study_adds_one_comparison_and_keeps_the_marks():
    import json
    import pathlib
    from aware_mind import chooser_run
    root = pathlib.Path(__file__).resolve().parents[1] / "configs"
    first, second = (json.loads((root / f).read_text()) for f in ("mind_chooser.json", "mind_chooser2.json"))
    assert list(chooser_run.arms_of(first)) == list(chooser_run.ARMS)
    assert list(chooser_run.arms_of(second)) == [*chooser_run.ARMS, "today_new_reader"]
    same = ("seeds", "criteria", "individuals", "regions", "test_seed", "odd_one_in", "half_life", "today_half_life", "warmup", "new", "returns", "after_new", "after_returns")
    assert all(first[k] == second[k] for k in same)
    assert second["practice_seed"] != first["practice_seed"] and second["earlier_fact_reader"] == first["fact_reader"]
