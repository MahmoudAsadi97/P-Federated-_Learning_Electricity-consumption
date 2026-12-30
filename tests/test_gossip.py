"""The merge rule of gossip and hybrid, and the number of models that travel."""
import torch

from netload.gossip import average, draw_pairs, merge, merge_pairs


def models(*numbers):
    """Models with one weight each, so that averages can be checked by hand."""
    return [{"w": torch.tensor([float(number)])} for number in numbers]


def numbers(merged):
    return [model["w"].item() for model in merged]


def test_both_nodes_of_a_pair_get_the_average():
    assert numbers(merge_pairs(models(0, 10, 20, 60), [(0, 3), (2, 1)])) == [30, 15, 15, 30]
    assert numbers(merge_pairs(models(0, 10, 20), [(0, 2)])) == [10, 10, 10]        # node 1 has no peer: unchanged
    assert average(models(0, 10, 20, 60))["w"].item() == 22.5                       # the mean of the network stays


def test_every_node_has_exactly_one_peer_and_the_seed_fixes_the_pairs():
    pairs = draw_pairs(160, seed=1, server_round=7)
    assert sorted(node for pair in pairs for node in pair) == list(range(160))
    assert pairs == draw_pairs(160, 1, 7) and pairs != draw_pairs(160, 1, 8) and pairs != draw_pairs(160, 2, 7)


def test_hybrid_adds_a_full_average_every_10_rounds_and_the_transfers_are_counted():
    def after(method, server_round):
        settings = {"method": method, "seed": 1, "average-every": 10}
        merged, transfers = merge(models(0, 10, 20, 60), settings, server_round)
        return len(set(numbers(merged))), sum(numbers(merged)), transfers

    assert after("gossip", 10) == (2, 90, 4)              # 2 pairs; every node sends 1 model
    assert after("hybrid", 9) == (2, 90, 4)
    assert after("hybrid", 10) == (1, 90, 4 + 8)          # one model for all; 4 to the server and 4 back
    assert after("fedavg-plain", 1) == (1, 90, 8)
