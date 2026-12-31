import csv
import tempfile
import unittest
from types import SimpleNamespace
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from training.general_scenarios import SCENARIOS, make_general_scenario, numeric_team_objective, scenario_outcome, suitability
from training.evaluate_general import evaluate
from training.train_declarer_cardplay import train
from tests.test_bounded_training import arguments
from whist_ai.engine import WhistGame
from whist_ai.model import PolicyNetwork, load_training_checkpoint, save_checkpoint
from whist_ai.policies import RulePolicy
from whist_ai.simulator import GameController


class GeneralScenariosTests(unittest.TestCase):
    def test_numeric_team_tricks_reward_tracks_own_side_not_contract(self):
        game = SimpleNamespace(phase="complete", current_bid=7, declarer=0, partner_player=1,
                               tricks_won=[0, 0, 13, 0])
        for count in range(14):
            game.tricks_won = [count, 0, 13 - count, 0]
            for bid in range(7, 14):
                game.current_bid = bid
                for seat, role in ((0, "declarer"), (1, "partner")):
                    reward, success, own = numeric_team_objective(game, seat, role)
                    self.assertEqual((reward, success, own), (count - 6.5, int(count >= 7), count))
                for seat in (2, 3):
                    reward, success, own = numeric_team_objective(game, seat, "defender")
                    self.assertEqual((reward, success, own), (6.5 - count, int(13 - count >= 7), 13 - count))
        with self.assertRaises(ValueError):
            numeric_team_objective(game, 2, "partner")
        game.current_bid = "sol"
        with self.assertRaises(ValueError):
            numeric_team_objective(game, 0, "declarer")

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_team_tricks_training_starts_fresh_and_resume_checks_objective(self, resource):
        with tempfile.TemporaryDirectory() as root:
            root = Path(root)
            common = dict(curriculum="general", scenario_group="numeric", objective="ppo-batch",
                          reward_target="team-tricks", batch_episodes=2, minibatch_size=16)
            train(arguments(root / "first", episodes=3, **common))
            checkpoint = next((root / "first" / "checkpoints").glob("*final_*.pt"))
            _, data = load_training_checkpoint(checkpoint)
            self.assertEqual(data["config"]["reward_target"], "team-tricks-v1")
            self.assertEqual(len(data["pending_episodes"]), 1)
            with (root / "first" / "metrics.csv").open(newline="", encoding="utf-8") as file:
                rows = list(csv.DictReader(file))
            for row in rows:
                self.assertEqual(float(row["reward"]), int(row["own_team_tricks"]) - 6.5)
                self.assertEqual(int(row["seven_trick_success"]), int(int(row["own_team_tricks"]) >= 7))
            train(arguments(root / "resumed", resume=checkpoint, episodes=1, **common))
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(root / "wrong", resume=checkpoint, episodes=1,
                                curriculum="general", scenario_group="numeric", objective="ppo-batch",
                                batch_episodes=2, minibatch_size=16))
            with self.assertRaisesRegex(ValueError, "start from scratch"):
                train(arguments(root / "warm", init_from=checkpoint, episodes=1, **common))

    def test_nolo_specialist_scenarios_cover_three_declarer_contracts(self):
        pool = tuple(item for item in SCENARIOS if item[0] in ("sol", "ren sol", "bordlaegger") and item[1] == "declarer")
        cases = [make_general_scenario(i, 10000000, "suitable", pool) for i in range(15)]
        self.assertEqual({game.current_bid for game, _, _, _ in cases}, {"sol", "ren sol", "bordlaegger"})
        self.assertTrue(all(role == "declarer" and seat == game.declarer for game, seat, role, _ in cases))
        with self.assertRaises(ValueError):
            make_general_scenario(0, 100, "uniform", ((7, "individual"),))

    def test_suitability_sampling_is_deterministic_and_preserves_uniform_cases(self):
        improved = 0
        for index in range(140):
            uniform = make_general_scenario(index, 10000000)
            sampled = make_general_scenario(index, 10000000, "suitable")
            again = make_general_scenario(index, 10000000, "suitable")
            self.assertEqual((sampled[0].hands, sampled[1:]), (again[0].hands, again[1:]))
            self.assertEqual((sampled[0].current_bid, sampled[2]), SCENARIOS[index % len(SCENARIOS)])
            if index % 5 == 0 or sampled[0].current_bid == "paskrig":
                self.assertEqual((sampled[0].hands, sampled[1:]), (uniform[0].hands, uniform[1:]))
            elif sampled[2] == "declarer":
                a = suitability(sampled[0].hands[sampled[0].declarer], sampled[0].current_bid)
                b = suitability(uniform[0].hands[uniform[0].declarer], uniform[0].current_bid)
                self.assertGreaterEqual(a, b)
                improved += a > b
        self.assertGreater(improved, 0)

    def test_nolo_failure_ends_after_forbidden_trick(self):
        for contract in ("sol", "ren sol", "bordlaegger"):
            game = WhistGame(seed=22)
            game.start_fixed_contract(contract, declarer=0)
            allowed = 1 if contract == "sol" else 0
            with patch.object(game, "_trick_winner", return_value=0):
                for trick in range(allowed + 1):
                    for _ in range(4):
                        seat = game.current_player
                        game.play_card(seat, game.legal_cards(seat)[0])
                    self.assertEqual(game.phase, "complete" if trick == allowed else "play")
            self.assertLess(sum(game.tricks_won), 13)
    def test_all_contracts_and_meaningful_roles_are_covered(self):
        self.assertEqual(len(SCENARIOS), 28)
        found = Counter()
        for index in range(len(SCENARIOS) * 2):
            game, seat, role, deal_seed = make_general_scenario(index, 10000000)
            again, again_seat, again_role, again_seed = make_general_scenario(index, 10000000)
            self.assertEqual((game.hands, seat, role, deal_seed), (again.hands, again_seat, again_role, again_seed))
            found[(game.current_bid, role)] += 1
            if role == "partner":
                self.assertEqual(seat, game.partner_player)
                self.assertNotEqual(seat, game.declarer)
                self.assertIn(game.partner_card, game.hands[seat])
            elif role == "defender":
                self.assertNotIn(seat, {game.declarer, game.partner_player})
            controller = GameController(game, [RulePolicy()] * 4)
            controller.run()
            if game.current_bid in ("sol", "ren sol", "bordlaegger") and game._nolo_failed():
                self.assertLessEqual(sum(game.tricks_won), 13)
            else:
                self.assertEqual(sum(game.tricks_won), 13)
            success, team = scenario_outcome(game, seat, role)
            self.assertIn(success, (0, 1))
            if game.current_bid == "paskrig":
                self.assertIsNone(team)
                self.assertEqual(success, int(game.tricks_won[seat] == min(game.tricks_won)))
        self.assertEqual(set(found), set(SCENARIOS))
        self.assertEqual(set(found.values()), {2})

    def test_four_aces_requires_king_in_normal_declaration(self):
        game = WhistGame(seed=19)
        declarer = game.current_player
        for suit in range(4):
            ace = (suit, 12)
            owner = next(seat for seat, hand in enumerate(game.hands) if ace in hand)
            if owner != declarer:
                replacement = next(card for card in game.hands[declarer] if card[1] != 12)
                game.hands[declarer].remove(replacement)
                game.hands[owner].remove(ace)
                game.hands[declarer].append(ace)
                game.hands[owner].append(replacement)
        game.bid(declarer, 7)
        for _ in range(3):
            game.pass_bid(game.current_player)
        self.assertIsNone(game.trump_suit)
        game.choose_partner_suit(declarer, 1)
        self.assertEqual(game.partner_card, (1, 11))

    def test_player_after_dealer_leads_every_fixed_contract(self):
        for dealer in range(4):
            for contract in (*range(7, 14), "sol", "ren sol", "bordlaegger", "paskrig"):
                game = WhistGame(seed=19, dealer=dealer)
                game.start_fixed_contract(contract, declarer=(dealer + 2) % 4, trump_suit=None if contract == 7 else 0, partner_suit=1)
                self.assertEqual(game.current_player, (dealer + 1) % 4, (dealer, contract))

    def test_player_after_dealer_leads_after_auction(self):
        for contract in (7, "sol", "ren sol", "bordlaegger"):
            game = WhistGame(seed=19, dealer=0)
            game.pass_bid(1)
            declarer = game.current_player
            game.bid(declarer, contract)
            game.pass_bid(game.current_player)
            game.pass_bid(game.current_player)
            if isinstance(contract, int):
                if contract != 7:
                    game.choose_trump(declarer, 0)
                game.choose_partner_suit(declarer, 1)
            self.assertEqual(game.current_player, 1)

    def test_aces_are_low_in_nolo_and_paskrig_and_high_in_numeric(self):
        for contract in ("sol", "ren sol", "bordlaegger", "paskrig", 7):
            game = WhistGame(seed=19, dealer=0)
            game.start_fixed_contract(contract, declarer=0, trump_suit=None if contract == 7 else 1, partner_suit=2)
            game.trick_cards = [(0, (0, 12)), (1, (0, 0)), (2, (2, 5)), (3, (3, 5))]
            self.assertEqual(game._trick_winner(), 0 if contract == 7 else 1, contract)

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_general_training_saves_and_resumes_with_separate_role(self, resource):
        with tempfile.TemporaryDirectory() as root:
            first = Path(root) / "first"
            train(arguments(first, curriculum="general", episodes=2))
            final = next((first / "checkpoints").glob("*final_*.pt"))
            _, data = load_training_checkpoint(final)
            self.assertEqual(data["config"]["bordlaegger_reveal"], "after_opening_lead")
            with self.assertRaisesRegex(ValueError, "overlaps"):
                evaluate(final, 1, 150127, Path(root) / "overlap.csv", Path(root) / "overlap.png")
            self.assertFalse((Path(root) / "overlap.csv").exists())
            self.assertEqual(data["policy_role"], "general_card_play")
            self.assertEqual(data["episode"], 2)
            second = Path(root) / "second"
            train(arguments(second, curriculum="general", resume=final, episodes=1))
            resumed = next((second / "checkpoints").glob("*final_*.pt"))
            self.assertEqual(load_training_checkpoint(resumed)[1]["episode"], 3)
            third = Path(root) / "mixed"
            train(arguments(third, curriculum="general", init_from=final, opponents="mixed", episodes=1))
            warm = next((third / "checkpoints").glob("*final_*.pt"))
            warm_data = load_training_checkpoint(warm)[1]
            self.assertEqual(warm_data["episode"], 1)
            self.assertEqual(warm_data["config"]["opponents"], "mixed")
            self.assertEqual(warm_data["config"]["initialization"]["source_episode"], 2)
            self.assertIn((150000, 128), warm_data["config"]["inherited_deal_ranges"])
            self.assertEqual(warm_data["config"]["initialization"]["optimizer"], "reset")
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(Path(root) / "mismatch", curriculum="general", resume=final, opponents="mixed"))

    @patch("training.train_declarer_cardplay.resource_status", return_value=(70, 40, 10, None))
    def test_league_snapshots_stay_frozen_and_are_verified_on_resume(self, resource):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            opponents = [path / "one.pt", path / "two.pt"]
            for opponent in opponents:
                save_checkpoint(PolicyNetwork(), opponent, policy_role="general_card_play")
            before = [opponent.read_bytes() for opponent in opponents]
            initial = path / "run"
            train(arguments(initial, curriculum="general", opponents="league", league_checkpoints=opponents,
                            init_from=opponents[0], episodes=2))
            final = next((initial / "checkpoints").glob("*final_*.pt"))
            data = load_training_checkpoint(final)[1]
            self.assertEqual(len(data["config"]["league"]), 2)
            self.assertEqual(before, [opponent.read_bytes() for opponent in opponents])
            changed = path / "changed.pt"
            save_checkpoint(PolicyNetwork(), changed, policy_role="general_card_play")
            with self.assertRaisesRegex(ValueError, "configuration"):
                train(arguments(path / "resume", curriculum="general", opponents="league",
                                league_checkpoints=[opponents[0], changed], resume=final, episodes=1))

    @patch("training.evaluate_general._gpu_status", return_value=(40, 10))
    @patch("training.evaluate_general.psutil.virtual_memory")
    def test_paired_evaluation_uses_same_scenarios_and_refuses_overwrite(self, memory, gpu):
        memory.return_value.percent = 70
        with tempfile.TemporaryDirectory() as root:
            path = Path(root)
            checkpoint = path / "model.pt"
            save_checkpoint(PolicyNetwork(), checkpoint, policy_role="general_card_play")
            metrics, graph = path / "eval.csv", path / "eval.png"
            evaluate(checkpoint, len(SCENARIOS), 1000000000, metrics, graph)
            with metrics.open(encoding="utf-8", newline="") as file:
                rows = list(csv.DictReader(file))
            self.assertEqual(len(rows), len(SCENARIOS) * 2)
            for rule, model in zip(rows[::2], rows[1::2]):
                self.assertEqual(rule["policy"], "rule")
                self.assertEqual(model["policy"], "model")
                for key in ("scenario_index", "deal_seed", "contract", "role", "learner_seat", "declarer"):
                    self.assertEqual(rule[key], model[key])
                for row in (rule, model):
                    if row["contract"].isdigit():
                        declarer_tricks = int(row["team_tricks"])
                        expected = 13 - declarer_tricks if row["role"] == "defender" else declarer_tricks
                        self.assertEqual(int(row["own_team_tricks"]), expected)
                        self.assertEqual(int(row["seven_trick_success"]), int(expected >= 7))
                        self.assertEqual(float(row["team_tricks_reward"]), expected - 6.5)
                    else:
                        self.assertEqual(row["own_team_tricks"], "")
            self.assertTrue(graph.exists())
            self.assertTrue((path / "eval_summary.csv").exists())
            with self.assertRaises(FileExistsError):
                evaluate(checkpoint, len(SCENARIOS), 1000000000, metrics, graph)
            tactical_metrics, tactical_graph = path / "tactical.csv", path / "tactical.png"
            evaluate(checkpoint, len(SCENARIOS), 1000000000, tactical_metrics, tactical_graph,
                     baseline="tactical", table_opponents="tactical", scenario_group="numeric")
            with tactical_metrics.open(encoding="utf-8", newline="") as file:
                tactical_rows = list(csv.DictReader(file))
            self.assertTrue(all(row["table_opponents"] == "tactical" for row in tactical_rows))
            self.assertTrue(all(row["policy_name"] == "tactical" for row in tactical_rows if row["policy"] == "rule"))
            self.assertEqual({row["contract"] for row in tactical_rows}, set(map(str, range(7, 14))))
            self.assertTrue(all(int(row["contract_success"]) == 1 - int(row["success"])
                                for row in tactical_rows if row["role"] == "defender"))
            with (path / "tactical_paired.csv").open(newline="", encoding="utf-8") as file:
                paired = list(csv.DictReader(file))
            self.assertEqual(len(paired), 21 * 3)
            self.assertTrue(any(row["n"] == "2" and row["ci95_low"] != "" for row in paired))
