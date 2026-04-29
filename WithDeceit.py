import torch
import random
from treys import Card, Deck, Evaluator
from rich.console import Console
import numpy as np
import os
import pickle
import corner_mb_test
import realtime_rolling as realtime_rolling
import threading
import time
import realtime_rolling as realtime_rolling

class RealtimeRollingApp:
    def __init__(self, poll_interval: float = 1.0):
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self.latest_probability = 0.5      # ← shared state
        self.latest_prediction = None

    def _poll_loop(self):
        while not self._stop_event.is_set():
            prediction, probability = realtime_rolling.get_prob()
            self.latest_prediction = prediction
            self.latest_probability = probability
            self._stop_event.wait(self.poll_interval)

    def start_background(self):
        """Start poll thread only — does NOT call realtime_rolling.run()."""
        self._stop_event.clear()
        self._poll_thread = threading.Thread(
            target=self._poll_loop, daemon=True, name="PollThread"
        )
        self._poll_thread.start()

    def stop(self):
        self._stop_event.set()
        if self._poll_thread and self._poll_thread.is_alive():
            self._poll_thread.join(timeout=2)

console = Console()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
suit_map = {'clubs':'c','diamonds':'d','hearts':'h','spades':'s'}

class Node:
    def __init__(self):
        num_actions = 3
        self.num_actions = num_actions
        self.regret_sum = np.zeros(num_actions)
        self.strategy_sum = np.zeros(num_actions)
        self.strategy = np.ones(num_actions) / num_actions

    def get_strategy(self, reach_prob):
        positive_regrets = np.maximum(self.regret_sum, 0)
        total = positive_regrets.sum()

        if total > 0:
            epsilon = 0.05
            self.strategy = (1 - epsilon) * (positive_regrets / total) + epsilon / self.num_actions
        else:
            self.strategy = np.ones(self.num_actions) / self.num_actions

        self.strategy_sum += reach_prob * self.strategy
        return self.strategy

    def get_avg_strategy(self):
        total = self.strategy_sum.sum()
        if total > 0:
            return self.strategy_sum / total
        return np.ones(self.num_actions) / self.num_actions

class DCFR:
    def __init__(self, save_file = "dcfr_noDeceit.pkl"):
        self.node_map = {}
        self.num_actions = 3
        self.alpha = 1.5
        self.beta = 0.5
        self.gamma = 2.0
        self.save_file = save_file

        self.load()

    def get_node(self, key):
        if key not in self.node_map:
            self.node_map[key] = Node()
        return self.node_map[key]

    def save(self):
        with open(self.save_file, "wb") as f:
            pickle.dump(self.node_map, f)

    def load(self):
        if os.path.exists(self.save_file):
            with open(self.save_file, "rb") as f:
                self.node_map = pickle.load(f)
            print(f"[DCFR] Loaded memory: {len(self.node_map)} states")
        else:
            print("[DCFR] No saved memory found — starting fresh")


    def cfr(self, bot, hand, board, pot, to_call, iteration):
        state = bot.encode_state(hand, board, pot, to_call, 1, 0)
        node = self.get_node(state)
        strategy = node.get_strategy(1)
        action_utils = np.zeros(3)

        for a in range(3): #evaluate each action (counterfactual)
            action_utils[a] = bot.rollout_value(hand, board, pot, to_call, a)

        node_util = np.dot(strategy, action_utils)

        #DCFR Regret update
        for a in range(3):
            regret = action_utils[a] - node_util

            if regret > 0:
                node.regret_sum[a] += (iteration ** self.alpha) * regret
            else:
                node.regret_sum[a] += (iteration ** self.beta) * regret

        self.save()
        return node_util

    def train(self, bot, iterations=1000):
        for t in range(1, iterations + 1):
            deck = Deck()
            hand = deck.draw(2)
            board = deck.draw(random.choice([0, 3, 4, 5]))

            self.cfr(bot, hand, board, 1, 1, t)

            if t % 100 == 0:
                if t % 100 == 0:
                    print(f"[DCFR] Iteration {t} complete")

        self.save()

#AI Bot
class PokerBot:
    def __init__(self):
        self.evaluator = Evaluator()
        self.dcfr = DCFR()

        print("[Train DCFR ...]")
        self.dcfr.train(self, iterations = 1000)

    def encode_state(self, hand, board, pot, to_call, last_action, last_bet):
        #Rough encoding of currnet game state
        features = [
            len(board), pot/100, to_call/100, last_action, last_bet/100
        ]
        #Card ranks
        for c in hand:
            features.append(Card.get_rank_int(c) / 14)

        for c in board:
            features.append(Card.get_rank_int(c)/14)

        while len(features) < 10:
                features.append(0)

        return tuple([round(f, 2) for f in features])

    def rollout_value(self, hand, board, pot, to_call, action, num_samples=100):
        utilities = 0
        known = set(hand + board)

        for _ in range(num_samples):
            deck = Deck()
            deck.cards = [c for c in deck.cards if c not in known]
            opp_hand = deck.draw(2)
            sim_board = board.copy()

            while len(sim_board) < 5:
                sim_board.append(deck.draw(1)[0])

            my_score = self.evaluator.evaluate(sim_board, hand)
            opp_score = self.evaluator.evaluate(sim_board, opp_hand)
            win = 1 if my_score < opp_score else -1

            if action == 1:  # call
                utilities += win * (pot + to_call) * 1.0
            elif action == 2:  # raise
                if random.random() < .03:  # opp folds 30% upon raise
                    utilities += pot * 1.0
                else:
                    utilities += win * (pot + to_call * 1.5) * 1.0
            elif action == 0:  # fold
                utilities += -pot * .5 * 1.0

        return utilities / num_samples

    def act(self, hand, board, pot, to_call, last_action, last_bet, pb):
        state = self.encode_state(hand, board, pot, to_call, last_action, last_bet)

        node = self.dcfr.get_node(state)
        strategy = node.get_avg_strategy()

        action = random.choices([0, 1, 2], weights=strategy)[0]

        #compute thresholds
        L_FC = to_call
        W_FC = pot
        p_FC = L_FC / (L_FC + W_FC + 1e-9)

        L_RC = to_call * 1.5
        W_RC = pot + to_call
        p_RC = L_RC / (L_RC + W_RC + 1e-9)

        if action == 1:
            # Decision override
            if pb < p_FC:
                return "fold", 0
            elif pb > p_RC:
                return "raise", to_call * 1.5
            else:
                return "call", to_call
        else:
            if action == 0:
                return "fold", 0
            elif action == 2:
                return "raise", to_call * 1.5

#Game
class PokerGame:
    def __init__(self, rr_app: RealtimeRollingApp):
        self.deck = Deck()
        self.evaluator = Evaluator()
        self.bot = PokerBot()
        self.rr_app = rr_app

    def play_hand(self, private, community):

        board = []
        pot = 0
        to_call = 2

        last_action = 1 #Default to call/d=check
        last_bet = 0

        for street in ["Flop", "Turn", "River"]:
            if street == "Flop":
                board = community
                pot, to_call, last_action, last_bet = self.betting_round(pot, to_call, last_action, last_bet)
            elif street == "Turn":
                c = corner_mb_test.cameraCodeOutput()
                rank, suit = c
                if rank == "10":
                    rank = "T"
                b = Card.new(rank + suit_map[suit])
                board.append(b)
                pot, to_call, last_action, last_bet = self.betting_round(pot, to_call, last_action, last_bet)
            elif street == "River":
                c = corner_mb_test.cameraCodeOutput()
                rank, suit = c
                if rank == "10":
                    rank = "T"
                b = Card.new(rank + suit_map[suit])
                board.append(b)
                pot, to_call, last_action, last_bet = self.betting_round(pot, to_call, last_action, last_bet)

            # Bot response
            pb = self.rr_app.latest_probability
            
            bot_action, bot_bet = self.bot.act(private, board, pot, to_call, last_action, last_bet, pb)
            if bot_action == "fold":
                console.print(f"\nGame Over. AI Folds. Pot Size of", pot)
                return
            elif bot_action == "call":
                pot += to_call
                console.print(f"\nAI Calls. Pot Size of", pot)
            elif bot_action == "raise":
                pot += bot_bet
                to_call = bot_bet
                console.print(f"\nAI Raises. Bet Size of", bot_bet, "Pot Size of", pot)
                pot, to_call, last_action, last_bet = self.betting_round(pot, to_call, last_action, last_bet)
                # Bot response
                pb = self.rr_app.latest_probability
                bot_action, bot_bet = self.bot.act(private, board, pot, to_call, last_action, last_bet, pb)
                if bot_action == "fold":
                    console.print(f"\nGame Over. AI Folds. Pot Size of", pot)
                    return
                elif bot_action == "call":
                    pot += to_call
                    console.print(f"\nAI Calls. Pot Size of", pot)
                elif bot_action == "raise":
                    pot += to_call
                    console.print(f"\nAI Calls. Pot Size of", pot)


    def betting_round(self, pot, to_call, last_action, last_bet):
        # Opponent action
        console.print("\nOpponent action:")
        console.print("0 = FOLD, 1 = CALL, 2 = RAISE")
        opp_move = int(input("Enter opponent action (0/1/2): "))

        if opp_move == 0:
            console.print(f"\nGame Over. AI Player Wins. Pot Size of", pot)
            return pot, to_call, last_action, last_bet
        elif opp_move == 1:
            last_action = 1
            last_bet = to_call
            pot += to_call
        elif opp_move == 2:
            bet_size = float(input("Min Bet Size = 5. Max Raise is 1.5 times current bet. Enter bet size: "))
            last_action = 2
            last_bet = bet_size
            to_call = bet_size
            pot += to_call

        return pot, to_call, last_action, last_bet


def main():
    realtime_rolling.run() 
    rr_app = RealtimeRollingApp(poll_interval=1.0)
    rr_app.start_background()
    private_cards = corner_mb_test.cameraCodeOutput()
    community_cards = corner_mb_test.cameraCodeOutput()
    private = []
    community = []
    for c in private_cards:
        rank, suit = c
        if rank == "10":
            rank = "T"
        b = Card.new(rank + suit_map[suit])
        private.append(b)
    for c in community_cards:
        rank, suit = c
        if rank == "10":
            rank = "T"
        b = Card.new(rank + suit_map[suit])
        community.append(b)
    game = PokerGame(rr_app)
    game.play_hand(private, community)
    rr_app.stop()
    realtime_rolling.run()

if __name__ == "__main__":
    main()
