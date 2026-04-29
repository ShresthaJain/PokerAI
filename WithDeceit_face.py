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
from pathlib import Path
import cv2
import tkinter as tk
import queue
import sys
import os
import termios
import tty

WORK_DIR = Path("/Users/shres/openface_output")

class CameraManager:
    def __init__(self, index):
        #self.cap = cv2.VideoCapture(index)
        self.cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        if not self.cap.isOpened():
            raise RuntimeError(f"Camera {index} failed to open")

    def read(self):
        ret, frame = self.cap.read()
        if not ret:
            raise RuntimeError("Camera read failed")
        return frame

    def release(self):
        self.cap.release() 

class RealtimeRollingApp:
    def __init__(self, poll_interval: float = 1.0):
        self.poll_interval = poll_interval
        self._stop_event = threading.Event()
        self._poll_thread: threading.Thread | None = None
        self.latest_probability = 0.5      # ← shared state
        self.latest_prediction = None
        self.paused = False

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
    def __init__(self):
        self.node_map = {}
        self.num_actions = 3
        self.alpha = 1.5
        self.beta = 0.5
        self.gamma = 2.0
        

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

input_queue = queue.Queue()
_input_thread_running = True
game_over_event = threading.Event()

def input_worker():
    fd = sys.stdin.fileno()
    old_settings = termios.tcgetattr(fd)
    
    try:
        # Put terminal in raw mode so we own every keypress
        tty.setraw(fd)
        buf = ""
        while _input_thread_running:
            try:
                ch = sys.stdin.read(1)
                if ch in ('\r', '\n'):
                    # Enter pressed — submit the buffer
                    stripped = buf.strip()
                    buf = ""
                    # Echo a newline since raw mode suppresses it
                    sys.stdout.write('\r\n')
                    sys.stdout.flush()
                    if stripped:
                        input_queue.put(stripped)
                elif ch == '\x7f':  # Backspace
                    if buf:
                        buf = buf[:-1]
                        sys.stdout.write('\b \b')
                        sys.stdout.flush()
                elif ch == '\x03':  # Ctrl+C
                    raise KeyboardInterrupt
                else:
                    buf += ch
                    # Echo the character manually (raw mode suppresses echo)
                    sys.stdout.write(ch)
                    sys.stdout.flush()
            except OSError:
                break
    finally:
        termios.tcsetattr(fd, termios.TCSADRAIN, old_settings)
def safe_input(prompt=""):
    sys.stdout.write(prompt)
    sys.stdout.flush()
    while True:
        try:
            val = input_queue.get(timeout=0.05)
            return val
        except queue.Empty:
            continue
capture_request_queue = queue.Queue()   # game thread → main thread
capture_result_queue  = queue.Queue()   # main thread → game thread

def request_capture(num_expected, window_name):
    """Called from game thread — asks main thread to do the cv2 work."""
    capture_request_queue.put((num_expected, window_name))
    return capture_result_queue.get()   # blocks until main thread responds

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
                utilities += win * pot * .02 * 1.0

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

# card_gen = corner_mb_test.cameraCodeOutput()

#Game
class PokerGame:
    def __init__(self, rr_app: RealtimeRollingApp, cam_card: CameraManager):
        self.deck = Deck()
        self.evaluator = Evaluator()
        self.bot = PokerBot()
        self.rr_app = rr_app
        self.cam_card = cam_card

    def betting_round(self, pot, to_call, last_action, last_bet):
        console.print("\nOpponent action:")
        console.print("0 = FOLD, 1 = CALL, 2 = RAISE")
        opp_move_raw = safe_input("Enter opponent action (0/1/2): ")
        try:
            opp_move = int(opp_move_raw)
            if opp_move not in (0, 1, 2):
                raise ValueError
        except ValueError:
            console.print("Invalid input, try again.")
            # loop or default — up to you

        if opp_move == 0:
            console.print(f"Game Over. AI Player Wins. Pot Size of {pot}")
            raise GameOver()
        elif opp_move == 1:
            last_action = 1
            last_bet = to_call
            pot += to_call          # opponent puts in to_call to match
        elif opp_move == 2:
            bet_size = float(safe_input("Min Bet Size = 5. Enter bet size: "))
            if bet_size < 5:
                bet_size = 5        # enforce minimum
            last_action = 2
            last_bet = bet_size
            pot += bet_size         # opponent puts in their raise amount
            to_call = bet_size      # AI must now match this

        return pot, to_call, last_action, last_bet

    def play_hand(self, private, community):
        board = []
        pot = 0
        to_call = 0
        last_action = 1
        last_bet = 0

        try:
            for street in ["Flop", "Turn", "River"]:
                if street == "Flop":
                    board = community
                    pot, to_call, last_action, last_bet = self.betting_round(pot, 2, last_action, last_bet)
                elif street == "Turn":
                    realtime_rolling.pause()
                    new_card = request_capture(1, "Turn Card")
                    realtime_rolling.resume()
                    rank, suit = new_card[0]
                    if rank == "10": rank = "T"
                    board.append(Card.new(rank + suit_map[suit]))
                    pot, to_call, last_action, last_bet = self.betting_round(pot, to_call, last_action, last_bet)
                elif street == "River":
                    realtime_rolling.pause()
                    new_card = request_capture(1, "River Card")
                    realtime_rolling.resume()
                    rank, suit = new_card[0]
                    if rank == "10": rank = "T"
                    board.append(Card.new(rank + suit_map[suit]))
                    pot, to_call, last_action, last_bet = self.betting_round(pot, to_call, last_action, last_bet)

                pb = self.rr_app.latest_probability
                bot_action, bot_bet = self.bot.act(private, board, pot, to_call, last_action, last_bet, pb)

                if bot_action == "fold":
                    console.print(f"Game Over. AI Folds. Pot Size of {pot}")
                    game_over_event.set()
                    return
                elif bot_action == "call":
                    pot += to_call
                    console.print(f"AI Calls. Pot Size of {pot}")
                elif bot_action == "raise":
                    raise_amount = to_call * 1.5
                    pot += raise_amount         # bot puts in its raise
                    to_call = raise_amount      # opponent must now match
                    console.print(f"AI Raises. Bet Size of {raise_amount} Pot Size of {pot}")
                    pot, to_call, last_action, last_bet = self.betting_round(pot, to_call, last_action, last_bet)
                    pb = self.rr_app.latest_probability
                    bot_action, bot_bet = self.bot.act(private, board, pot, to_call, last_action, last_bet, pb)
                    if bot_action == "fold":
                        console.print(f"Game Over. AI Folds. Pot Size of {pot}")
                        game_over_event.set()
                        return
                    elif bot_action in ("call", "raise"):
                        pot += to_call          # bot calls the opponent's re-raise
                        console.print(f"AI Calls. Pot Size of {pot}")
                    elif bot_action in ("call", "raise"):
                        pot += to_call
                        console.print(f"AI Calls. Pot Size of {pot}")

        except GameOver:
            game_over_event.set()
            return


class GameOver(Exception):
    pass

    

def capture_cards(camera: CameraManager, num_expected, window_name="Webcam"):
    community_cards = None

    while True:
        frame = camera.read()
        display = frame.copy()

        if community_cards is not None:
            # Show detections on the confirmed frame
            for i, (rank, suit) in enumerate(community_cards):
                label = f"{rank} of {suit}"
                cv2.putText(display, label, (10, 30 + i * 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.9, (0, 255, 0), 2)
            cv2.putText(display, "SPACE=confirm  R=retry", (10, display.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)
        else:
            cv2.putText(display, "SPACE=capture  Q=quit", (10, display.shape[0] - 10),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 0), 2)

        cv2.imshow(window_name, display)
        key = cv2.waitKey(1) & 0xFF

        if key == ord("q"):
            cv2.destroyWindow(window_name)
            return community_cards

        if key == ord("r"):
            community_cards = None  # reset, try again

        if key == 32:  # SPACE
            if community_cards is not None:
                # Second SPACE confirms
                cv2.destroyWindow(window_name)
                return community_cards

            detections = corner_mb_test.detect_card_rectangles(frame)

            if len(detections) == 0:
                cv2.putText(display, "No cards detected!", (10, 60),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
                continue

            detections = detections[:num_expected]
            community_cards = []

            for det in detections:
                full_card = det["warp"]
                card_tuple, _, _, _ = corner_mb_test.predict_card_bgr(full_card)
                community_cards.append(card_tuple)

                pts = np.int32(det["contour"]).reshape(-1, 1, 2)
                cv2.polylines(display, [pts], True, (0, 255, 0), 2)

                rank, suit = card_tuple
                flat_pts = pts.reshape(-1, 2)
                x, y = int(flat_pts[0][0]), int(flat_pts[0][1])
                cv2.putText(display, f"{rank} of {suit}", (x, y - 10),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

            cv2.imshow(window_name, display)

def main():
    global _input_thread_running

    WORK_DIR.mkdir(parents=True, exist_ok=True)
    rr_app = RealtimeRollingApp(poll_interval=1.0)
    cam_card = CameraManager(0)
    #face_cam = CameraManager(1)

    # Initial card capture happens before game starts — still on main thread, fine
    private_cards  = capture_cards(cam_card, 2, "Private Cards")
    community_cards = capture_cards(cam_card, 3, "Community Cards")


    private, community = [], []
    for rank, suit in private_cards:
        if rank == "10": rank = "T"
        private.append(Card.new(rank + suit_map[suit]))
    for rank, suit in community_cards:
        if rank == "10": rank = "T"
        community.append(Card.new(rank + suit_map[suit]))

    time.sleep(1.5)
    realtime_rolling.start_detector()
    rr_app.start_background()

    game = PokerGame(rr_app, cam_card)

    input_thread = threading.Thread(target=input_worker, daemon=True)
    input_thread.start()

    game_thread = threading.Thread(
        target=game.play_hand,
        args=(private, community),
        daemon=True
    )
    game_thread.start()

    try:
        realtime_rolling.run_display(
            frame_source=None,
            cam_card=cam_card,
            capture_req_q=capture_request_queue,
            capture_res_q=capture_result_queue,
            stop_event=game_over_event
        )
    finally:
        _input_thread_running = False
        os.system("stty sane")   # already there — keep it first
        rr_app.stop()
        cam_card.release()

if __name__ == "__main__":
    main()