import torch
import random
from treys import Deck
from rich.console import Console

console = Console()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")



#AI Bot
class PokerBot:
    def __init__(self):
        self.deck = Deck()
    def act(self, to_call):
        action = random.choice([0, 1, 2])

        if action == 0:
            return "fold", 0
        elif action == 1:
            return "call", to_call
        else:
            bet = to_call * 1.5
            return "raise", bet


#Game
class PokerGame:
    def __init__(self):
        self.bot = PokerBot()

    def play_hand(self):

        pot = 0
        to_call = 0

        for street in ["Flop", "Turn", "River"]:
            if street == "Flop":
                pot, to_call = self.betting_round(pot, to_call)
            elif street == "Turn":
                pot, to_call = self.betting_round(pot, to_call)
            elif street == "River":
                pot, to_call = self.betting_round(pot, to_call)

            # Bot response
            bot_action, bot_bet = self.bot.act(pot)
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



    def betting_round(self, pot, to_call):
        # Opponent action
        console.print("\nOpponent action:")
        console.print("0 = FOLD, 1 = CALL, 2 = RAISE")
        opp_move = int(input("Enter opponent action (0/1/2): "))

        if opp_move == 0:
            console.print(f"\nGame Over. AI Player Wins. Pot Size of", pot)
            return pot, to_call
        elif opp_move == 1:
            pot += to_call
        elif opp_move == 2:
            bet_size = float(input("Enter bet size: "))
            to_call = bet_size
            pot += to_call

        return pot, to_call


def main():
    game = PokerGame()
    game.play_hand()

if __name__ == "__main__":
    main()
