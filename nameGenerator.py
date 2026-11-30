from pathlib import Path
import torch
import random

#Turning names into letter counts
path = Path(__file__).with_name("names.txt")
lines = path.read_text(encoding="utf-8").splitlines()
names = sorted({line.strip().lower() for line in lines if line.strip()})
random.Random(42).shuffle(names)
split = int(len(names) * 0.8) #splitting aside about 20% of the names for evaluation
train_names = names[:split]
test_names = names[split:]

alphabet = ".abcdefghijklmnopqrstuvwxyz"
letter_id = {letter: i for i, letter in enumerate(alphabet)}
counts = torch.zeros((len(alphabet), len(alphabet)), dtype=torch.long)

for name in train_names:
    letters = "." + name + "."
    for current, following in zip(letters, letters[1:]):
        counts[letter_id[current], letter_id[following]] +=1 #this is the line that does the training

print(f"Loaded {len(names)} unique names")
print(f"Times k follows k: {counts[letter_id['k'], letter_id['k']].item()}")


#function for generating the name proper
def generate_Name():
    current = letter_id["."]
    letters = []

    while True:
        weights = counts[current].float()
        next_id = torch.multinomial(weights, num_samples=1).item()
        letter = alphabet[next_id]

        if letter == ".":
            return "".join(letters).capitalize()

        letters.append(letter)
        current = next_id

torch.manual_seed(42) #42 can be a different number for a different repeatable batch

min_length = 4
printed = 0

while printed < 20:
    name = generate_Name()
    if len(name) >= min_length:
        print(name)
        printed += 1

