# FantasyNameGenerator

A command line Fantasy Name Generator built on Python with Pytorch. It learns patterns from a dataset of 512 fantasy names and then uses those patterns to generate 20 names per run.

# Sample output

```
Dannunul
Vuggasouth
Meivoaed
Kaisuthonage
Ratuelaris
Mareulkygrauvath
Nseurorr
Ggriiarorirukaryaeienatiaothaeiathorel
Daeiserovokagaredduauv
Maran
Hodoaeitokh
Veiaelaurat
Vuluulakael
Rolouathar
Vaerath
Vunienuvaesathoat
Thunorip
Minel
Ganninenn
Maerolarenuusaeth
```

# How it Works

The generator uses a character bigram model. It reads through the 512 names in names.txt and counts how often each letter follows after the other. Take the name "Varruk" for example, it features and "r" to "r" and an "r" to "u" transition. 

The counts are stored in a Pytorch tensor. When generating a name, the program uses 'torch.multinomial' to pick the next letter, giving more common transitions a higher chance. A period marks the beginning and end of each name.

Because the model only remembers the previous letter, it can learn common letter pairs and transitions but can also create unusual names like "Daeiserovokagaredduauv" or "Ggriiarorirukaryaeienatiaothaeiathorel" from the sample output.

# How to run

With Python installed, open a terminal in the project folder and run:

```bash
python -m pip install torch
python nameGenerator.py
```

Each run of the program will result in a different batch of 20 names being created.
