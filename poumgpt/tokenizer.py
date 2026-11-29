class CharacterTokenizer:
    def __init__(self, alphabet):
        self.alphabet = list(alphabet)
        self.vers_id = {car: i for i, car in enumerate(self.alphabet)}
        self.vers_car = {i: car for i, car in enumerate(self.alphabet)}

    @classmethod
    def depuis_texte(cls, texte):
        return cls(sorted(set(texte)))

    def encoder(self, texte):
        # Ignore les caractères absents du vocabulaire appris.
        return [self.vers_id[c] for c in texte if c in self.vers_id]

    def decoder(self, identifiants):
        return "".join(self.vers_car[i] for i in identifiants)
