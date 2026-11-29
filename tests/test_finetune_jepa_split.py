import hashlib
import tempfile
import unittest
from pathlib import Path

from poumgpt.finetune_jepa import lire_paires, repartir_conversations


class ConversationSplitTests(unittest.TestCase):
    def test_partitions_are_stable_and_disjoint_by_conversation(self):
        exemples = [
            (None, None, None, None, str(i), hashlib.sha256(f"conv-{i}".encode()).hexdigest())
            for i in range(2_000)
        ]
        partitions_a, groupes_a = repartir_conversations(exemples)
        partitions_b, groupes_b = repartir_conversations(exemples)

        self.assertEqual(partitions_a, partitions_b)
        self.assertEqual(groupes_a, groupes_b)
        self.assertEqual(set.union(*groupes_a.values()), {exemple[5] for exemple in exemples})
        self.assertFalse(groupes_a["entrainement"] & groupes_a["validation"])
        self.assertFalse(groupes_a["entrainement"] & groupes_a["test"])
        self.assertFalse(groupes_a["validation"] & groupes_a["test"])

    def test_all_turns_from_a_conversation_share_one_id(self):
        premiere_conversation = "".join(
            f"user: question {i}\nassistant: réponse {i}\n"
            for i in range(19)
        )
        texte = (
            premiere_conversation
            + "\n\nuser: autre question\nassistant: autre réponse\n\n"
        )
        with tempfile.TemporaryDirectory() as repertoire:
            chemin = Path(repertoire) / "dialogues.txt"
            chemin.write_text(texte, encoding="utf-8")
            paires = lire_paires(chemin)

        self.assertEqual(len(paires), 20)
        self.assertTrue(all(paire[2] == paires[0][2] for paire in paires[:19]))
        self.assertNotEqual(paires[0][2], paires[19][2])


if __name__ == "__main__":
    unittest.main()
