import time

from rich.align import Align
from rich.console import Console, Group
from rich.layout import Layout
from rich.live import Live
from rich.panel import Panel
from rich.prompt import Prompt
from rich.table import Table
from rich.text import Text
from rich.theme import Theme


THEME = Theme({
    "accent": "bold #FF8A52",
    "user": "bold #63D2FF",
    "assistant": "bold #FFAD70",
    "muted": "dim",
    "success": "bold #77DDAA",
})

PIXEL_COLORS = {
    "W": "white",
    "P": "#FF9BB5",
    "B": "#28202A",
    "O": "#FF8A32",
    "G": "#70C878",
    "R": "#FF647C",
}

IDLE = [
    "..WW...WW...",
    "..WP...PW...",
    "..WW...WW...",
    "...WWWWWW...",
    "..WWBWWBWW..",
    "..WWWWRRWW..",
    "...WWWWWW...",
    "....WWWW....",
    "...WW..WW.G.",
    "..WWW..WWW.O",
]

JUMPS = [
    [
        "..WW...WW...",
        "..WP...PW...",
        "..WW...WW...",
        "...WWWWWW...",
        "..WWBWWBWW..",
        "..WWWWRRWW..",
        "...WWWWWW...",
        "....WWWW....",
        "...WW..WW.G.",
        "..WWW..WWW.O",
    ],
    [
        "..WW...WW...",
        "..WP...PW...",
        "..WW...WW...",
        "...WWWWWW...",
        "..WWBWWBWW..",
        "..WWWWRRWW..",
        "...WWWWWW...",
        "....WWWW....",
        "....WWWW.G..",
        "...WW..WW.O.",
    ],
    [
        "..WW...WW...",
        "..WP...PW...",
        "..WW...WW...",
        "...WWWWWW...",
        "..WWBWWBWW..",
        "..WWWWRRWW..",
        "...WWWWWW...",
        "....WWWW....",
        "...WW..WW.G.",
        "...WW..WW.O.",
    ],
    [
        "..WW...WW...",
        "..WP...PW...",
        "..WW...WW...",
        "...WWWWWW...",
        "..WWBWWBWW..",
        "..WWWWRRWW..",
        "...WWWWWW...",
        "....WWWW....",
        "....WWWW.G..",
        "...WW..WW.O.",
    ],
]

EATING = [
    [
        "..WW...WW...",
        "..WP...PW...",
        "..WW...WW...",
        "...WWWWWW...",
        "..WWBWWBWW..",
        "..WWWWRRWWO.",
        "...WWWWWW.O.",
        "....WWWW..G.",
        "...WW..WW...",
        "..WWW..WWW..",
    ],
    [
        "..WW...WW...",
        "..WP...PW...",
        "..WW...WW...",
        "...WWWWWW...",
        "..WWBWWBWW..",
        "..WWWWRRWWO.",
        "...WWWWWW...",
        "....WWWW....",
        "...WW..WW.G.",
        "..WWW..WWW.O",
    ],
]


class TerminalUI:
    """Affichage permanent de PoumGPT, de la conversation et des statistiques."""

    def __init__(self):
        self.console = Console(theme=THEME)
        self.live = None
        self.messages = []
        self.device = "?"
        self.context_size = 0
        self.context_unit = "caractères-tokens"
        self.model_label = "modèle local"
        self.conversation_file = "conversation.json"
        self.status = "Prêt"
        self.frame = IDLE
        self.stats = {
            "messages": 0,
            "conversation": 0,
            "transmis": 0,
            "generes": 0,
            "coupes": 0,
            "inconnus": 0,
        }

    def _pixel_art(self, lignes):
        # Deux colonnes par pixel donnent un dessin compact et lisible.
        art = Text()
        for ligne in lignes:
            for pixel in ligne:
                if pixel == ".":
                    art.append("  ")
                else:
                    art.append("██", style=PIXEL_COLORS[pixel])
            art.append("\n")
        return art

    def _render_chat(self):
        contenus = []
        visibles = [m for m in self.messages if m.get("role") != "system"][-8:]

        if not visibles:
            contenus.append(Text("Écris un message pour commencer.", style="muted"))

        for message in visibles:
            role = message.get("role", "assistant")
            if role == "user":
                label = Text("Vous\n", style="user")
            elif role == "debug":
                label = Text("Inspection du contexte\n", style="muted")
            else:
                label = Text("PoumGPT\n", style="assistant")
            body = Text(message.get("content", ""))
            contenus.append(Group(label, body))

        return Panel(
            Group(*contenus),
            title="[accent]Conversation[/accent]",
            border_style="cyan",
            padding=(1, 2),
        )

    def _render_mascot(self):
        contenu = Group(
            Align.center(self._pixel_art(self.frame)),
            Align.center(Text(self.status, style="muted")),
        )
        return Panel(
            contenu,
            title="[accent]PoumGPT[/accent]",
            border_style="accent",
            padding=(0, 1),
        )

    def _render_stats(self):
        table = Table.grid(padding=(0, 1))
        table.add_column(style="muted")
        table.add_column(justify="right")
        table.add_row("Appareil", self.device)
        table.add_row("Contexte", f"{self.context_size} {self.context_unit}")
        table.add_row("Messages", str(self.stats["messages"]))
        if self.context_unit == "tokens":
            table.add_row("Prompt envoyé", str(self.stats["transmis"]))
            table.add_row("Tokens générés", str(self.stats["generes"]))
        else:
            table.add_row("Historique", str(self.stats["conversation"]))
            table.add_row("Transmis", str(self.stats["transmis"]))
            table.add_row("Écartés", str(self.stats["coupes"]))
            table.add_row("Inconnus", str(self.stats["inconnus"]))
        return Panel(
            table,
            title="[accent]Stats[/accent]",
            border_style="dim",
            padding=(0, 1),
        )

    def render(self):
        root = Layout()
        root.split_column(
            Layout(
                Panel(
                    Text(f"◆  POUMGPT  ·  {self.model_label}", style="bold #FF8A52"),
                    border_style="accent",
                    padding=(0, 1),
                ),
                name="header",
                size=3,
            ),
            Layout(name="body"),
            Layout(
                Panel(
                    Text("/prompt  voir le contexte    /stats  statistiques    /reset  effacer    /quitter  fermer", style="muted"),
                    border_style="dim",
                    padding=(0, 1),
                ),
                name="footer",
                size=3,
            ),
        )
        root["body"].split_row(
            Layout(self._render_chat(), name="chat", ratio=4),
            Layout(name="side", size=30),
        )
        root["side"].split_column(
            Layout(self._render_mascot(), name="mascot", size=14),
            Layout(self._render_stats(), name="stats"),
        )
        return root

    def _refresh(self):
        if self.live is not None:
            self.live.update(self.render(), refresh=True)

    def start(
        self,
        messages,
        device,
        context_size,
        conversation_file,
        context_unit="caractères-tokens",
        model_label="modèle local",
    ):
        self.messages = list(messages)
        self.stats["messages"] = sum(
            1 for m in messages if m.get("role") in ("user", "assistant")
        )
        self.device = device
        self.context_size = context_size
        self.context_unit = context_unit
        self.model_label = model_label
        self.conversation_file = conversation_file
        self._start_live()

    def _start_live(self):
        self.live = Live(
            self.render(),
            console=self.console,
            refresh_per_second=8,
            transient=False,
        )
        self.live.start(refresh=True)

    def stop(self):
        if self.live is not None:
            self.live.stop()
            self.live = None

    def set_messages(self, messages):
        self.messages = list(messages)
        self.stats["messages"] = sum(
            1 for m in messages if m.get("role") in ("user", "assistant")
        )
        self._refresh()

    def set_stats(
        self,
        conversation=0,
        transmitted=0,
        clipped=0,
        unknown=0,
        generated=0,
    ):
        self.stats.update({
            "conversation": conversation,
            "transmis": transmitted,
            "generes": generated,
            "coupes": clipped,
            "inconnus": unknown,
        })
        self._refresh()

    def set_status(self, status):
        self.status = status
        self._refresh()

    def demander_message(self):
        # Suspend Live pendant la saisie : son rafraîchissement masquait le prompt.
        self.stop()
        try:
            message = Prompt.ask("[user]Vous[/user]", console=self.console)
        finally:
            self.console.clear()
            self._start_live()
        return message

    def animer_saut(self, etape):
        self.frame = JUMPS[etape % len(JUMPS)]
        self.status = "réfléchit…"
        self._refresh()

    def manger_carotte(self):
        self.status = "miam !"
        for image in EATING:
            self.frame = image
            self._refresh()
            time.sleep(0.2)
        self.frame = IDLE
        self.status = "à votre écoute"
        self._refresh()

    def prete(self):
        self.frame = IDLE
        self.status = "à votre écoute"
        self._refresh()
