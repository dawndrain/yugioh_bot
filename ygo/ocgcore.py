"""ctypes binding for edo9300/ygopro-core (OCG API v11).

The core is a message-driven state machine: create a duel, register cards,
then repeatedly call OCG_DuelProcess. It returns AWAITING when it needs a
player decision; the accumulated message buffer (length-prefixed frames)
describes everything that happened, with the final frame being the request.
"""
import ctypes
import os
import sqlite3
from ctypes import (
    CFUNCTYPE, POINTER, Structure, byref, c_char_p, c_int, c_int32,
    c_uint8, c_uint16, c_uint32, c_uint64, c_void_p, cast, string_at,
)

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)
DEFAULT_LIB = os.path.join(REPO, "deps", "libocgcore.dylib")
if not os.path.exists(DEFAULT_LIB):  # linux (vast.ai) build
    DEFAULT_LIB = os.path.join(REPO, "deps", "libocgcore.so")
DEFAULT_CDBS = [
    os.path.join(REPO, "deps", "BabelCDB", "cards.cdb"),
    os.path.join(REPO, "deps", "BabelCDB", "cards-unofficial.cdb"),
    os.path.join(REPO, "deps", "BabelCDB", "goat-entries.cdb"),
]
LOCAL_CARDS = os.path.join(REPO, "decks", "local_cards")
# local scripts first: the first file found for a name wins
DEFAULT_SCRIPT_DIRS = [LOCAL_CARDS, os.path.join(REPO, "deps", "CardScripts")]

# ocgapi_types.h
DUEL_CREATION_SUCCESS = 0
DUEL_STATUS_END = 0
DUEL_STATUS_AWAITING = 1
DUEL_STATUS_CONTINUE = 2

# ocgapi_constants.h (duel option flags)
DUEL_TEST_MODE = 0x01
DUEL_ATTACK_FIRST_TURN = 0x02
DUEL_PSEUDO_SHUFFLE = 0x10
DUEL_SIMPLE_AI = 0x40
DUEL_MODE_MR1 = 0x100 | 0x200 | 0x400 | 0x40000 | 0x10000 | 0x80000
DUEL_MODE_GOAT = (
    DUEL_MODE_MR1 | 0x400000000 | 0x04 | 0x08 | 0x20 | 0x8000000
    | 0x10000000 | 0x20000000 | 0x40000000 | 0x80000000
    | 0x100000000 | 0x200000000
)

# Master Rule 5 (April 2020 revision): Pendulum Zones in the outer S/T
# zones, the Extra Monster Zone, Fusion/Synchro/Xyz free to use the Main
# Monster Zones, no draw for the player going first
DUEL_MODE_MR5 = 0x800 | 0x2000 | 0x4000 | 0x8000 | 0x20000

# The few global (strings.conf) option texts scripts offer in SelectOption,
# read off their use in deps/CardScripts (aux.ToHandOrElse: 573 add / 574
# send, callers pass 1152 for Special Summon; 70-72 declare a card type)
# The core's own yes/no questions (processor.cpp, operations.cpp) and the
# generic ones scripts ask (94, 210) carry ids from the same file:
# 30 after the attack target left the field (a replay), 31 when the
# attacker may attack directly, 32 an optional second Battle Phase, 90 a
# monster that may be Normal Summoned without Tributes (Yes: no Tributes).
SYSTEM_STRINGS = {70: "Monster Card", 71: "Spell Card", 72: "Trap Card",
                  573: "Add it to your hand", 574: "Send it to the GY",
                  1152: "Special Summon it",
                  30: "The attack target is gone (replay): attack again?",
                  31: "Attack directly?",
                  32: "Conduct another Battle Phase?",
                  90: "Normal Summon it without Tributing?",
                  94: "Activate this effect?",
                  210: "Continue (select another)?"}

LINK_ARROWS = ((0x40, "top-left"), (0x80, "top"), (0x100, "top-right"),
               (0x8, "left"), (0x20, "right"), (0x1, "bottom-left"),
               (0x2, "bottom"), (0x4, "bottom-right"))


def link_arrows(bits):
    return ", ".join(n for b, n in LINK_ARROWS if bits & b) or "none"


LOCATION_DECK = 0x01
LOCATION_HAND = 0x02
LOCATION_MZONE = 0x04
LOCATION_SZONE = 0x08
LOCATION_GRAVE = 0x10
LOCATION_REMOVED = 0x20
LOCATION_EXTRA = 0x40
LOCATION_OVERLAY = 0x80

POS_FACEUP_ATTACK = 0x1
POS_FACEDOWN_ATTACK = 0x2
POS_FACEUP_DEFENSE = 0x4
POS_FACEDOWN_DEFENSE = 0x8

TYPE_MONSTER = 0x1
TYPE_SPELL = 0x2
TYPE_TRAP = 0x4
TYPE_FUSION = 0x40
TYPE_LINK = 0x4000000
TYPE_PENDULUM = 0x1000000

QUERY_CODE = 0x1
QUERY_POSITION = 0x2
QUERY_LEVEL = 0x10
QUERY_ATTACK = 0x100
QUERY_DEFENSE = 0x200
QUERY_END = 0x80000000


class OCG_CardData(Structure):
    _fields_ = [
        ("code", c_uint32),
        ("alias", c_uint32),
        ("setcodes", POINTER(c_uint16)),
        ("type", c_uint32),
        ("level", c_uint32),
        ("attribute", c_uint32),
        ("race", c_uint64),
        ("attack", c_int32),
        ("defense", c_int32),
        ("lscale", c_uint32),
        ("rscale", c_uint32),
        ("link_marker", c_uint32),
    ]


class OCG_Player(Structure):
    _fields_ = [
        ("startingLP", c_uint32),
        ("startingDrawCount", c_uint32),
        ("drawCountPerTurn", c_uint32),
    ]


DataReaderFn = CFUNCTYPE(None, c_void_p, c_uint32, POINTER(OCG_CardData))
DataReaderDoneFn = CFUNCTYPE(None, c_void_p, POINTER(OCG_CardData))
ScriptReaderFn = CFUNCTYPE(c_int, c_void_p, c_void_p, c_char_p)
LogHandlerFn = CFUNCTYPE(None, c_void_p, c_char_p, c_int)


class OCG_DuelOptions(Structure):
    _fields_ = [
        ("seed", c_uint64 * 4),
        ("flags", c_uint64),
        ("team1", OCG_Player),
        ("team2", OCG_Player),
        ("cardReader", DataReaderFn),
        ("payload1", c_void_p),
        ("scriptReader", ScriptReaderFn),
        ("payload2", c_void_p),
        ("logHandler", LogHandlerFn),
        ("payload3", c_void_p),
        ("cardReaderDone", DataReaderDoneFn),
        ("payload4", c_void_p),
        ("enableUnsafeLibraries", c_uint8),
    ]


class OCG_NewCardInfo(Structure):
    _fields_ = [
        ("team", c_uint8),
        ("duelist", c_uint8),
        ("code", c_uint32),
        ("con", c_uint8),
        ("loc", c_uint32),
        ("seq", c_uint32),
        ("pos", c_uint32),
    ]


class OCG_QueryInfo(Structure):
    _fields_ = [
        ("flags", c_uint32),
        ("con", c_uint8),
        ("loc", c_uint32),
        ("seq", c_uint32),
        ("overlay_seq", c_uint32),
    ]


class CardDatabase:
    """In-memory card data from one or more .cdb sqlite files (later files
    override earlier ones by id)."""

    def __init__(self, paths=None):
        self.cards = {}   # id -> dict row from datas
        self.names = {}   # id -> name
        for path in paths or DEFAULT_CDBS:
            conn = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
            cur = conn.execute(
                "select id, ot, alias, setcode, type, atk, def, level,"
                " race, attribute from datas")
            for (cid, ot, alias, setcode, typ, atk, df, level, race,
                 attribute) in cur:
                self.cards[cid] = dict(
                    id=cid, ot=ot, alias=alias, setcode=setcode, type=typ,
                    atk=atk, def_=df, level=level, race=race,
                    attribute=attribute)
            cols = ", ".join(f"str{i}" for i in range(1, 17))
            for row in conn.execute(f"select id, name, desc, {cols} from texts"):
                cid, name, desc = row[0], row[1], row[2]
                self.names[cid] = name
                self.texts[cid] = desc or ""
                for i, s in enumerate(row[3:], start=1):
                    if s:
                        self.strings[cid * 16 + (i - 1)] = s
            conn.close()
        self._load_local_cards()
        self._setcode_arrays = {}  # keep alive for the data reader

    def _load_local_cards(self):
        """Era versions of cards the database lacks (decks/local_cards):
        each is a copy of a base card under a new id with its own script
        and printed text, named "... (Pre-Errata)" so the deck loader
        picks it up for old lists. texts.json there replaces the text of
        existing ids with the era's printed wording."""
        import json
        tpath = os.path.join(LOCAL_CARDS, "texts.json")
        if os.path.exists(tpath):
            with open(tpath) as f:
                for k, v in json.load(f).items():
                    if k.isdigit():
                        self.texts[int(k)] = v
        path = os.path.join(LOCAL_CARDS, "cards.json")
        if not os.path.exists(path):
            return
        with open(path) as f:
            for c in json.load(f):
                base = self.cards.get(c["base"])
                if base is None:
                    continue
                self.cards[c["id"]] = dict(base, id=c["id"], alias=c["base"])
                self.names[c["id"]] = c["name"]
                self.texts[c["id"]] = c.get("text") or self.texts.get(c["base"], "")
                for n in range(16):
                    v = self.strings.get(c["base"] * 16 + n)
                    if v:
                        self.strings[c["id"] * 16 + n] = v

    texts = None     # id -> card effect text
    strings = None   # code*16+n -> per-card effect string (option/desc ids)

    def __new__(cls, *a, **k):
        self = super().__new__(cls)
        self.texts, self.strings = {}, {}
        return self

    def name(self, code):
        return self.names.get(code, f"#{code}")

    def text(self, code):
        """Card effect text (empty for unknown cards)."""
        return self.texts.get(code, "")

    def string(self, desc):
        """Effect description string for a core description id; None for
        global strings we lack. Scripts make card ids with aux.Stringid,
        code<<20 | n, meaning str(n+1) of that card (kept here under
        code*16+n); an era copy of a card falls back to its base card's."""
        if desc >= 1 << 20:
            code, n = desc >> 20, desc & 0xFFFFF
            s = self.strings.get(code * 16 + n)
            if s is None and code in self.cards:
                base = self.cards[code].get("alias")
                if base:
                    s = self.strings.get(base * 16 + n)
            return s
        return self.strings.get(desc) or SYSTEM_STRINGS.get(desc)

    _ATTR = {1: "EARTH", 2: "WATER", 4: "FIRE", 8: "WIND", 0x10: "LIGHT",
             0x20: "DARK", 0x40: "DIVINE"}
    _RACE = {1: "Warrior", 2: "Spellcaster", 4: "Fairy", 8: "Fiend",
             0x10: "Zombie", 0x20: "Machine", 0x40: "Aqua", 0x80: "Pyro",
             0x100: "Rock", 0x200: "Winged Beast", 0x400: "Plant",
             0x800: "Insect", 0x1000: "Thunder", 0x2000: "Dragon",
             0x4000: "Beast", 0x8000: "Beast-Warrior", 0x10000: "Dinosaur",
             0x20000: "Fish", 0x40000: "Sea Serpent", 0x80000: "Reptile",
             0x100000: "Psychic", 0x200000: "Divine-Beast"}

    def summary(self, code):
        """One-line card header: type line plus stats for monsters."""
        row = self.cards.get(code)
        if row is None:
            return self.name(code)
        t = row["type"]
        if t & 0x1:
            kinds = [k for bit, k in ((0x10, "Normal"), (0x20, "Effect"),
                                      (0x40, "Fusion"), (0x80, "Ritual"),
                                      (0x200000, "Flip"), (0x4000, "Token"),
                                      (0x1000000, "Pendulum"),
                                      (0x4000000, "Link"))
                     if t & bit]
            stat = lambda v: "?" if v < 0 else v
            head = (f"{' '.join(kinds)} Monster, "
                    f"{self._ATTR.get(row['attribute'], '?')} "
                    f"{self._RACE.get(row['race'], '?')}, ")
            if t & 0x4000000:  # Link: rating in level, arrows in DEF
                line = (head + f"Link-{row['level'] & 0xFF} (arrows: "
                        f"{link_arrows(row['def_'])}), ATK {stat(row['atk'])}")
            else:
                line = (head + f"Level {row['level'] & 0xFF}, "
                        f"ATK {stat(row['atk'])}/DEF {stat(row['def_'])}")
            if t & 0x1000000:
                line += (f", Pendulum Scale {(row['level'] >> 24) & 0xFF}/"
                         f"{(row['level'] >> 16) & 0xFF}")
        elif t & 0x2:
            sub = [k for bit, k in ((0x10000, "Quick-Play"),
                                    (0x20000, "Continuous"), (0x40000, "Equip"),
                                    (0x80000, "Field"), (0x80, "Ritual"))
                   if t & bit]
            line = f"{' '.join(sub) + ' ' if sub else 'Normal '}Spell"
        elif t & 0x4:
            sub = [k for bit, k in ((0x20000, "Continuous"),
                                    (0x100000, "Counter")) if t & bit]
            line = f"{' '.join(sub) + ' ' if sub else 'Normal '}Trap"
        else:
            line = "?"
        return f"{self.name(code)} — {line}"

    def fill(self, code, data):
        """Populate an OCG_CardData struct for the engine's card reader."""
        row = self.cards.get(code)
        if row is None:
            data.contents.code = 0
            return
        d = data.contents
        d.code = row["id"]
        d.alias = row["alias"]
        d.type = row["type"] & 0xFFFFFFFF
        d.attribute = row["attribute"] & 0xFFFFFFFF
        d.race = row["race"] & 0xFFFFFFFFFFFFFFFF
        d.attack = row["atk"]
        level_raw = row["level"] & 0xFFFFFFFF
        d.level = level_raw & 0xFF
        d.lscale = (level_raw >> 24) & 0xFF
        d.rscale = (level_raw >> 16) & 0xFF
        if row["type"] & TYPE_LINK:
            d.link_marker = row["def_"] & 0xFFFFFFFF
            d.defense = 0
        else:
            d.link_marker = 0
            d.defense = row["def_"]
        arr = self._setcode_arrays.get(code)
        if arr is None:
            codes = []
            sc = row["setcode"] & 0xFFFFFFFFFFFFFFFF
            while sc:
                if sc & 0xFFFF:
                    codes.append(sc & 0xFFFF)
                sc >>= 16
            arr = (c_uint16 * (len(codes) + 1))(*codes, 0)
            self._setcode_arrays[code] = arr
        d.setcodes = cast(arr, POINTER(c_uint16))


class ScriptIndex:
    """Maps script basenames (e.g. c12345678.lua, utility.lua) to paths.

    Scripts are precompiled to Lua bytecode with deps/luadump (built from
    the same Lua sources as the core, so chunk format matches) and cached:
    duel creation compiles constant.lua + utility.lua + every card script
    into a fresh lua_State, and with MCTS forking duels constantly, parse
    time dominates. Bytecode loads ~5x faster.
    """

    def __init__(self, dirs=None, luadump=None, cache_dir=None):
        self.index = {}
        for root_dir in dirs or DEFAULT_SCRIPT_DIRS:
            for dirpath, _dirnames, filenames in os.walk(root_dir):
                if ".git" in dirpath:
                    continue
                for fn in filenames:
                    if fn.endswith(".lua") and fn not in self.index:
                        self.index[fn] = os.path.join(dirpath, fn)
        self.luadump = luadump or os.path.join(REPO, "deps", "luadump")
        if not os.path.exists(self.luadump):
            self.luadump = None
        self.cache_dir = cache_dir or os.path.join(REPO, "deps",
                                                   "luac_cache")
        os.makedirs(self.cache_dir, exist_ok=True)
        self._mem = {}  # basename -> bytes

    def _compile(self, base, path):
        cached = os.path.join(self.cache_dir, base + "c")
        try:
            if (os.path.exists(cached)
                    and os.path.getmtime(cached) >= os.path.getmtime(path)):
                with open(cached, "rb") as f:
                    return f.read()
            if self.luadump:
                import subprocess
                r = subprocess.run([self.luadump, path, cached],
                                   capture_output=True)
                if r.returncode == 0:
                    with open(cached, "rb") as f:
                        return f.read()
        except OSError:
            pass
        with open(path, "rb") as f:
            return f.read()  # fall back to source text

    def read(self, name):
        base = os.path.basename(name)
        data = self._mem.get(base)
        if data is not None:
            return data
        path = self.index.get(base)
        if path is None:
            return None
        data = self._compile(base, path)
        self._mem[base] = data
        return data


class CoreLib:
    """Loaded libocgcore plus shared card DB and script index."""

    def __init__(self, lib_path=None, cdb_paths=None, script_dirs=None,
                 verbose_errors=True):
        self.lib = ctypes.CDLL(lib_path or DEFAULT_LIB)
        self.db = CardDatabase(cdb_paths)
        from . import state as _state
        _state.TOKEN_CODES.update(cid for cid, row in self.db.cards.items()
                                  if row["type"] & 0x4000)
        _state.ALIAS.update((cid, row["alias"]) for cid, row in self.db.cards.items()
                            if row["alias"])
        _state.NORMAL_SPELL_CODES.update(
            cid for cid, row in self.db.cards.items()
            if row["type"] & 0x2 and not row["type"] & 0xF0080)
        _state.EQUIP_SPELL_CODES.update(
            cid for cid, row in self.db.cards.items()
            if row["type"] & 0x2 and row["type"] & 0x40000)
        _state.TRAP_CODES.update(cid for cid, row in self.db.cards.items()
                                 if row["type"] & 0x4)
        _state.QUICK_SPELL_CODES.update(
            cid for cid, row in self.db.cards.items()
            if row["type"] & 0x2 and row["type"] & 0x10000)
        _state.FLIP_CODES.update(cid for cid, row in self.db.cards.items()
                                 if row["type"] & 0x200000)
        self.scripts = ScriptIndex(script_dirs)
        self.verbose_errors = verbose_errors
        self.log = []
        self._configure_prototypes()
        self._make_callbacks()

    def _configure_prototypes(self):
        lib = self.lib
        lib.OCG_CreateDuel.argtypes = [POINTER(c_void_p),
                                       POINTER(OCG_DuelOptions)]
        lib.OCG_CreateDuel.restype = c_int
        lib.OCG_DestroyDuel.argtypes = [c_void_p]
        lib.OCG_DuelNewCard.argtypes = [c_void_p, POINTER(OCG_NewCardInfo)]
        lib.OCG_StartDuel.argtypes = [c_void_p]
        lib.OCG_DuelProcess.argtypes = [c_void_p]
        lib.OCG_DuelProcess.restype = c_int
        lib.OCG_DuelGetMessage.argtypes = [c_void_p, POINTER(c_uint32)]
        lib.OCG_DuelGetMessage.restype = c_void_p
        lib.OCG_DuelSetResponse.argtypes = [c_void_p, c_void_p, c_uint32]
        lib.OCG_LoadScript.argtypes = [c_void_p, c_char_p, c_uint32,
                                       c_char_p]
        lib.OCG_LoadScript.restype = c_int
        lib.OCG_DuelQueryCount.argtypes = [c_void_p, c_uint8, c_uint32]
        lib.OCG_DuelQueryCount.restype = c_uint32
        lib.OCG_DuelQuery.argtypes = [c_void_p, POINTER(c_uint32),
                                      POINTER(OCG_QueryInfo)]
        lib.OCG_DuelQuery.restype = c_void_p
        lib.OCG_DuelQueryLocation.argtypes = [c_void_p, POINTER(c_uint32),
                                              POINTER(OCG_QueryInfo)]
        lib.OCG_DuelQueryLocation.restype = c_void_p
        lib.OCG_DuelQueryField.argtypes = [c_void_p, POINTER(c_uint32)]
        lib.OCG_DuelQueryField.restype = c_void_p

    def _make_callbacks(self):
        # Keep references on self: ctypes callbacks must outlive the duel.
        def card_reader(_payload, code, data):
            self.db.fill(code, data)

        def card_reader_done(_payload, _data):
            pass

        def script_reader(_payload, duel, name):
            content = self.scripts.read(name.decode())
            if content is None:
                return 0
            return self.lib.OCG_LoadScript(duel, content, len(content), name)

        def log_handler(_payload, message, log_type):
            entry = (log_type, message.decode(errors="replace"))
            self.log.append(entry)
            if self.verbose_errors:
                print(f"[core log {log_type}] {entry[1]}")

        self._card_reader = DataReaderFn(card_reader)
        self._card_reader_done = DataReaderDoneFn(card_reader_done)
        self._script_reader = ScriptReaderFn(script_reader)
        self._log_handler = LogHandlerFn(log_handler)

    def make_options(self, seed, flags, lp=8000, draw_start=5, draw_turn=1):
        opts = OCG_DuelOptions()
        for i in range(4):
            opts.seed[i] = seed[i]
        opts.flags = flags
        for team in (opts.team1, opts.team2):
            team.startingLP = lp
            team.startingDrawCount = draw_start
            team.drawCountPerTurn = draw_turn
        opts.cardReader = self._card_reader
        opts.scriptReader = self._script_reader
        opts.logHandler = self._log_handler
        opts.cardReaderDone = self._card_reader_done
        opts.enableUnsafeLibraries = 1
        return opts
