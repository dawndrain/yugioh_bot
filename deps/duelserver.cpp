// duelserver: a small native engine child for the search.
//
// Holds one ygopro-core duel and answers the parent's commands over a
// socket: create/replay a duel, advance to the next decision, respond,
// enumerate candidate responses, fingerprint the state, evaluate the
// material heuristic, and encode net features. It can clone itself with
// fork(); the clone connects back to the parent's listener and announces
// a token (same handoff as ygo/procduel.py, which this replaces for
// net-guided search). Being ~10 MB instead of a 40 MB Python process, it
// forks in a fraction of the time, and everything the Python child did in
// pure Python (board parsing, candidate sampling, feature encoding) is
// native here.
//
// Wire format: every message is [u32 len][u8 tag][payload], little-endian.
// The Python side is ygo/native.py. The card table, vocabulary and script
// index arrive once in INIT from Python, so no sqlite dependency here.
//
// Behaviour is a port of ygo/duel.py, ygo/messages.py, ygo/state.py and
// ygo/features.py; deps/test_native.py checks it against them.
#include <arpa/inet.h>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/wait.h>
#include <unistd.h>
#include <time.h>
#include <signal.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <functional>
#include <random>
#include <string>
#include <unordered_map>
#include <vector>

#include "ygopro-core/ocgapi.h"

// ---------------------------------------------------------------- io ------
static bool read_exact(int fd, void* buf, size_t n) {
  char* p = (char*)buf;
  while (n) {
    ssize_t k = read(fd, p, n);
    if (k <= 0) return false;
    p += k; n -= k;
  }
  return true;
}
static bool write_all(int fd, const void* buf, size_t n) {
  const char* p = (const char*)buf;
  while (n) {
    ssize_t k = write(fd, p, n);
    if (k <= 0) return false;
    p += k; n -= k;
  }
  return true;
}
struct Buf {  // little-endian writer
  std::vector<uint8_t> d;
  void u8(uint8_t v) { d.push_back(v); }
  void i8(int8_t v) { d.push_back((uint8_t)v); }
  void u16(uint16_t v) { for (int i = 0; i < 2; i++) d.push_back(v >> (8 * i)); }
  void i16(int16_t v) { u16((uint16_t)v); }
  void u32(uint32_t v) { for (int i = 0; i < 4; i++) d.push_back(v >> (8 * i)); }
  void i32(int32_t v) { u32((uint32_t)v); }
  void u64(uint64_t v) { for (int i = 0; i < 8; i++) d.push_back(v >> (8 * i)); }
  void f32(float v) { uint32_t u; memcpy(&u, &v, 4); u32(u); }
  void bytes(const std::vector<uint8_t>& b) { u32(b.size()); d.insert(d.end(), b.begin(), b.end()); }
  void bytes(const uint8_t* b, size_t n) { u32(n); d.insert(d.end(), b, b + n); }
  void raw(const uint8_t* b, size_t n) { d.insert(d.end(), b, b + n); }
};
struct Rd {  // little-endian reader
  const uint8_t* p; size_t n, pos = 0;
  Rd(const uint8_t* p_, size_t n_) : p(p_), n(n_) {}
  bool ok(size_t k) const { return pos + k <= n; }
  uint8_t u8() { uint8_t v = p[pos]; pos += 1; return v; }
  int8_t i8() { return (int8_t)u8(); }
  uint16_t u16() { uint16_t v = p[pos] | (p[pos + 1] << 8); pos += 2; return v; }
  uint32_t u32() { uint32_t v = 0; for (int i = 0; i < 4; i++) v |= (uint32_t)p[pos + i] << (8 * i); pos += 4; return v; }
  int32_t i32() { return (int32_t)u32(); }
  uint64_t u64() { uint64_t v = 0; for (int i = 0; i < 8; i++) v |= (uint64_t)p[pos + i] << (8 * i); pos += 8; return v; }
  std::vector<uint8_t> bytes() { uint32_t k = u32(); std::vector<uint8_t> b(p + pos, p + pos + k); pos += k; return b; }
  std::string str() { auto b = bytes(); return std::string(b.begin(), b.end()); }
  float f32() { uint32_t u = u32(); float f; memcpy(&f, &u, 4); return f; }
  std::vector<uint8_t> raw(size_t k) { std::vector<uint8_t> b(p + pos, p + pos + k); pos += k; return b; }
};
static bool send_msg(int fd, uint8_t tag, const Buf& b) {
  uint32_t len = b.d.size() + 1;
  uint8_t hdr[5] = {(uint8_t)len, (uint8_t)(len >> 8), (uint8_t)(len >> 16), (uint8_t)(len >> 24), tag};
  return write_all(fd, hdr, 5) && (b.d.empty() || write_all(fd, b.d.data(), b.d.size()));
}
static bool recv_msg(int fd, uint8_t& tag, std::vector<uint8_t>& payload) {
  uint8_t hdr[4];
  if (!read_exact(fd, hdr, 4)) return false;
  uint32_t len = hdr[0] | (hdr[1] << 8) | (hdr[2] << 16) | ((uint32_t)hdr[3] << 24);
  if (len < 1) return false;
  if (!read_exact(fd, &tag, 1)) return false;
  payload.resize(len - 1);
  return len == 1 || read_exact(fd, payload.data(), len - 1);
}

// --------------------------------------------------------- constants -----
enum : uint8_t {
  C_INIT = 0, C_NEW_DUEL = 1, C_REPLAY = 2, C_NEXT = 3, C_RESPOND = 4, C_STEP = 5,
  C_OBSERVE = 6, C_CLONE = 7, C_CLONE_STEP = 8, C_KEY = 9, C_SNAPSHOT = 10, C_INFO = 11,
  C_PING = 12, C_ADVANCE = 13, C_SEARCH = 14, C_EVAL = 15,
};
enum : uint8_t { RP_OK = 0, RP_ERR = 1, RP_HELLO = 2, RP_EVAL = 3 };

static const int MSG_RETRY = 1, MSG_HINT = 2, MSG_WIN = 5, MSG_NEW_TURN = 40, MSG_NEW_PHASE = 41, MSG_ATTACK = 110,
  MSG_POS_CHANGE = 53, MSG_SUMMONING = 60, MSG_SPSUMMONING = 62, MSG_FLIPSUMMONING = 64, MSG_CHAINING = 70;
static const int MSG_SELECT_BATTLECMD = 10, MSG_SELECT_IDLECMD = 11, MSG_SELECT_EFFECTYN = 12,
  MSG_SELECT_YESNO = 13, MSG_SELECT_OPTION = 14, MSG_SELECT_CARD = 15, MSG_SELECT_CHAIN = 16,
  MSG_SELECT_PLACE = 18, MSG_SELECT_POSITION = 19, MSG_SELECT_TRIBUTE = 20, MSG_SORT_CHAIN = 21,
  MSG_SELECT_COUNTER = 22, MSG_SELECT_SUM = 23, MSG_SELECT_DISFIELD = 24, MSG_SORT_CARD = 25,
  MSG_SELECT_UNSELECT_CARD = 26, MSG_ROCK_PAPER_SCISSORS = 132, MSG_ANNOUNCE_RACE = 140,
  MSG_ANNOUNCE_ATTRIB = 141, MSG_ANNOUNCE_CARD = 142, MSG_ANNOUNCE_NUMBER = 143;
static bool is_request(int m) {
  switch (m) {
    case 10: case 11: case 12: case 13: case 14: case 15: case 16: case 18: case 19: case 20:
    case 21: case 22: case 23: case 24: case 25: case 26: case 132: case 140: case 141: case 142: case 143:
      return true;
    default: return false;
  }
}
static const uint32_t LOC_DECK = 0x01, LOC_HAND = 0x02, LOC_MZONE = 0x04, LOC_SZONE = 0x08,
  LOC_GRAVE = 0x10, LOC_REMOVED = 0x20, LOC_EXTRA = 0x40;
static const uint32_t Q_CODE = 0x1, Q_POSITION = 0x2, Q_LEVEL = 0x10, Q_ATTACK = 0x100, Q_DEFENSE = 0x200,
  Q_END = 0x80000000u;
static const uint32_t CARD_QUERY_FLAGS = Q_CODE | Q_POSITION | Q_LEVEL | Q_ATTACK | Q_DEFENSE;
static const uint32_t KEY_QUERY_FLAGS = 0x1 | 0x2 | 0x10 | 0x100 | 0x200 | 0x20000 | 0x80000;
static const int MAX_CARDS = 160, CARD_COLS = 7, MAX_ACTIONS = 24, ACTION_CARDS = 3;
enum { ACT_SUMMON, ACT_SPSUMMON, ACT_REPOS, ACT_MSET, ACT_SSET, ACT_ACTIVATE, ACT_TO_BP, ACT_TO_EP,
  ACT_ATTACK, ACT_CHAIN, ACT_DECLINE, ACT_YES, ACT_NO, ACT_OPTION, ACT_SELECT, ACT_CANCEL, ACT_PLACE,
  ACT_POSITION, ACT_MISC };
static const int IDLE_KINDS[9] = {ACT_SUMMON, ACT_SPSUMMON, ACT_REPOS, ACT_MSET, ACT_SSET, ACT_ACTIVATE,
  ACT_TO_BP, ACT_TO_EP, ACT_MISC};
static const int BATTLE_KINDS[4] = {ACT_ACTIVATE, ACT_ATTACK, ACT_MISC, ACT_TO_EP};

// ------------------------------------------------------- card data -------
struct CardRow { uint32_t code, alias, type, level_raw, attribute; uint64_t race; int32_t atk, def; uint64_t setcode; };
static std::unordered_map<uint32_t, CardRow> g_cards;
static std::unordered_map<uint32_t, std::vector<uint16_t>> g_setcodes;
static std::unordered_map<uint32_t, uint16_t> g_vocab;
static std::unordered_map<std::string, std::string> g_scripts;  // basename -> path
static std::unordered_map<std::string, std::vector<char>> g_script_mem;
static std::string g_cache_dir;
static int g_eval_version = 1;

static void card_reader(void*, uint32_t code, OCG_CardData* d) {
  auto it = g_cards.find(code);
  if (it == g_cards.end()) { d->code = 0; return; }
  const CardRow& r = it->second;
  d->code = r.code; d->alias = r.alias; d->type = r.type; d->attribute = r.attribute; d->race = r.race;
  d->attack = r.atk;
  d->level = r.level_raw & 0xFF; d->lscale = (r.level_raw >> 24) & 0xFF; d->rscale = (r.level_raw >> 16) & 0xFF;
  if (r.type & 0x4000000) { d->link_marker = (uint32_t)r.def; d->defense = 0; }
  else { d->link_marker = 0; d->defense = r.def; }
  auto& sc = g_setcodes[code];
  if (sc.empty()) {
    uint64_t s = r.setcode;
    while (s) { if (s & 0xFFFF) sc.push_back(s & 0xFFFF); s >>= 16; }
    sc.push_back(0);
  }
  d->setcodes = sc.data();
}
static void card_reader_done(void*, OCG_CardData*) {}
static const std::vector<char>* script_bytes(const std::string& name) {
  std::string base = name;
  size_t sl = base.rfind('/');
  if (sl != std::string::npos) base = base.substr(sl + 1);
  auto mit = g_script_mem.find(base);
  if (mit != g_script_mem.end()) return &mit->second;
  auto it = g_scripts.find(base);
  if (it == g_scripts.end()) return nullptr;
  std::vector<char> data;
  std::ifstream c(g_cache_dir + "/" + base + "c", std::ios::binary);
  if (c) data.assign(std::istreambuf_iterator<char>(c), std::istreambuf_iterator<char>());
  if (data.empty()) {
    std::ifstream f(it->second, std::ios::binary);
    if (!f) return nullptr;
    data.assign(std::istreambuf_iterator<char>(f), std::istreambuf_iterator<char>());
  }
  return &(g_script_mem[base] = std::move(data));
}
static int script_reader(void*, OCG_Duel duel, const char* name) {
  const std::vector<char>* d = script_bytes(name);
  if (!d) return 0;
  return OCG_LoadScript(duel, d->data(), d->size(), name);
}
static void log_handler(void*, const char*, int) {}

// ------------------------------------------------------------ duel -------
struct Card { uint32_t code = 0, position = 0, level = 0; int32_t attack = 0, defense = 0; bool exists = false; };
struct PlayerState { int32_t lp = 8000; std::vector<Card> mzone, szone, hand, grave, removed, deck, extra; };

struct Duel {
  OCG_Duel d = nullptr;
  std::vector<std::vector<uint8_t>> responses;
  int turn = 0, phase = 0, turn_player = 0; int winner = -1; bool finished = false;
  // in-flight context no query exposes, tracked from the message stream for the
  // state key: the phase the turn player asked for (the end-of-main-phase chain
  // window looks identical whether battle or end phase follows) and the attack
  // under way (a chain window during an attack looks identical whoever attacks)
  uint32_t ctx_next = 0; std::vector<uint64_t> ctx_attack;
  // choices made since the last main/battle prompt (targets, options, positions)
  // whose effect is still pending: Magician of Faith's target is invisible at
  // the chain window that follows the choice, so two targets fingerprint alike
  std::vector<uint64_t> ctx_sel;
  // this turn's card events (attacks, summons, position changes, activations):
  // "already attacked" / "effect used" flags are invisible to every query but
  // decide what the card may still do this turn; cleared at the new turn
  std::vector<uint64_t> ctx_turn;
  std::vector<uint8_t> last_raw; int last_msg = 0; bool has_request = false;
  uint64_t seed[4]; uint64_t flags; uint32_t lp;
  std::vector<uint32_t> decks[4];  // main0, extra0, main1, extra1 (shuffled order)

  ~Duel() { if (d) OCG_DestroyDuel(d); }
  bool create(std::string& err) {
    OCG_DuelOptions o{};
    for (int i = 0; i < 4; i++) o.seed[i] = seed[i];
    o.flags = flags;
    o.team1 = {lp, 5, 1}; o.team2 = {lp, 5, 1};
    o.cardReader = card_reader; o.scriptReader = script_reader; o.logHandler = log_handler;
    o.cardReaderDone = card_reader_done; o.enableUnsafeLibraries = 1;
    int st = OCG_CreateDuel(&d, &o);
    if (st != OCG_DUEL_CREATION_SUCCESS) { err = "OCG_CreateDuel failed " + std::to_string(st); return false; }
    for (const char* nm : {"constant.lua", "utility.lua"}) {
      const std::vector<char>* b = script_bytes(nm);
      if (!b || !OCG_LoadScript(d, b->data(), b->size(), nm)) { err = std::string("failed to load ") + nm; return false; }
    }
    for (int team = 0; team < 2; team++) {
      for (uint32_t code : decks[team * 2]) new_card(team, code, LOC_DECK);
      for (uint32_t code : decks[team * 2 + 1]) new_card(team, code, LOC_EXTRA);
    }
    OCG_StartDuel(d);
    return true;
  }
  void new_card(int team, uint32_t code, uint32_t loc) {
    OCG_NewCardInfo info{}; info.team = team; info.duelist = 0; info.code = code; info.con = team;
    info.loc = loc; info.seq = 0; info.pos = 0x8;
    OCG_DuelNewCard(d, &info);
  }
  // advance to the next decision; returns false when the duel is over.
  // err set on MSG_RETRY (the engine rejected our last response).
  bool next_request(std::string& err) {
    has_request = false;
    while (true) {
      int status = OCG_DuelProcess(d);
      uint32_t len = 0;
      const uint8_t* buf = (const uint8_t*)OCG_DuelGetMessage(d, &len);
      // frames: [u32 size][u8 msg][payload size-1]
      size_t pos = 0; std::vector<std::pair<int, std::pair<const uint8_t*, size_t>>> frames;
      while (pos + 4 <= len) {
        uint32_t sz = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16) | ((uint32_t)buf[pos + 3] << 24);
        pos += 4;
        if (sz == 0 || pos + sz > len) break;
        frames.push_back({buf[pos], {buf + pos + 1, sz - 1}});
        pos += sz;
      }
      bool got_request = false;
      for (size_t i = 0; i < frames.size(); i++) {
        int m = frames[i].first; const uint8_t* p = frames[i].second.first; size_t n = frames[i].second.second;
        if (status == OCG_DUEL_STATUS_AWAITING && i + 1 == frames.size() && is_request(m)) {
          last_raw.assign(p, p + n); last_msg = m; got_request = true;
          if (m == MSG_SELECT_IDLECMD || m == MSG_SELECT_BATTLECMD) ctx_sel.clear();
        } else if (m == MSG_NEW_TURN) { turn++; turn_player = p[0]; ctx_turn.clear(); }
        else if ((m == MSG_SUMMONING || m == MSG_SPSUMMONING || m == MSG_FLIPSUMMONING || m == MSG_CHAINING || m == MSG_POS_CHANGE) && n >= 4) {
          uint32_t code = p[0] | (p[1] << 8) | (p[2] << 16) | ((uint32_t)p[3] << 24); ctx_turn.push_back(((uint64_t)m << 32) | code);
        }
        else if (m == MSG_NEW_PHASE) { phase = p[0] | (p[1] << 8); ctx_next = 0; ctx_attack.clear(); }
        else if (m == MSG_ATTACK && n >= 20) {   // attacker loc_info, target loc_info (con u8, loc u8, seq u32, pos u32)
          auto u32 = [&](size_t o) { return (uint32_t)(p[o] | (p[o + 1] << 8) | (p[o + 2] << 16) | ((uint32_t)p[o + 3] << 24)); };
          ctx_attack = {p[0], p[1], u32(6), code_at(p[0], p[1], u32(2)), p[10], p[11], u32(16), p[11] ? code_at(p[10], p[11], u32(12)) : 0};
          ctx_turn.push_back(((uint64_t)MSG_ATTACK << 32) | code_at(p[0], p[1], u32(2)));
        }
        else if (m == MSG_WIN) { winner = p[0]; }
        else if (m == MSG_RETRY) { err = "engine rejected our response (MSG_RETRY)"; return false; }
      }
      if (status == OCG_DUEL_STATUS_END || winner >= 0) { finished = true; return false; }
      if (status == OCG_DUEL_STATUS_AWAITING) {
        if (!got_request) { err = "awaiting but last frame not a request"; return false; }
        has_request = true; return true;
      }
    }
  }
  void respond(const std::vector<uint8_t>& r) {
    if (r.size() >= 4 && (last_msg == MSG_SELECT_IDLECMD || last_msg == MSG_SELECT_BATTLECMD)) {
      int32_t v; memcpy(&v, r.data(), 4); int t = v & 0xFFFF;
      if (last_msg == MSG_SELECT_IDLECMD && (t == 6 || t == 7)) ctx_next = 0x100 | t;
      if (last_msg == MSG_SELECT_BATTLECMD && (t == 2 || t == 3)) ctx_next = 0x200 | t;
    }
    // every choice except the zone (zones never matter): the main/battle choice
    // itself is pending during its sub-prompts (summon vs set Zaborg both ask
    // for the tribute first), and the list is cleared at the next quiet prompt
    if (has_request && last_msg != MSG_SELECT_PLACE && last_msg != MSG_SELECT_DISFIELD)
      note_choice(r);
    responses.push_back(r); has_request = false; OCG_DuelSetResponse(d, r.data(), r.size());
  }
  void note_choice(const std::vector<uint8_t>& r);
  uint32_t code_at(int con, int loc, uint32_t seq) {
    std::vector<Card> v; query_location(con, loc, Q_CODE | Q_POSITION, v); return seq < v.size() ? v[seq].code : 0;
  }

  // ---- queries
  static void parse_location(const uint8_t* buf, size_t n, std::vector<Card>& out) {
    size_t pos = 4;
    while (pos + 2 <= n) {
      int16_t size = buf[pos] | (buf[pos + 1] << 8);
      if (size == 0) { out.push_back(Card()); pos += 2; continue; }
      Card c; c.exists = true;
      while (pos + 2 <= n) {
        uint16_t sz = buf[pos] | (buf[pos + 1] << 8); pos += 2;
        uint32_t flag = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16) | ((uint32_t)buf[pos + 3] << 24);
        size_t off = pos + 4; pos += sz;
        if (flag == Q_END) break;
        uint32_t v = buf[off] | (buf[off + 1] << 8) | (buf[off + 2] << 16) | ((uint32_t)buf[off + 3] << 24);
        if (flag == Q_CODE) c.code = v; else if (flag == Q_POSITION) c.position = v;
        else if (flag == Q_LEVEL) c.level = v; else if (flag == Q_ATTACK) c.attack = (int32_t)v;
        else if (flag == Q_DEFENSE) c.defense = (int32_t)v;
      }
      out.push_back(c);
    }
  }
  void query_location(int player, uint32_t loc, uint32_t flags, std::vector<Card>& out) {
    OCG_QueryInfo q{}; q.flags = flags; q.con = player; q.loc = loc; q.seq = 0; q.overlay_seq = 0;
    uint32_t len = 0; const uint8_t* buf = (const uint8_t*)OCG_DuelQueryLocation(d, &len, &q);
    if (buf && len) parse_location(buf, len, out);
  }
  void snapshot(PlayerState ps[2]) {
    uint32_t len = 0; const uint8_t* buf = (const uint8_t*)OCG_DuelQueryField(d, &len);
    size_t pos = 4;
    for (int p = 0; p < 2; p++) {
      ps[p] = PlayerState();
      ps[p].lp = (int32_t)(buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16) | ((uint32_t)buf[pos + 3] << 24));
      pos += 4;
      for (int i = 0; i < 15; i++) { uint8_t ex = buf[pos]; pos += 1; if (ex) pos += 5; }
      pos += 24;
    }
    for (int p = 0; p < 2; p++) {
      query_location(p, LOC_MZONE, CARD_QUERY_FLAGS, ps[p].mzone);
      query_location(p, LOC_SZONE, CARD_QUERY_FLAGS, ps[p].szone);
      query_location(p, LOC_HAND, CARD_QUERY_FLAGS, ps[p].hand);
      query_location(p, LOC_GRAVE, CARD_QUERY_FLAGS, ps[p].grave);
      query_location(p, LOC_REMOVED, CARD_QUERY_FLAGS, ps[p].removed);
      query_location(p, LOC_DECK, CARD_QUERY_FLAGS, ps[p].deck);
      query_location(p, LOC_EXTRA, CARD_QUERY_FLAGS, ps[p].extra);
    }
  }
  // 128-bit fingerprint of the GAME state (two independent FNV-1a streams).
  // Zone-agnostic: in GOAT the slot a card sits in never matters, so "set A
  // then B" and "set B then A" must fingerprint alike. Per location the card
  // records are sorted before hashing (the deck keeps its order: draws
  // matter); the field layout is replaced by LP, counts and the chain (with
  // zone sequences masked); the prompt enters as `prompt` (message type,
  // player, limits and the SORTED candidate signatures), not its raw bytes.
  void state_key(uint8_t out[16], const std::vector<uint64_t>& prompt) {
    uint64_t h1 = 1469598103934665603ULL, h2 = 0x9E3779B97F4A7C15ULL;
    auto mix = [&](const uint8_t* p, size_t n) {
      for (size_t i = 0; i < n; i++) { h1 = (h1 ^ p[i]) * 1099511628211ULL; h2 = (h2 ^ p[i]) * 0xC2B2AE3D27D4EB4FULL; h2 ^= h2 >> 29; }
    };
    uint8_t hdr[4] = {(uint8_t)(turn & 0xFF), (uint8_t)((phase >> 8) & 0xFF), (uint8_t)(phase & 0xFF), (uint8_t)turn_player};
    mix(hdr, 4);
    mix((const uint8_t*)&ctx_next, 4); for (uint64_t v : ctx_attack) mix((const uint8_t*)&v, 8);
    { uint16_t ns = ctx_sel.size(); mix((const uint8_t*)&ns, 2); for (uint64_t v : ctx_sel) mix((const uint8_t*)&v, 8); }
    { std::vector<uint64_t> ev = ctx_turn; std::sort(ev.begin(), ev.end()); uint16_t ne = ev.size(); mix((const uint8_t*)&ne, 2); for (uint64_t v : ev) mix((const uint8_t*)&v, 8); }
    for (uint64_t v : prompt) mix((const uint8_t*)&v, 8);
    uint32_t len = 0; const uint8_t* buf = (const uint8_t*)OCG_DuelQueryField(d, &len);
    if (buf && len) {
      size_t pos = 4;
      for (int p = 0; p < 2 && pos + 4 <= len; p++) {
        mix(buf + pos, 4); pos += 4;                                   // LP
        for (int i = 0; i < 15 && pos < len; i++) { uint8_t ex = buf[pos]; pos += 1; if (ex) pos += 5; }  // zone layout: skipped
        if (pos + 24 <= len) mix(buf + pos, 24); pos += 24;             // pile counts
      }
      if (pos + 4 <= len) {
        uint32_t nch = buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16) | ((uint32_t)buf[pos + 3] << 24);
        mix(buf + pos, 4); pos += 4;
        if (len - pos == nch * 28) {   // chain records: code con loc [seq] pos tcon tloc [tseq] desc
          for (uint32_t i = 0; i < nch; i++, pos += 28) { mix(buf + pos, 6); mix(buf + pos + 10, 6); mix(buf + pos + 20, 8); }
        } else mix(buf + pos, len - pos);
      }
    }
    for (int p = 0; p < 2; p++)
      for (uint32_t loc : {0x01u, 0x02u, 0x04u, 0x08u, 0x10u, 0x20u, 0x40u}) {
        OCG_QueryInfo q{}; q.flags = KEY_QUERY_FLAGS; q.con = p; q.loc = loc;
        uint32_t l2 = 0; const uint8_t* b2 = (const uint8_t*)OCG_DuelQueryLocation(d, &l2, &q);
        uint8_t lh[2] = {(uint8_t)p, (uint8_t)loc}; mix(lh, 2);
        if (!b2 || !l2) continue;
        std::vector<std::string> recs; size_t pos = 4;   // one record per card: [u16 sz][u32 flag][data]... up to Q_END
        while (pos + 2 <= l2) {
          uint16_t size = b2[pos] | (b2[pos + 1] << 8);
          if (size == 0) { pos += 2; continue; }   // empty zone
          size_t start = pos;
          while (pos + 6 <= l2) { uint16_t sz = b2[pos] | (b2[pos + 1] << 8); uint32_t flag = b2[pos + 2] | (b2[pos + 3] << 8) | (b2[pos + 4] << 16) | ((uint32_t)b2[pos + 5] << 24); pos += 2 + sz; if (flag == Q_END) break; }
          recs.emplace_back((const char*)b2 + start, std::min(pos, (size_t)l2) - start);
        }
        // deck and hand keep their order: the deck IS state (draws), and hand
        // order is the only visible trace of the engine's random generator
        // (shuffled whenever a card returns to hand), whose state decides later
        // random discards and shuffles; field, graves and extra are sorted
        if (loc != 0x01u && loc != 0x02u) std::sort(recs.begin(), recs.end());
        uint16_t nr = recs.size(); mix((const uint8_t*)&nr, 2);
        for (const std::string& r : recs) mix((const uint8_t*)r.data(), r.size());
      }
    memcpy(out, &h1, 8); memcpy(out + 8, &h2, 8);
  }
};

// ------------------------------------------------------- heuristic -------
static bool is_normal_spell(uint32_t code);
static bool is_equip_spell(uint32_t code);
static const double SET_DEAD_W = 0.3;  // v7: a set equip / set normal spell is worth this much of a card (mirrors ygo.state)
static bool card_type_has(uint32_t code, uint32_t bit) { auto it = g_cards.find(code); return it != g_cards.end() && (it->second.type & bit); }
static const double SET_LIVE_W = 1.0;     // v8: a set trap / quick-play is a whole card (mirrors ygo.state)
static const double FLIP_SET_BONUS = 0.3; // v8: face-down flip-effect monster = face-up value + this
static double monster_value(const Card& c, int version) {
  bool face_up = c.position & 0x5;
  if (version >= 8 && !face_up && card_type_has(c.code, 0x200000))
    return 1.0 + std::max(c.defense, 0) / 3000.0 + FLIP_SET_BONUS;
  if (version >= 4) {
    // v4: a token is worth a quarter of a card; real monsters keep v3
    auto it = g_cards.find(c.code);
    bool token = it != g_cards.end() && (it->second.type & 0x4000);
    if (token) return 0.25 * monster_value(c, 3);
  }
  if (version >= 3) {
    int stat = std::max((c.position & 0x3) ? c.attack : c.defense, 0);
    if (!face_up) return 1.0 + stat / 6000.0;
    return 1.0 + stat / 3000.0;
  }
  int stat = std::max(std::max(c.attack, c.defense), 0);
  if (version >= 2 && !face_up) return 1.0 + stat / 6000.0;
  return 1.0 + stat / 3000.0;
}
static const int EXPOSURE_FLOOR = 1800;  // v5: the opponent at least summons a beater next turn (mirrors ygo.state)
static const double LETHAL_W = 0.5;  // v9: raw-score penalty when next turn's on-board damage reaches my LP (mirrors ygo.state)
static long threat(const PlayerState& mine, const PlayerState& theirs, int floor) {
  int opp_atk = 0; long opp_total = 0; bool any_mine = false;
  for (const Card& c : theirs.mzone) if (c.exists && (c.position & 0x3)) { opp_atk = std::max(opp_atk, c.attack); opp_total += std::max(c.attack, 0); }
  opp_atk = std::max(opp_atk, floor); opp_total = std::max(opp_total, (long)floor);
  for (const Card& c : mine.mzone) if (c.exists) any_mine = true;
  if (!any_mine) return opp_total;
  long exp = 0; for (const Card& c : mine.mzone) if (c.exists && (c.position & 0x3)) exp += std::max(0, opp_atk - std::max(c.attack, 0));
  return exp;
}
static double exposure(const PlayerState& mine, const PlayerState& theirs, int floor) {
  int opp_atk = 0; long opp_total = 0; bool any_mine = false;
  for (const Card& c : theirs.mzone) if (c.exists && (c.position & 0x3)) { opp_atk = std::max(opp_atk, c.attack); opp_total += std::max(c.attack, 0); }
  opp_atk = std::max(opp_atk, floor); opp_total = std::max(opp_total, (long)floor);
  for (const Card& c : mine.mzone) if (c.exists) any_mine = true;
  if (!any_mine) return std::min<long>(opp_total, mine.lp) / 8000.0;
  long exp = 0;
  for (const Card& c : mine.mzone) if (c.exists && (c.position & 0x3)) exp += std::max(0, opp_atk - std::max(c.attack, 0));
  return std::min<long>(exp, mine.lp) / 8000.0;
}
static double heuristic_eval(const PlayerState ps[2], int me, int version) {
  double card_w, szone_w, lp_w;
  if (version >= 6) { card_w = 0.10; szone_w = 0.7; lp_w = 0.5; }  // v6: a card ~ 1600 LP (mirrors ygo.state)
  else if (version >= 3) { card_w = 0.05; szone_w = 0.7; lp_w = 0.5; }
  else { card_w = version < 2 ? 0.05 : 0.08; szone_w = version < 2 ? 0.7 : 0.9; lp_w = version < 2 ? 0.5 : 0.4; }
  double score = 0.0;
  for (int pid = 0; pid < 2; pid++) {
    double sign = pid == me ? 1.0 : -1.0;
    double material = 0.0;
    for (const Card& c : ps[pid].mzone) if (c.exists) material += monster_value(c, version);
    for (const Card& c : ps[pid].szone) if (c.exists) {
      bool fd = !(c.position & 0x5);
      bool dead_set = version >= 7 && fd && (is_equip_spell(c.code) || is_normal_spell(c.code));
      bool live_set = version >= 8 && fd && !dead_set && (card_type_has(c.code, 0x4) || card_type_has(c.code, 0x10000));
      material += dead_set ? SET_DEAD_W : (live_set ? SET_LIVE_W : szone_w);
    }
    material += 1.0 * ps[pid].hand.size();
    score += sign * (material * card_w + (ps[pid].lp / 8000.0) * lp_w);
    if ((int)ps[pid].deck.size() < 8) score -= sign * (8 - (int)ps[pid].deck.size()) * 0.03;
    if (version >= 3) score -= sign * 0.5 * lp_w * exposure(ps[pid], ps[1 - pid], version >= 5 ? EXPOSURE_FLOOR : 0);
    if (version >= 9 && threat(ps[pid], ps[1 - pid], EXPOSURE_FLOOR) >= ps[pid].lp) score -= sign * LETHAL_W;
  }
  return score;
}

// ------------------------------------------------ request parsing --------
struct Entry { uint32_t code = 0; uint8_t con = 0, loc = 0; uint32_t seq = 0, pos = 0; uint64_t desc = 0; uint8_t mode = 0; uint32_t extra = 0; };
struct Request {
  int msg = 0, player = 0;
  // idle/battle lists
  std::vector<Entry> lists[6];  // idle: summon, sp, repos, mset, sset, act ; battle: act, atk
  bool to_bp = false, to_ep = false, to_m2 = false;
  // generic
  bool cancelable = false, forced = false, finishable = false, overshoot = false, wide = false;
  uint32_t mn = 0, mx = 0, count = 0, flag = 0, acc = 0, code = 0, positions = 0;
  uint64_t available = 0; uint32_t timing = 0;
  std::vector<Entry> cards, must, sel, unsel;
  std::vector<uint64_t> options;  // option descs / announce values
  Entry card; bool has_card = false;
};
static void read_list(Rd& r, int seq_width, bool desc, int extra, std::vector<Entry>& out) {
  uint32_t n = r.u32();
  for (uint32_t i = 0; i < n; i++) {
    Entry e; e.code = r.u32(); e.con = r.u8(); e.loc = r.u8();
    e.seq = seq_width == 4 ? r.u32() : r.u8();
    if (desc) { e.desc = r.u64(); e.mode = r.u8(); }
    if (extra == 1) e.extra = r.u8(); else if (extra == 2) e.extra = r.u16();
    out.push_back(e);
  }
}
static void read_loc_list(Rd& r, bool extra_u32, std::vector<Entry>& out) {
  uint32_t n = r.u32();
  for (uint32_t i = 0; i < n; i++) {
    Entry e; e.code = r.u32(); e.con = r.u8(); e.loc = r.u8(); e.seq = r.u32(); e.pos = r.u32();
    if (extra_u32) e.extra = r.u32();
    out.push_back(e);
  }
}
static bool parse_request(int msg, const std::vector<uint8_t>& raw, Request& q, std::string& err) {
  Rd r(raw.data(), raw.size());
  q = Request(); q.msg = msg;
  switch (msg) {
    case MSG_SELECT_BATTLECMD:
      q.player = r.u8(); read_list(r, 4, true, 0, q.lists[0]); read_list(r, 1, false, 1, q.lists[1]);
      q.to_m2 = r.u8(); q.to_ep = r.u8(); return true;
    case MSG_SELECT_IDLECMD:
      q.player = r.u8();
      read_list(r, 4, false, 0, q.lists[0]); read_list(r, 4, false, 0, q.lists[1]); read_list(r, 1, false, 0, q.lists[2]);
      read_list(r, 4, false, 0, q.lists[3]); read_list(r, 4, false, 0, q.lists[4]); read_list(r, 4, true, 0, q.lists[5]);
      q.to_bp = r.u8(); q.to_ep = r.u8(); r.u8(); return true;
    case MSG_SELECT_EFFECTYN:
      q.player = r.u8(); q.card.code = r.u32(); q.card.con = r.u8(); q.card.loc = r.u8(); q.card.seq = r.u32();
      q.card.pos = r.u32(); q.options.push_back(r.u64()); q.has_card = true; return true;
    case MSG_SELECT_YESNO: q.player = r.u8(); q.options.push_back(r.u64()); return true;
    case MSG_SELECT_OPTION: { q.player = r.u8(); int n = r.u8(); for (int i = 0; i < n; i++) q.options.push_back(r.u64()); return true; }
    case MSG_SELECT_CARD:
      q.player = r.u8(); q.cancelable = r.u8(); q.mn = r.u32(); q.mx = r.u32(); read_loc_list(r, false, q.cards); return true;
    case MSG_SELECT_CHAIN: {
      q.player = r.u8(); r.u8(); q.forced = r.u8(); q.timing = r.u32(); q.timing |= r.u32();
      uint32_t n = r.u32();
      for (uint32_t i = 0; i < n; i++) { Entry e; e.code = r.u32(); e.con = r.u8(); e.loc = r.u8(); e.seq = r.u32(); e.pos = r.u32(); e.desc = r.u64(); e.mode = r.u8(); q.cards.push_back(e); }
      return true; }
    case MSG_SELECT_PLACE: case MSG_SELECT_DISFIELD:
      q.player = r.u8(); q.count = r.u8(); q.flag = r.u32(); return true;
    case MSG_SELECT_POSITION: q.player = r.u8(); q.code = r.u32(); q.positions = r.u8(); return true;
    case MSG_SELECT_TRIBUTE:
      q.player = r.u8(); q.cancelable = r.u8(); q.mn = r.u32(); q.mx = r.u32(); read_list(r, 4, false, 1, q.cards); return true;
    case MSG_SORT_CARD: case MSG_SORT_CHAIN: {
      q.player = r.u8(); uint32_t n = r.u32();
      for (uint32_t i = 0; i < n; i++) { Entry e; e.code = r.u32(); e.con = r.u8(); e.loc = r.u32(); e.seq = r.u32(); q.cards.push_back(e); }
      return true; }
    case MSG_SELECT_COUNTER:
      q.player = r.u8(); q.code = r.u16(); q.count = r.u16(); read_list(r, 1, false, 2, q.cards); return true;
    case MSG_SELECT_SUM:
      q.player = r.u8(); q.overshoot = r.u8(); q.acc = r.u32(); q.mn = r.u32(); q.mx = r.u32();
      read_loc_list(r, true, q.must); read_loc_list(r, true, q.cards); return true;
    case MSG_SELECT_UNSELECT_CARD:
      q.player = r.u8(); q.finishable = r.u8(); q.cancelable = r.u8(); q.mn = r.u32(); q.mx = r.u32();
      read_loc_list(r, false, q.sel); read_loc_list(r, false, q.unsel); return true;
    case MSG_ANNOUNCE_RACE: q.player = r.u8(); q.count = r.u8(); q.available = r.u64(); q.wide = true; return true;
    case MSG_ANNOUNCE_ATTRIB: q.player = r.u8(); q.count = r.u8(); q.available = r.u32(); q.wide = false; return true;
    case MSG_ANNOUNCE_CARD: { q.player = r.u8(); int n = r.u8(); for (int i = 0; i < n; i++) q.options.push_back(r.u64()); return true; }
    case MSG_ANNOUNCE_NUMBER: { q.player = r.u8(); int n = r.u8(); for (int i = 0; i < n; i++) q.options.push_back(r.u64()); return true; }
    case MSG_ROCK_PAPER_SCISSORS: q.player = r.u8(); return true;
    default: err = "unhandled request msg " + std::to_string(msg); return false;
  }
}

// --------------------------------------------- candidate responses -------
typedef std::vector<uint8_t> Resp;
static Resp pack_i32(int32_t v) { Resp r(4); memcpy(r.data(), &v, 4); return r; }
static Resp pack_indices(const std::vector<uint32_t>& idx) {
  Buf b; b.i32(0); b.u32(idx.size()); for (uint32_t i : idx) b.u32(i); return b.d;
}
// SelectSum solutions (port of messages.SelectSum.solutions)
static void sum_values(const Entry& e, std::vector<uint32_t>& out) {
  uint32_t o1 = e.extra & 0xFFFF, o2 = e.extra >> 16;
  out = {o1}; if (o2) out.push_back(o2);
}
static bool sum_check(const std::vector<std::vector<uint32_t>>& opts, size_t i, uint32_t acc) {
  if (acc == 0 || i == opts.size()) return false;
  if (i + 1 == opts.size()) return std::find(opts[i].begin(), opts[i].end(), acc) != opts[i].end();
  for (uint32_t v : opts[i]) if (acc > v && sum_check(opts, i + 1, acc - v)) return true;
  return false;
}
static void sum_solutions(const Request& q, size_t limit, std::vector<std::vector<uint32_t>>& results) {
  std::vector<std::vector<uint32_t>> base, vals;
  for (const Entry& e : q.must) { std::vector<uint32_t> v; sum_values(e, v); base.push_back(v); }
  for (const Entry& e : q.cards) { std::vector<uint32_t> v; sum_values(e, v); vals.push_back(v); }
  size_t n = vals.size();
  auto ok = [&](const std::vector<uint32_t>& chosen) {
    std::vector<std::vector<uint32_t>> opts = base;
    for (uint32_t i : chosen) opts.push_back(vals[i]);
    if (q.overshoot) {
      if (opts.empty()) return false;
      uint64_t smin = 0, smax = 0; uint32_t mmin = UINT32_MAX;
      for (auto& o : opts) { uint32_t mn = *std::min_element(o.begin(), o.end()), mx = *std::max_element(o.begin(), o.end()); smin += mn; smax += mx; mmin = std::min(mmin, mn); }
      return smax >= q.acc && smin - mmin < q.acc;
    }
    return !opts.empty() && sum_check(opts, 0, q.acc);
  };
  size_t lo = q.overshoot ? 0 : q.mn, hi = q.overshoot ? n : std::min<size_t>(q.mx, n);
  for (size_t k = lo; k <= hi; k++) {
    // combinations of n choose k
    if (k > n) break;
    std::vector<uint32_t> idx(k); for (size_t i = 0; i < k; i++) idx[i] = i;
    while (true) {
      if (ok(idx)) { results.push_back(idx); if (limit && results.size() >= limit) return; }
      int i = (int)k - 1;
      while (i >= 0 && idx[i] == n - k + i) i--;
      if (i < 0) break;
      idx[i]++;
      for (size_t j = i + 1; j < k; j++) idx[j] = idx[j - 1] + 1;
    }
  }
}
static bool has_options(const Request& q) { return q.msg == MSG_SELECT_BATTLECMD || q.msg == MSG_SELECT_IDLECMD; }
static void enumerate_options(const Request& q, std::vector<Resp>& out) {
  if (q.msg == MSG_SELECT_BATTLECMD) {
    for (size_t i = 0; i < q.lists[0].size(); i++) out.push_back(pack_i32(0 | (i << 16)));
    for (size_t i = 0; i < q.lists[1].size(); i++) out.push_back(pack_i32(1 | (i << 16)));
    if (q.to_m2) out.push_back(pack_i32(2)); if (q.to_ep) out.push_back(pack_i32(3));
  } else {
    for (int t = 0; t < 6; t++) for (size_t i = 0; i < q.lists[t].size(); i++) out.push_back(pack_i32(t | (i << 16)));
    if (q.to_bp) out.push_back(pack_i32(6)); if (q.to_ep) out.push_back(pack_i32(7));
  }
}
static void free_places(const Request& q, std::vector<std::array<uint8_t, 3>>& places) {
  for (int side = 0; side < 2; side++) {
    int player = side == 0 ? q.player : 1 - q.player; int base = side * 16;
    for (int seq = 0; seq < 7; seq++) if (!((q.flag >> (base + seq)) & 1)) places.push_back({(uint8_t)player, (uint8_t)LOC_MZONE, (uint8_t)seq});
    for (int seq = 0; seq < 8; seq++) if (!((q.flag >> (base + 8 + seq)) & 1)) places.push_back({(uint8_t)player, (uint8_t)LOC_SZONE, (uint8_t)seq});
  }
}
static bool sample_response(const Request& q, std::mt19937_64& rng, Resp& out, std::string& err) {
  auto rnd = [&](uint64_t n) { return n ? (uint64_t)(rng() % n) : 0; };
  switch (q.msg) {
    case MSG_SELECT_EFFECTYN: case MSG_SELECT_YESNO: out = pack_i32(rnd(2)); return true;
    case MSG_SELECT_OPTION: out = pack_i32(rnd(q.options.size())); return true;
    case MSG_SELECT_CARD: {
      size_t n = q.cards.size(); size_t lo = std::min<size_t>(q.mn, n), hi = std::min<size_t>(q.mx, n);
      size_t k = hi >= lo ? lo + rnd(hi - lo + 1) : lo; k = std::max<size_t>(k, 1); k = std::min(k, n);
      std::vector<uint32_t> idx(n); for (size_t i = 0; i < n; i++) idx[i] = i;
      std::shuffle(idx.begin(), idx.end(), rng); idx.resize(k); out = pack_indices(idx); return true; }
    case MSG_SELECT_CHAIN: {
      if (q.forced) { out = pack_i32(rnd(q.cards.size())); return true; }
      uint64_t k = rnd(q.cards.size() + 1); out = pack_i32(k == 0 ? -1 : (int32_t)(k - 1)); return true; }
    case MSG_SELECT_PLACE: case MSG_SELECT_DISFIELD: {
      std::vector<std::array<uint8_t, 3>> places; free_places(q, places);
      std::shuffle(places.begin(), places.end(), rng);
      size_t k = std::min<size_t>(q.count, places.size());
      Buf b; for (size_t i = 0; i < k; i++) { b.u8(places[i][0]); b.u8(places[i][1]); b.u8(places[i][2]); }
      out = b.d; return true; }
    case MSG_SELECT_POSITION: {
      std::vector<int> opts; for (int p : {1, 2, 4, 8}) if (q.positions & p) opts.push_back(p);
      if (opts.empty()) { err = "no position"; return false; }
      out = pack_i32(opts[rnd(opts.size())]); return true; }
    case MSG_SELECT_TRIBUTE: {
      std::vector<uint32_t> idx(q.cards.size()); for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
      std::shuffle(idx.begin(), idx.end(), rng);
      std::vector<uint32_t> chosen; uint32_t total = 0;
      for (uint32_t i : idx) { if (total >= q.mn || chosen.size() >= q.mx) break; chosen.push_back(i); total += q.cards[i].extra; }
      out = pack_indices(chosen); return true; }
    case MSG_SORT_CARD: case MSG_SORT_CHAIN: out = {0xFF}; return true;
    case MSG_SELECT_COUNTER: {
      int need = q.count; Buf b;
      for (size_t i = 0; i < q.cards.size(); i++) {
        int remaining = 0; for (size_t j = i + 1; j < q.cards.size(); j++) remaining += q.cards[j].extra;
        int lo = std::max(0, need - remaining), hi = std::min<int>(q.cards[i].extra, need);
        int take = hi >= lo ? lo + (int)rnd(hi - lo + 1) : lo;
        b.i16(take); need -= take;
      }
      out = b.d; return true; }
    case MSG_SELECT_SUM: {
      std::vector<std::vector<uint32_t>> sols; sum_solutions(q, 64, sols);
      if (sols.empty()) { err = "SelectSum: no solution"; return false; }
      out = pack_indices(sols[rnd(sols.size())]); return true; }
    case MSG_SELECT_UNSELECT_CARD: {
      // never offer "unselect" (it only lets the search toggle forever);
      // fall back to it only when nothing is selectable and finish is not allowed
      size_t nsel = q.sel.size();
      size_t total = nsel + (q.finishable ? 1 : 0);
      if (total == 0) total = q.unsel.size();
      size_t k = rnd(total);
      if (q.finishable && k == nsel) out = pack_i32(-1);
      else { Buf b; b.i32(1); b.i32(k); out = b.d; }
      return true; }
    case MSG_ANNOUNCE_RACE: case MSG_ANNOUNCE_ATTRIB: {
      std::vector<int> avail; for (int b = 0; b < 64; b++) if ((q.available >> b) & 1) avail.push_back(b);
      std::shuffle(avail.begin(), avail.end(), rng);
      uint64_t bits = 0; for (size_t i = 0; i < std::min<size_t>(q.count, avail.size()); i++) bits |= 1ULL << avail[i];
      Buf b; if (q.wide) b.u64(bits); else b.u32(bits); out = b.d; return true; }
    case MSG_ANNOUNCE_NUMBER: out = pack_i32(rnd(q.options.size())); return true;
    case MSG_ROCK_PAPER_SCISSORS: out = pack_i32(1 + rnd(3)); return true;
    case MSG_ANNOUNCE_CARD: err = "AnnounceCard unsupported"; return false;
    default: err = "cannot sample msg " + std::to_string(q.msg); return false;
  }
}
static bool g_chain_gate = true;
static const uint32_t CHAIN_TIMINGS = 0x40 | 0x80 | 0x100 | 0x1000 | 0x20 | 0x4;
static int chain_links(OCG_Duel d) {
  uint32_t len = 0; const uint8_t* buf = (const uint8_t*)OCG_DuelQueryField(d, &len);
  if (!buf || !len) return 0;
  size_t pos = 4;
  for (int p = 0; p < 2; p++) { pos += 4; for (int i = 0; i < 15; i++) { uint8_t ex = buf[pos]; pos += 1; if (ex) pos += 5; } pos += 24; }
  if (pos + 4 > len) return 0;
  return (int)(buf[pos] | (buf[pos + 1] << 8) | (buf[pos + 2] << 16) | ((uint32_t)buf[pos + 3] << 24));
}
// ---- interchangeable candidates: merge by what the response does -----
static bool g_dedup = true, g_set_spells = false;
static inline int32_t rd_i32(const Resp& r, size_t off) { int32_t v = 0; if (off + 4 <= r.size()) memcpy(&v, r.data() + off, 4); return v; }
static inline uint32_t rd_u32(const Resp& r, size_t off) { uint32_t v = 0; if (off + 4 <= r.size()) memcpy(&v, r.data() + off, 4); return v; }
static bool is_normal_spell(uint32_t code) {
  auto it = g_cards.find(code); if (it == g_cards.end()) return false;
  uint32_t t = it->second.type; return (t & 0x2) && !(t & 0xF0080);
}
static bool is_equip_spell(uint32_t code) {
  auto it = g_cards.find(code); if (it == g_cards.end()) return false;
  uint32_t t = it->second.type; return (t & 0x2) && (t & 0x40000);
}
static void mzone_positions(OCG_Duel d, std::vector<Card> mz[2]) {
  for (int p = 0; p < 2; p++) {
    OCG_QueryInfo q{}; q.flags = 0x1 | 0x2; q.con = p; q.loc = LOC_MZONE; q.seq = 0; q.overlay_seq = 0;
    uint32_t len = 0; const uint8_t* buf = (const uint8_t*)OCG_DuelQueryLocation(d, &len, &q);
    mz[p].clear(); if (buf && len) Duel::parse_location(buf, len, mz[p]);
  }
}
static inline uint32_t canon(uint32_t code) { auto it = g_cards.find(code); return (it != g_cards.end() && it->second.alias) ? it->second.alias : code; }
typedef std::vector<uint64_t> CandKey;
// mirrors ygo.duel.candidate_signature: zone index dropped, position kept
static CandKey cand_key(const Request& q, const Resp& r, const std::vector<Card>* mz) {
  CandKey k; k.push_back(q.msg);
  switch (q.msg) {
    case MSG_SELECT_IDLECMD: {
      int32_t v = rd_i32(r, 0); int t = v & 0xFFFF, s = v >> 16; k.push_back(t);
      if (t >= 6 || s < 0 || s >= (int)q.lists[t].size()) return k;
      const Entry& e = q.lists[t][s];
      if (t == 2) {
        bool known = mz && e.con < 2 && e.seq < mz[e.con].size() && mz[e.con][e.seq].exists;
        if (!known) { k.push_back(canon(e.code)); k.push_back(e.con); k.push_back(e.seq); return k; }
        k.push_back(canon(e.code)); k.push_back(mz[e.con][e.seq].position); return k;
      }
      k.push_back(canon(e.code)); k.push_back(e.loc); if (t == 5) k.push_back(e.desc); return k; }
    case MSG_SELECT_BATTLECMD: {
      int32_t v = rd_i32(r, 0); int t = v & 0xFFFF, s = v >> 16; k.push_back(t);
      if (t == 0 && s < (int)q.lists[0].size()) { k.push_back(canon(q.lists[0][s].code)); k.push_back(q.lists[0][s].desc); }
      else if (t == 1 && s < (int)q.lists[1].size()) { k.push_back(canon(q.lists[1][s].code)); k.push_back(q.lists[1][s].extra); }
      return k; }
    case MSG_SELECT_CHAIN: {
      int32_t v = rd_i32(r, 0); if (v < 0 || v >= (int)q.cards.size()) { k.push_back(0xFFFFFFFFull); return k; }
      const Entry& e = q.cards[v]; k.push_back(canon(e.code)); k.push_back(e.con); k.push_back(e.loc); k.push_back(e.desc); return k; }
    case MSG_SELECT_CARD: case MSG_SELECT_TRIBUTE: case MSG_SELECT_SUM: {
      if (rd_i32(r, 0) == -1) { k.push_back(0xFFFFFFFEull); return k; }
      uint32_t n = rd_u32(r, 4); std::vector<std::array<uint64_t, 5>> sel;
      for (uint32_t i = 0; i < n; i++) { uint32_t idx = rd_u32(r, 8 + 4 * i); if (idx < q.cards.size()) { const Entry& e = q.cards[idx]; sel.push_back({canon(e.code), e.con, e.loc, e.pos, e.extra}); } }
      std::sort(sel.begin(), sel.end());
      for (auto& a : sel) for (uint64_t x : a) k.push_back(x);
      return k; }
    case MSG_SELECT_UNSELECT_CARD: {
      if (r.size() == 4) { k.push_back(1); return k; }
      int32_t i = rd_i32(r, 4); size_t ns = q.sel.size();
      if (i < 0 || i >= (int)(ns + q.unsel.size())) { for (uint8_t b : r) k.push_back(b); return k; }
      const Entry& e = (size_t)i < ns ? q.sel[i] : q.unsel[i - ns];
      k.push_back((size_t)i >= ns); k.push_back(canon(e.code)); k.push_back(e.con); k.push_back(e.loc); k.push_back(e.pos); return k; }
    default: for (uint8_t b : r) k.push_back(b); return k;
  }
}
void Duel::note_choice(const std::vector<uint8_t>& r) {
  Request q; std::string err; if (!parse_request(last_msg, last_raw, q, err)) return;
  CandKey k = cand_key(q, r, nullptr); ctx_sel.push_back(0xC0DE0000ull | last_msg); ctx_sel.insert(ctx_sel.end(), k.begin(), k.end());
}
static void dedupe_candidates(const Request& q, std::vector<Resp>& out, OCG_Duel d) {
  if (!g_set_spells && q.msg == MSG_SELECT_IDLECMD && !q.lists[4].empty()) {
    std::vector<Resp> keep;
    for (const Resp& r : out) { int32_t v = rd_i32(r, 0); int t = v & 0xFFFF, s = v >> 16;
      if (t == 4 && s < (int)q.lists[4].size() && is_normal_spell(q.lists[4][s].code)) continue; keep.push_back(r); }
    if (!keep.empty()) out.swap(keep);
  }
  if (!g_dedup) return;
  if (!has_options(q)) std::sort(out.begin(), out.end());  // canonical order for sampled prompts (mirrors ygo.duel)
  std::vector<Card> mz[2]; const std::vector<Card>* mzp = nullptr;
  if (q.msg == MSG_SELECT_IDLECMD && !q.lists[2].empty()) { mzone_positions(d, mz); mzp = mz; }
  std::vector<CandKey> seen; std::vector<Resp> keep;
  for (const Resp& r : out) { CandKey k = cand_key(q, r, mzp); if (std::find(seen.begin(), seen.end(), k) != seen.end()) continue; seen.push_back(k); keep.push_back(r); }
  out.swap(keep);
}
static std::vector<CandKey> candidate_sigs(const Request& q, const std::vector<Resp>& cands, OCG_Duel d) {
  std::vector<Card> mz[2]; const std::vector<Card>* mzp = nullptr;
  if (q.msg == MSG_SELECT_IDLECMD && !q.lists[2].empty()) { mzone_positions(d, mz); mzp = mz; }
  std::vector<CandKey> out; for (const Resp& c : cands) out.push_back(cand_key(q, c, mzp)); return out;
}
static uint64_t sig_hash(const CandKey& k) { uint64_t h = 1469598103934665603ULL; for (uint64_t v : k) for (int i = 0; i < 8; i++) h = (h ^ ((v >> (8 * i)) & 0xFF)) * 1099511628211ULL; return h; }
// candidate sampling for wide prompts is seeded by the prompt itself, so the
// same state always yields the same sample whatever search (seed) asks: a
// reused tree's stored signatures then match on replay
static uint64_t sample_seed(const Duel& d) { uint64_t h = 1469598103934665603ULL ^ (uint64_t)d.turn; for (uint8_t b : d.last_raw) h = (h ^ b) * 1099511628211ULL; return h; }
static bool candidate_responses(const Request& q, std::mt19937_64& rng, int cap, std::vector<Resp>& out, std::string& err, OCG_Duel d) {
  if (g_chain_gate && q.msg == MSG_SELECT_CHAIN && !q.forced && !q.cards.empty()
      && !(q.timing & CHAIN_TIMINGS) && chain_links(d) == 0) {
    out.push_back(pack_i32(-1)); return true;   // auto-pass: gate closed
  }
  if (g_chain_gate && (q.msg == MSG_SELECT_PLACE || q.msg == MSG_SELECT_DISFIELD) && q.count == 1) {
    std::vector<std::array<uint8_t, 3>> places; free_places(q, places);
    if (!places.empty()) { Buf b; b.u8(places[0][0]); b.u8(places[0][1]); b.u8(places[0][2]); out.push_back(b.d); return true; }
  }
  if (has_options(q)) { enumerate_options(q, out); dedupe_candidates(q, out, d); return true; }
  for (int t = 0; t < cap * 4 && (int)out.size() < cap; t++) {
    Resp r; if (!sample_response(q, rng, r, err)) return false;
    if (std::find(out.begin(), out.end(), r) == out.end()) out.push_back(r);
  }
  dedupe_candidates(q, out, d);
  return true;
}

// ----------------------------------------------------- features ----------
static inline int16_t vocab_idx(uint32_t code) { auto it = g_vocab.find(code); return it == g_vocab.end() ? 0 : it->second; }
static inline int stat_bucket(int v) { return v < 0 ? 0 : std::min(v / 100, 45) + 1; }
static void encode_state(const Duel& d, const PlayerState ps[2], int player, Buf& b) {
  int16_t cards[MAX_CARDS][CARD_COLS]; memset(cards, 0, sizeof(cards));
  int row = 0;
  for (int k = 0; k < 2; k++) {
    int pid = k == 0 ? player : 1 - player; int rel = k;
    const std::vector<Card>* zones[6] = {&ps[pid].mzone, &ps[pid].szone, &ps[pid].hand, &ps[pid].grave, &ps[pid].removed, &ps[pid].extra};
    for (int z = 0; z < 6; z++) for (const Card& c : *zones[z]) {
      if (!c.exists || row >= MAX_CARDS) continue;
      cards[row][0] = vocab_idx(c.code); cards[row][1] = z + 1; cards[row][2] = rel; cards[row][3] = c.position & 0xF;
      cards[row][4] = std::min<uint32_t>(c.level, 12); cards[row][5] = stat_bucket(c.attack); cards[row][6] = stat_bucket(c.defense);
      row++;
    }
  }
  b.raw((const uint8_t*)cards, sizeof(cards));
  const PlayerState& me = ps[player]; const PlayerState& opp = ps[1 - player];
  auto cnt = [](const std::vector<Card>& v) { int n = 0; for (const Card& c : v) if (c.exists) n++; return n; };
  float g[16] = {me.lp / 8000.0f, opp.lp / 8000.0f, me.hand.size() / 10.0f, opp.hand.size() / 10.0f,
    me.deck.size() / 40.0f, opp.deck.size() / 40.0f, me.grave.size() / 40.0f, opp.grave.size() / 40.0f,
    cnt(me.mzone) / 5.0f, cnt(opp.mzone) / 5.0f, std::min(d.turn, 30) / 30.0f, d.turn_player == player ? 1.0f : 0.0f,
    (d.phase & 0x4) ? 1.0f : 0.0f, (d.phase & 0x98) ? 1.0f : 0.0f, (d.phase & 0x100) ? 1.0f : 0.0f, (d.phase & 0x200) ? 1.0f : 0.0f};
  for (float v : g) b.f32(v);
}
static int32_t le_i32(const Resp& r, size_t off = 0) { int32_t v = 0; memcpy(&v, r.data() + off, std::min<size_t>(4, r.size() - off)); return v; }
static void encode_actions(const Request& q, const std::vector<Resp>& resps, Buf& b) {
  for (const Resp& resp : resps) {
    int kind = ACT_MISC, extra = 0; std::vector<uint32_t> codes;
    int32_t t;
    switch (q.msg) {
      case MSG_SELECT_IDLECMD: {
        t = le_i32(resp); int s = t >> 16; t &= 0xFFFF; kind = t < 9 ? IDLE_KINDS[t] : ACT_MISC;
        if (t < 6 && s < (int)q.lists[t].size()) codes.push_back(q.lists[t][s].code); break; }
      case MSG_SELECT_BATTLECMD: {
        t = le_i32(resp); int s = t >> 16; t &= 0xFFFF; kind = t < 4 ? BATTLE_KINDS[t] : ACT_MISC;
        if (t < 2 && s < (int)q.lists[t].size()) codes.push_back(q.lists[t][s].code); break; }
      case MSG_SELECT_CHAIN: {
        int32_t idx = le_i32(resp);
        if (idx < 0) kind = ACT_DECLINE; else { kind = ACT_CHAIN; if (idx < (int)q.cards.size()) codes.push_back(q.cards[idx].code); }
        break; }
      case MSG_SELECT_EFFECTYN: case MSG_SELECT_YESNO:
        kind = le_i32(resp) ? ACT_YES : ACT_NO; if (q.has_card) codes.push_back(q.card.code); break;
      case MSG_SELECT_OPTION: kind = ACT_OPTION; extra = le_i32(resp); break;
      case MSG_SELECT_CARD: case MSG_SELECT_TRIBUTE: case MSG_SELECT_SUM: {
        if (resp.size() >= 4 && le_i32(resp) == -1) kind = ACT_CANCEL;
        else {
          kind = ACT_SELECT; uint32_t n = resp.size() >= 8 ? (uint32_t)le_i32(resp, 4) : 0;
          for (uint32_t k = 0; k < n && 12 + 4 * k <= resp.size(); k++) { uint32_t i = (uint32_t)le_i32(resp, 8 + 4 * k); if (i < q.cards.size()) codes.push_back(q.cards[i].code); }
          extra = n;
        }
        break; }
      case MSG_SELECT_UNSELECT_CARD: {
        if (resp.size() == 4) kind = ACT_CANCEL;
        else { kind = ACT_SELECT; int32_t idx = le_i32(resp, 4); size_t ns = q.sel.size();
          if (idx >= 0 && idx < (int)(ns + q.unsel.size())) codes.push_back((size_t)idx < ns ? q.sel[idx].code : q.unsel[idx - ns].code); }
        break; }
      case MSG_SELECT_POSITION: kind = ACT_POSITION; extra = le_i32(resp); codes.push_back(q.code); break;
      case MSG_SELECT_PLACE: case MSG_SELECT_DISFIELD: kind = ACT_PLACE; if (resp.size() >= 3) extra = resp[0] * 100 + resp[1] * 10 + resp[2]; break;
      default: break;
    }
    b.i16(kind); b.i16(q.msg); b.i16(extra);
    for (int k = 0; k < ACTION_CARDS; k++) b.i16(k < (int)codes.size() ? vocab_idx(codes[k]) : 0);
  }
}

// ---------------------------------------------------------- server -------
struct Opts { int cap = 12; uint64_t seed = 0; int eval_version = 0; bool want_encode = false, want_players = false; };
static Opts read_opts(Rd& r) { Opts o; o.cap = r.u8(); o.seed = r.u64(); o.eval_version = r.i8(); o.want_encode = r.u8(); o.want_players = r.u8(); return o; }

// observe block: see ygo/native.py for the reader
static bool g_quiesce = true;
static bool quiet_msg(int m) { return m == MSG_SELECT_IDLECMD || m == MSG_SELECT_BATTLECMD; }
static Resp default_response(const Request& q) {
  // deterministic and identical to ygo/procduel._default_response
  switch (q.msg) {
    case MSG_SELECT_CHAIN: return pack_i32(-1);
    case MSG_SELECT_EFFECTYN: case MSG_SELECT_YESNO: case MSG_SELECT_OPTION: case MSG_ANNOUNCE_NUMBER: return pack_i32(0);
    case MSG_SELECT_CARD: { size_t n = q.cards.size(); size_t k = std::max<size_t>(1, std::min<size_t>(q.mn, n)); std::vector<uint32_t> idx; for (size_t i = 0; i < k; i++) idx.push_back(i); return pack_indices(idx); }
    case MSG_SELECT_TRIBUTE: { std::vector<uint32_t> idx; uint32_t total = 0; for (size_t i = 0; i < q.cards.size(); i++) { if (total >= q.mn || idx.size() >= q.mx) break; idx.push_back(i); total += q.cards[i].extra; } return pack_indices(idx); }
    case MSG_SELECT_SUM: { std::vector<std::vector<uint32_t>> sols; sum_solutions(q, 1, sols); return sols.empty() ? pack_indices({}) : pack_indices(sols[0]); }
    case MSG_SELECT_PLACE: case MSG_SELECT_DISFIELD: { std::vector<std::array<uint8_t, 3>> places; free_places(q, places); Buf b; for (size_t i = 0; i < std::min<size_t>(q.count, places.size()); i++) { b.u8(places[i][0]); b.u8(places[i][1]); b.u8(places[i][2]); } return b.d; }
    case MSG_SELECT_POSITION: { for (int p : {1, 2, 4, 8}) if (q.positions & p) return pack_i32(p); return pack_i32(1); }
    case MSG_SELECT_UNSELECT_CARD: { if (q.finishable) return pack_i32(-1); Buf b; b.i32(1); b.i32(0); return b.d; }
    case MSG_SELECT_COUNTER: { int need = q.count; Buf b; for (size_t i = 0; i < q.cards.size(); i++) { int take = std::min<int>(q.cards[i].extra, need); b.i16(take); need -= take; } return b.d; }
    case MSG_SORT_CARD: case MSG_SORT_CHAIN: return {0xFF};
    case MSG_ANNOUNCE_RACE: case MSG_ANNOUNCE_ATTRIB: { uint64_t bits = 0; uint32_t got = 0; for (int b = 0; b < 64 && got < q.count; b++) if ((q.available >> b) & 1) { bits |= 1ULL << b; got++; } Buf b; if (q.wide) b.u64(bits); else b.u32(bits); return b.d; }
    case MSG_ROCK_PAPER_SCISSORS: return pack_i32(1);
    default: return pack_i32(0);
  }
}
// Leaf quiescence: never evaluate in the middle of a chain. A forked copy
// plays default replies (pass, no, first option) until a main or battle
// prompt or the end of the game, and reports the heuristic there. Without
// this, chaining any card looked good because the leaf landed before the
// opponent's effect resolved (Scapegoat tokens not yet on the field).
// ---- opponent-turn rollout (YGO_LEAF_TURN=1) -------------------------------
// The horizon effect in decisions: a line padded with harmless decisions
// (phase walks, token flips, pointless sets) reaches leaves where the opponent
// has not replied yet, so it scores better than ending the turn, whose leaves
// show the opponent's punishment. With this on, every leaf is evaluated after
// the root player's turn is ended and the opponent's whole next turn is played
// by a greedy bot (summon the biggest monster, attack whatever it beats, no
// chains), at the root player's next prompt. Leaves then carry the price of
// the reply whatever the padding. Chains are declined for both sides, so set
// traps are inert in the rollout (they still count as cards in the heuristic).
static bool g_leaf_turn = false; static int g_root_player = -1;
static int32_t g_greedy_target = -1;   // opponent monster (mzone seq) chosen for the pending attack
static int32_t stat_of(uint32_t code, bool atk) { auto it = g_cards.find(code); return it == g_cards.end() ? 0 : (atk ? it->second.atk : it->second.def); }
static Resp greedy_response(Duel& d, const Request& q) {
  int me = q.player, opp = 1 - me;
  if (q.msg == MSG_SELECT_IDLECMD) {
    int best = -1, bt = -1, batk = -1;
    for (int t : {0, 1}) for (size_t i = 0; i < q.lists[t].size(); i++) { int a = stat_of(q.lists[t][i].code, true); if (a > batk) { batk = a; best = i; bt = t; } }
    if (best >= 0) return pack_i32(bt | (best << 16));
    std::vector<Card> mine; d.query_location(me, LOC_MZONE, CARD_QUERY_FLAGS, mine); bool any = false; for (const Card& c : mine) if (c.exists) any = true;
    if (!any && !q.lists[3].empty()) { int bi = 0, bd = -1; for (size_t i = 0; i < q.lists[3].size(); i++) { int dv = stat_of(q.lists[3][i].code, false); if (dv > bd) { bd = dv; bi = i; } } return pack_i32(3 | (bi << 16)); }
    if (q.to_bp && any) return pack_i32(6);
    if (q.to_ep) return pack_i32(7);
    return default_response(q);
  }
  if (q.msg == MSG_SELECT_BATTLECMD) {
    std::vector<Card> mine, theirs; d.query_location(me, LOC_MZONE, CARD_QUERY_FLAGS, mine); d.query_location(opp, LOC_MZONE, CARD_QUERY_FLAGS, theirs);
    int bi = -1, batk = -1; int32_t tgt = -1;
    for (size_t i = 0; i < q.lists[1].size(); i++) {
      const Entry& e = q.lists[1][i]; int a = (e.seq < mine.size() && mine[e.seq].exists) ? mine[e.seq].attack : stat_of(e.code, true);
      if (a <= batk) continue;
      bool any_opp = false; int32_t t = -1; int tpow = 1 << 30;
      for (size_t j = 0; j < theirs.size(); j++) { const Card& c = theirs[j]; if (!c.exists) continue; any_opp = true; int p = (c.position & 0x3) ? c.attack : c.defense; if (a > p && p < tpow) { tpow = p; t = j; } }
      if (!any_opp || t >= 0) { batk = a; bi = i; tgt = t; }
    }
    if (bi >= 0) { g_greedy_target = tgt; return pack_i32(1 | (bi << 16)); }
    return pack_i32(q.to_m2 ? 2 : 3);
  }
  if (q.msg == MSG_SELECT_CARD && g_greedy_target >= 0) {
    int32_t want = g_greedy_target; g_greedy_target = -1;
    for (size_t i = 0; i < q.cards.size(); i++) if (q.cards[i].loc == LOC_MZONE && q.cards[i].con == opp && (int32_t)q.cards[i].seq == want) return pack_indices({(uint32_t)i});
  }
  return default_response(q);
}
// end the root player's turn, let the greedy bot play the opponent's turn, stop
// at the root player's next prompt (or game end); MUTATES d
static bool turn_rollout(Duel& d) {
  std::string err; int root = g_root_player >= 0 ? g_root_player : d.turn_player; int t0 = d.turn; int steps = 0; g_greedy_target = -1;
  while (d.winner < 0 && d.has_request && steps++ < 400) {
    if (d.turn > t0 && d.turn_player == root) break;   // the root player's next turn has begun
    Request q; if (!parse_request(d.last_msg, d.last_raw, q, err)) return false;
    Resp r;
    if (q.player == root) {
      if (q.msg == MSG_SELECT_IDLECMD && (q.to_ep || q.to_bp)) r = pack_i32(q.to_ep ? 7 : 6);
      else if (q.msg == MSG_SELECT_BATTLECMD) r = pack_i32(q.to_ep ? 3 : 2);
      else r = default_response(q);
    } else r = greedy_response(d, q);
    d.respond(r);
    if (!d.next_request(err)) { if (!err.empty()) return false; break; }
  }
  return true;
}
// play deterministic default replies until a main/battle prompt (or game end)
// and evaluate there; MUTATES d, so callers either fork first or own a
// throwaway copy (the search's expansion child)
static double g_quiesce_us = 0;
static bool quiet_rollout(Duel& d, int ev, float& h, int32_t l[2]) {
  std::string err; bool ok = true;
  for (int step = 0; step < 60; step++) {
    if (!d.has_request) break;
    if (quiet_msg(d.last_msg)) break;
    Request q; if (!parse_request(d.last_msg, d.last_raw, q, err)) { ok = false; break; }
    d.respond(default_response(q));
    if (!d.next_request(err)) { if (!err.empty()) ok = false; break; }
  }
  if (!ok) return false;
  if (g_leaf_turn && d.winner < 0 && d.has_request && !turn_rollout(d)) return false;
  if (d.winner >= 0) { h = d.winner == 0 ? 3.0f : d.winner == 1 ? -3.0f : 0.0f; PlayerState ps[2]; d.snapshot(ps); l[0] = ps[0].lp; l[1] = ps[1].lp; }
  else { PlayerState ps[2]; d.snapshot(ps); h = (float)heuristic_eval(ps, 0, ev); l[0] = ps[0].lp; l[1] = ps[1].lp; }
  return true;
}
static bool quiet_eval(Duel& d, int ev, float& heur, int32_t lp[2]) {
  int fds[2]; if (pipe(fds) != 0) return false;
  pid_t pid = fork();
  if (pid == 0) {
    close(fds[0]);
    float h = 0; int32_t l[2] = {0, 0};
    if (quiet_rollout(d, ev, h, l)) { write_all(fds[1], &h, 4); write_all(fds[1], l, 8); }
    _exit(0);
  }
  close(fds[1]);
  bool ok = pid > 0 && read_exact(fds[0], &heur, 4) && read_exact(fds[0], lp, 8);
  close(fds[0]);
  if (pid > 0) { int st; waitpid(pid, &st, 0); }
  return ok;
}
// One-candidate prompts (gated chain windows, single free zone, single
// target) are not decisions: the search tree steps through them for free
// instead of spending a simulation and a ply on each. YGO_AUTO_STEP=0 off.
static bool g_auto_step = true; static std::vector<Resp> g_last_auto;
static int auto_advance(Duel& d, const Opts& o, std::string& err) {
  int n = 0; g_last_auto.clear();
  while (g_auto_step && d.winner < 0 && d.has_request && n < 64) {
    Request q; if (!parse_request(d.last_msg, d.last_raw, q, err)) return -1;
    std::mt19937_64 rng(sample_seed(d)); std::vector<Resp> c;
    if (!candidate_responses(q, rng, o.cap, c, err, d.d)) return -1;
    if (c.size() != 1) break;
    d.respond(c[0]); g_last_auto.push_back(c[0]); n++;
    if (!d.next_request(err)) { if (!err.empty()) return -1; break; }
  }
  return n;
}
// consume=true: the caller owns a throwaway copy of d (the search's
// expansion child), so quiescence runs in place instead of forking again
// what the pending prompt contributes to the state key: its type, limits and
// the SORTED candidate signatures (zone-free), never its raw bytes
static std::vector<uint64_t> prompt_digest(int msg, const Request& q, const std::vector<CandKey>& sigs) {
  // timing/available distinguish chain windows on the same board (entering the
  // battle phase vs the end phase: the tracked phase can lag the prompt)
  std::vector<uint64_t> prompt = {(uint64_t)msg, (uint64_t)q.player, (uint64_t)q.mn, (uint64_t)q.mx, (uint64_t)q.count, (uint64_t)q.code, (uint64_t)q.flag, (uint64_t)q.positions,
                                  (uint64_t)q.timing, q.available, (uint64_t)q.acc, (uint64_t)q.forced, (uint64_t)q.cancelable};
  std::vector<uint64_t> sh; for (const CandKey& k : sigs) sh.push_back(sig_hash(k)); std::sort(sh.begin(), sh.end());
  prompt.insert(prompt.end(), sh.begin(), sh.end()); return prompt;
}
// the key as observe() would report it for the current prompt
static void current_key(Duel& d, const Opts& o, uint8_t key[16]) {
  std::vector<uint64_t> prompt; std::string err; Request q;
  if (d.has_request && d.winner < 0 && parse_request(d.last_msg, d.last_raw, q, err)) {
    std::mt19937_64 rng(sample_seed(d)); std::vector<Resp> cands;
    if (candidate_responses(q, rng, o.cap, cands, err, d.d)) prompt = prompt_digest(d.last_msg, q, candidate_sigs(q, cands, d.d));
  }
  d.state_key(key, prompt);
}
static bool observe(Duel& d, const Opts& o, Buf& b, std::string& err, bool consume = false) {
  b.i8(d.winner); b.u16(d.turn); b.u32(d.responses.size()); b.u8(d.has_request);
  // forced (one-candidate) prompts stepped through by auto_advance to get here
  b.u16(g_last_auto.size()); for (const Resp& c : g_last_auto) { b.u16(c.size()); b.raw(c.data(), c.size()); }
  g_last_auto.clear();
  if (d.winner >= 0 || !d.has_request) return true;
  Request q;
  if (!parse_request(d.last_msg, d.last_raw, q, err)) return false;
  b.u8(q.player); b.u8(d.last_msg); b.bytes(d.last_raw);
  std::mt19937_64 rng(sample_seed(d));
  std::vector<Resp> cands;
  if (!candidate_responses(q, rng, o.cap, cands, err, d.d)) return false;
  b.u8(cands.size()); for (const Resp& c : cands) { b.u16(c.size()); b.raw(c.data(), c.size()); }
  std::vector<CandKey> sigs = candidate_sigs(q, cands, d.d);
  uint8_t key[16]; d.state_key(key, prompt_digest(d.last_msg, q, sigs)); b.raw(key, 16);
  PlayerState ps[2]; d.snapshot(ps);
  int ev = o.eval_version > 0 ? o.eval_version : g_eval_version;
  float heur = (float)heuristic_eval(ps, 0, ev); int32_t lp[2] = {ps[0].lp, ps[1].lp};
  Buf enc;  // built before any in-place rollout can disturb the state
  if (o.want_encode) { encode_state(d, ps, q.player, enc); encode_actions(q, cands, enc); }
  if ((g_quiesce && !quiet_msg(d.last_msg)) || g_leaf_turn) {
    float qh; int32_t ql[2];
    timespec tq0; clock_gettime(CLOCK_MONOTONIC, &tq0);
    bool okq = consume ? quiet_rollout(d, ev, qh, ql) : quiet_eval(d, ev, qh, ql);
    timespec tq1; clock_gettime(CLOCK_MONOTONIC, &tq1); g_quiesce_us += (tq1.tv_sec - tq0.tv_sec) * 1e6 + (tq1.tv_nsec - tq0.tv_nsec) / 1e3;
    if (okq) { heur = qh; lp[0] = ql[0]; lp[1] = ql[1]; }
  }
  b.f32(heur); b.i32(lp[0]); b.i32(lp[1]);
  b.u8(o.want_encode);
  if (o.want_encode) b.raw(enc.d.data(), enc.d.size());
  // trailing, so older readers (ygo.native) can ignore it: one signature per candidate
  b.u8(sigs.size()); for (const CandKey& k : sigs) { b.u16(k.size()); for (uint64_t v : k) b.u64(v); }
  return true;
}

// ============================================================ search =======
// Gumbel AlphaZero tree living in this process (a port of ygo/search.py).
// The process holds the ROOT position. Expanded nodes with a real choice are
// PARKED: their expansion child stays alive at that state and serves later
// expansions below it (fork + a short replay from the nearest parked
// ancestor). Descendants talk to the tree over a pool of socket pairs created
// before any fork, so no descriptor passing is needed. With YGO_EXPAND_ALL a
// newly parked node evaluates every child at once (k small forks, no
// replay), so the search sees real values for all moves before choosing.
// Net priors/values come from Python one batch at a time (RP_EVAL/C_EVAL).
static const double NO_PROGRESS_PENALTY = 0.05;
struct KeyHash { size_t operator()(const std::array<uint8_t, 16>& k) const { uint64_t a; memcpy(&a, k.data(), 8); uint64_t b; memcpy(&b, k.data() + 8, 8); return a ^ (b * 0x9E3779B97F4A7C15ULL); } };
static int g_sims_per_cand = 16; static double g_prior_mix = 0.0;
static bool g_debug_reject = getenv("YGO_DEBUG_REJECT") != nullptr;
static bool g_transpose = true, g_expand_all = false, g_park = false; static int g_pool = 48;
struct SearchTimers { double fork_wait = 0, replay = 0, observe = 0, quiesce = 0, eval_rt = 0, total = 0; int expansions = 0; };
static SearchTimers g_timers;
static double now_us() { timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts); return ts.tv_sec * 1e6 + ts.tv_nsec / 1e3; }
enum : uint8_t { M_EXPAND = 40, M_EXPAND_ALL = 41, M_EXIT = 42, M_RES = 43 };
static std::vector<std::array<int, 2>> g_pairs;   // [0] tree side, [1] parked side
static Duel* g_root_duel = nullptr;                 // the root position (this process's duel)
static void ensure_pool() {
  if (!g_pairs.empty()) return;
  g_pairs.resize(g_pool);
  for (auto& p : g_pairs) { int fds[2]; if (socketpair(AF_UNIX, SOCK_STREAM, 0, fds) < 0) { fds[0] = fds[1] = -1; } p = {fds[0], fds[1]}; }
}
static void close_tree_ends() { for (auto& p : g_pairs) if (p[0] >= 0) { close(p[0]); p[0] = -1; } }
struct SNode {
  int player = 0;
  std::vector<Resp> responses;
  std::vector<int> children;      // tree index, -1 = unexpanded
  std::vector<std::vector<Resp>> edge_autos;  // forced prompts stepped through along each edge
  std::vector<uint8_t> edge_merged;           // edge points at a transposition target (a node first reached along another path)
  int visits = 0; double wsum = 0.0;
  bool terminal = false; double tv = 0.0;
  bool has_logits = false; std::vector<double> logits;
  double leaf_value = 0.0, heur = 0.0; float heur_raw = 0.0f;
  bool has_key = false; uint8_t key[16] = {0};
  uint8_t msg = 0; std::vector<uint8_t> raw;
  std::vector<Resp> autos;
  std::vector<CandKey> sigs;      // one per response: what it does, zone-free (replays go by these)
  std::vector<CandKey> dbg_path;  // YGO_DEBUG_REJECT: the signature path this node was first reached by
  int depth = 0; bool pending_eval = false;
  bool has_enc = false; std::vector<uint8_t> enc;
  int slot = -1;                  // parked process slot, -1 = none
  double q() const { return visits ? wsum / visits : 0.0; }
};
struct Obs {
  int8_t winner = -1; uint16_t turn = 0; uint32_t nresp = 0; bool has_request = false;
  std::vector<Resp> autos; uint8_t player = 0, msg = 0; std::vector<uint8_t> raw;
  std::vector<Resp> cands; uint8_t key[16] = {0}; float heur = 0.0f; int32_t lp[2] = {0, 0};
  bool has_enc = false; std::vector<uint8_t> enc;
  std::vector<CandKey> sigs;
};
static bool parse_observe(const std::vector<uint8_t>& b, Obs& o) {
  Rd r(b.data(), b.size());
  o.winner = r.i8(); o.turn = r.u16(); o.nresp = r.u32(); o.has_request = r.u8();
  uint16_t na = r.u16(); for (int i = 0; i < na; i++) { uint16_t k = r.u16(); o.autos.push_back(r.raw(k)); }
  if (o.winner >= 0 || !o.has_request) return true;
  o.player = r.u8(); o.msg = r.u8(); o.raw = r.bytes();
  uint8_t nc = r.u8(); for (int i = 0; i < nc; i++) { uint16_t k = r.u16(); o.cands.push_back(r.raw(k)); }
  std::vector<uint8_t> key = r.raw(16); memcpy(o.key, key.data(), 16);
  o.heur = r.f32(); o.lp[0] = r.i32(); o.lp[1] = r.i32();
  o.has_enc = r.u8();
  if (o.has_enc) { size_t n = (size_t)MAX_CARDS * CARD_COLS * 2 + 16 * 4 + (size_t)nc * 6 * 2; o.enc = r.raw(n); }
  if (r.pos < r.n) { uint8_t ns = r.u8(); for (int i = 0; i < ns; i++) { uint16_t k = r.u16(); CandKey ck; for (int j = 0; j < k; j++) ck.push_back(r.u64()); o.sigs.push_back(ck); } }
  return true;
}
struct SearchCfg { int sims = 48, m = 16, cap = 12, max_depth = 200; uint64_t seed = 0; int eval_version = 0; bool explore = true; int mode = 0; bool record_children = false, want_root_enc = false; };
static Opts g_opts;
static Opts g_key_opts;   // options of the last observe: the key command must see the same candidates
// a path is replayed by candidate SIGNATURES (what each response does), not raw
// response bytes: a transposed node's raw bytes index its first path's zone
// layout. Forced prompts are re-derived (auto_advance) after every step.
struct ExpandReq { std::vector<CandKey> replay; CandKey final; Resp final_raw; int park_slot = -1; bool children = false; };
static void put_sig(Buf& w, const CandKey& k) { w.u16(k.size()); for (uint64_t v : k) w.u64(v); }
static CandKey get_sig(Rd& r) { uint16_t n = r.u16(); CandKey k; for (int i = 0; i < n; i++) k.push_back(r.u64()); return k; }
static void write_req(Buf& w, const ExpandReq& q) { w.u32(q.replay.size()); for (const CandKey& k : q.replay) put_sig(w, k); put_sig(w, q.final); w.bytes(q.final_raw); w.i32(q.park_slot); w.u8(q.children); }
static ExpandReq read_req(Rd& r) { ExpandReq q; uint32_t n = r.u32(); for (uint32_t i = 0; i < n; i++) q.replay.push_back(get_sig(r)); q.final = get_sig(r); q.final_raw = r.bytes(); q.park_slot = r.i32(); q.children = r.u8(); return q; }
// answer the pending prompt with the candidate whose signature is `sig`
static bool respond_sig(Duel& d, const CandKey& sig, std::string& e) {
  if (!d.has_request) { e = "replay: no prompt"; return false; }
  Request rq; if (!parse_request(d.last_msg, d.last_raw, rq, e)) return false;
  // capped (sampled) prompts depend on the search seed, and a reused tree was
  // built under earlier seeds: look in this search's sample first, then in the
  // full enumeration
  for (int cap : {g_opts.cap, 1 << 12}) {
    if (cap > g_opts.cap && g_debug_reject) fprintf(stderr, "[duelserver] sig miss at msg %d (%zu-cand prompt), full enumeration\n", d.last_msg, rq.cards.size());
    std::mt19937_64 rng(sample_seed(d)); std::vector<Resp> cands;
    if (!candidate_responses(rq, rng, cap, cands, e, d.d)) return false;
    std::vector<CandKey> sigs = candidate_sigs(rq, cands, d.d);
    for (size_t i = 0; i < cands.size(); i++) if (sigs[i] == sig) { d.respond(cands[i]); return true; }
  }
  { std::string want; for (uint64_t v : sig) want += std::to_string(v) + ",";
    std::string have; if (g_debug_reject) { std::mt19937_64 rng(sample_seed(d)); std::vector<Resp> cands; std::string e2; candidate_responses(rq, rng, g_opts.cap, cands, e2, d.d);
      for (const CandKey& k : candidate_sigs(rq, cands, d.d)) { have += "["; for (uint64_t v : k) have += std::to_string(v) + ","; have += "]"; } }
    e = "replay: candidate not found (msg " + std::to_string(d.last_msg) + " turn " + std::to_string(d.turn) + ", want " + want + " have " + have + ")"; }
  return false;
}
// result block: [u8 ok][u8 parked][f32 replay][f32 observe][f32 quiesce][observe block | error bytes]
static void serve_parked(int slot);
// runs in a freshly forked process owning `d`: play the replay, take the final step, observe, report on out_fd;
// then either park (serve on park_slot) or exit
static void do_expansion(Duel& d, const ExpandReq& q, int out_fd) {
  close_tree_ends();   // only the tree holds the tree-side ends: its death closes every parked process's channel
  Buf b; std::string e; bool ok = true; bool over = false; double t0 = now_us();
  for (const CandKey& k : q.replay) {
    if (!respond_sig(d, k, e)) { ok = false; break; }
    if (!d.next_request(e)) { if (!e.empty()) ok = false; over = true; break; }
    if (auto_advance(d, g_opts, e) < 0) { ok = false; break; }
  }
  if (ok && !over) {
    if (!q.final.empty()) { if (!respond_sig(d, q.final, e)) ok = false; } else d.respond(q.final_raw);
    if (ok) { if (!d.next_request(e)) { if (!e.empty()) ok = false; over = true; } else if (auto_advance(d, g_opts, e) < 0) ok = false; }
  }
  double t1 = now_us(); g_quiesce_us = 0;
  if (g_debug_reject && t1 - t0 > 50000) fprintf(stderr, "[duelserver] slow replay %.0f ms, %zu steps, ok=%d over=%d\n", (t1 - t0) / 1000, q.replay.size(), (int)ok, (int)over);
  // full-width: fork a grandchild per candidate BEFORE the (state-consuming) observe of this node
  std::vector<std::vector<uint8_t>> kids;
  if (ok && q.children && q.park_slot < 0 && d.winner < 0 && d.has_request) {
    Request rq; std::string e2;
    if (parse_request(d.last_msg, d.last_raw, rq, e2)) {
      std::mt19937_64 rng(sample_seed(d)); std::vector<Resp> cands;
      if (candidate_responses(rq, rng, g_opts.cap, cands, e2, d.d) && cands.size() >= 2) {
        std::vector<int> rfd(cands.size(), -1);
        for (size_t i = 0; i < cands.size(); i++) {
          int pfd[2]; if (pipe(pfd) < 0) continue;
          pid_t pid = fork();
          if (pid == 0) { close(pfd[0]); ExpandReq cq; cq.final_raw = cands[i]; cq.park_slot = -1; do_expansion(d, cq, pfd[1]); }
          close(pfd[1]); if (pid > 0) rfd[i] = pfd[0]; else close(pfd[0]);
        }
        for (size_t i = 0; i < cands.size(); i++) {
          uint8_t t2; std::vector<uint8_t> res; bool got = rfd[i] >= 0 && recv_msg(rfd[i], t2, res); if (rfd[i] >= 0) close(rfd[i]);
          if (!got) { Buf w2; w2.u8(0); w2.u8(0); w2.f32(0); w2.f32(0); w2.f32(0); std::string ee = "expansion child died"; w2.bytes((const uint8_t*)ee.data(), ee.size()); res = w2.d; }
          kids.push_back(res);
        }
        int st; while (waitpid(-1, &st, WNOHANG) > 0) {}
      }
    }
  }
  if (ok) ok = observe(d, g_opts, b, e, /*consume=*/q.park_slot < 0);
  double t2 = now_us();
  bool park = false;
  if (ok && q.park_slot >= 0) { Obs o; parse_observe(b.d, o); park = o.winner < 0 && o.has_request && o.cands.size() >= 2; }
  Buf w; w.u8(ok ? 1 : 0); w.u8(park ? 1 : 0); w.f32((float)(t1 - t0)); w.f32((float)(t2 - t1 - g_quiesce_us)); w.f32((float)g_quiesce_us);
  if (ok) w.bytes(b.d); else w.bytes((const uint8_t*)e.data(), e.size());
  w.u32(kids.size()); for (auto& kb : kids) w.bytes(kb);
  send_msg(out_fd, M_RES, w);
  if (out_fd != g_pairs[q.park_slot >= 0 ? q.park_slot : 0][1]) close(out_fd);
  if (park) serve_parked(q.park_slot);
  _exit(0);
}
// a parked process: serves expansions below its state until told to exit (or the tree dies)
static void serve_parked(int slot) {
  signal(SIGCHLD, SIG_IGN);  // grandchildren that exit are reaped automatically; parked ones live on
  int fd = g_pairs[slot][1];
  for (;;) {
    uint8_t tag; std::vector<uint8_t> payload;
    if (!recv_msg(fd, tag, payload)) _exit(0);
    if (tag == M_EXIT) _exit(0);
    Rd r(payload.data(), payload.size());
    if (tag == M_EXPAND) {
      ExpandReq q = read_req(r);
      int pfd[2]; if (pipe(pfd) < 0) _exit(1);
      pid_t pid = fork();
      if (pid == 0) { close(pfd[0]); do_expansion(*g_root_duel, q, pfd[1]); }
      close(pfd[1]);
      uint8_t t2; std::vector<uint8_t> res; bool got = pid > 0 && recv_msg(pfd[0], t2, res); close(pfd[0]);
      if (!got) { Buf w; w.u8(0); w.u8(0); w.f32(0); w.f32(0); w.f32(0); std::string e = "expansion child died"; w.bytes((const uint8_t*)e.data(), e.size()); res = w.d; }
      Buf out; out.raw(res.data(), res.size()); if (!send_msg(fd, M_RES, out)) _exit(0);
    } else if (tag == M_EXPAND_ALL) {
      uint32_t k = r.u32(); std::vector<Resp> cands; for (uint32_t i = 0; i < k; i++) cands.push_back(r.bytes());
      std::vector<int> rfd(k, -1);
      for (uint32_t i = 0; i < k; i++) {   // all children at once: no replay, no parking
        int pfd[2]; if (pipe(pfd) < 0) continue;
        ExpandReq q; q.final_raw = cands[i]; q.park_slot = -1;
        pid_t pid = fork();
        if (pid == 0) { close(pfd[0]); do_expansion(*g_root_duel, q, pfd[1]); }
        close(pfd[1]); rfd[i] = pid > 0 ? pfd[0] : -1; if (pid <= 0) close(pfd[0]);
      }
      for (uint32_t i = 0; i < k; i++) {
        uint8_t t2; std::vector<uint8_t> res; bool got = rfd[i] >= 0 && recv_msg(rfd[i], t2, res); if (rfd[i] >= 0) close(rfd[i]);
        if (!got) { Buf w; w.u8(0); w.u8(0); w.f32(0); w.f32(0); w.f32(0); std::string e = "expansion child died"; w.bytes((const uint8_t*)e.data(), e.size()); res = w.d; }
        Buf out; out.raw(res.data(), res.size()); if (!send_msg(fd, M_RES, out)) _exit(0);
      }
    }
  }
}
struct Tree {
  std::vector<SNode> T; int root = -1;
  std::unordered_map<std::array<uint8_t, 16>, int, KeyHash> by_key;
  long transpositions = 0;
  std::vector<Resp> unconsumed;
  std::mt19937_64 rng;
  long sims = 0, forks = 0, rejected = 0;
  int fd = -1;
  SearchCfg cfg;
  std::vector<int> free_slots; std::vector<int> parked;   // parked: node indices, oldest first
  std::vector<int> extra_pending;                          // expand-all children awaiting net eval
  const double c_visit = 50.0, c_scale = 1.0, c_uct = 1.2;
  double urand() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }
  static double terminal_value(int winner) { return winner == 0 ? 1.0 : winner == 1 ? -1.0 : 0.0; }
  void init_slots() { if (!free_slots.empty() || !parked.empty()) return; for (int i = (int)g_pairs.size() - 1; i >= 0; i--) if (g_pairs[i][0] >= 0) free_slots.push_back(i); }
  void unpark(int ni) { SNode& n = T[ni]; if (n.slot < 0) return; Buf e; send_msg(g_pairs[n.slot][0], M_EXIT, e); free_slots.push_back(n.slot); n.slot = -1; parked.erase(std::remove(parked.begin(), parked.end(), ni), parked.end()); }
  void unpark_all() { for (size_t i = 0; i < T.size(); i++) if (T[i].slot >= 0) { Buf e; send_msg(g_pairs[T[i].slot][0], M_EXIT, e); free_slots.push_back(T[i].slot); T[i].slot = -1; } parked.clear(); }
  int take_slot(const std::vector<int>& path) {
    if (free_slots.empty()) {   // LRU: evict the oldest parked node that is not on the current path
      for (size_t i = 0; i < parked.size(); i++) { int ni = parked[i]; bool on = false; for (int p : path) if (p == ni) { on = true; break; } if (!on) { unpark(ni); break; } }
    }
    if (free_slots.empty()) return -1;
    int s = free_slots.back(); free_slots.pop_back(); return s;
  }
  int make_node(const Obs& o, int depth) {
    SNode n; n.depth = depth;
    if (o.winner >= 0 || !o.has_request) { n.terminal = true; n.tv = terminal_value(o.winner >= 0 ? o.winner : 2); T.push_back(n); return T.size() - 1; }
    n.player = o.player; n.responses = o.cands; n.children.assign(o.cands.size(), -1); n.edge_autos.assign(o.cands.size(), {}); n.edge_merged.assign(o.cands.size(), 0);
    memcpy(n.key, o.key, 16); n.has_key = true; n.autos = o.autos; n.msg = o.msg; n.raw = o.raw; n.sigs = o.sigs;
    n.heur_raw = o.heur; n.heur = std::tanh(o.heur); n.leaf_value = n.heur;
    if (o.has_enc) { n.has_enc = true; n.enc = o.enc; }
    if (cfg.mode == 1) n.pending_eval = true;
    T.push_back(n); return T.size() - 1;
  }
  double sigma(const SNode& n) const { int mx = 0; for (int c : n.children) if (c >= 0) mx = std::max(mx, T[c].visits); return (c_visit + mx) * c_scale; }
  double child_value(const SNode& c) const { return c.terminal ? c.tv : (c.visits ? c.q() : c.leaf_value); }
  std::vector<double> completed_q(const SNode& n) const {
    double sign = n.player == 0 ? 1.0 : -1.0, v = sign * n.q(); std::vector<double> q;
    for (int c : n.children) q.push_back(c >= 0 && (T[c].visits || T[c].terminal || !T[c].pending_eval) ? sign * child_value(T[c]) : v); return q;
  }
  std::vector<double> improved_policy(const SNode& n) const {
    std::vector<double> q = completed_q(n); double s = sigma(n); std::vector<double> z(q.size());
    for (size_t i = 0; i < q.size(); i++) z[i] = (n.has_logits ? n.logits[i] : 0.0) + s * q[i];
    double mx = *std::max_element(z.begin(), z.end()), tot = 0; std::vector<double> p(z.size());
    for (size_t i = 0; i < z.size(); i++) { p[i] = std::exp(z[i] - mx); tot += p[i]; }
    for (double& v : p) v /= tot;
    if (g_prior_mix > 0 && p.size() > 1) { double u = g_prior_mix / p.size(); for (double& v : p) v = (1.0 - g_prior_mix) * v + u; }
    return p;
  }
  int select(int ni) {
    const SNode& n = T[ni];
    if (n.has_logits) {
      std::vector<double> pi = improved_policy(n); int total = 0; for (int c : n.children) if (c >= 0) total += T[c].visits;
      int bi = 0; double bu = -1e18;
      for (size_t i = 0; i < n.children.size(); i++) { int nv = n.children[i] >= 0 ? T[n.children[i]].visits : 0; double u = pi[i] - nv / (1.0 + total); if (u > bu) { bu = u; bi = i; } }
      return bi;
    }
    double sign = n.player == 0 ? 1.0 : -1.0, logn = std::log(n.visits + 1.0); int bi = 0; double bu = -1e18;
    for (size_t i = 0; i < n.children.size(); i++) { int c = n.children[i]; double u;
      if (c < 0) u = 1e9 + urand();
      else if (!T[c].visits && !T[c].terminal) u = 1e6 + sign * T[c].leaf_value;   // evaluated, unvisited: best first
      else u = sign * child_value(T[c]) + c_uct * std::sqrt(logn / (T[c].visits + 1.0));
      if (u > bu) { bu = u; bi = i; } }
    return bi;
  }
  // one expansion request, from the root process (from_slot<0: fork this process) or a parked node's process
  bool request(int from_slot, const ExpandReq& q, std::vector<uint8_t>& res) {
    double t0 = now_us(); bool got = false;
    if (from_slot < 0) {
      int pfd[2]; if (pipe(pfd) < 0) return false;
      pid_t pid = fork();
      if (pid == 0) { close(pfd[0]); do_expansion(*g_root_duel, q, pfd[1]); }
      close(pfd[1]); uint8_t t2; got = pid > 0 && recv_msg(pfd[0], t2, res); close(pfd[0]);
      if (pid > 0 && q.park_slot < 0) { int st; waitpid(pid, &st, 0); }   // reap now: zombies make later forks slower
    } else {
      Buf w; write_req(w, q);
      if (send_msg(g_pairs[from_slot][0], M_EXPAND, w)) { uint8_t t2; got = recv_msg(g_pairs[from_slot][0], t2, res); }
    }
    forks++; g_timers.expansions++;
    if (!got || res.size() < 18) return false;
    Rd h(res.data(), res.size()); h.u8(); h.u8(); float tr = h.f32(), to = h.f32(), tq = h.f32();
    g_timers.replay += tr; g_timers.observe += to; g_timers.quiesce += tq; g_timers.fork_wait += (now_us() - t0) - tr - to - tq;
    return true;
  }
  // build a node from a result block; returns node index or -1 (rejected/dead) with err
  int node_from_result(const std::vector<uint8_t>& res, int depth, bool& parked_out, std::string& err, std::vector<std::vector<uint8_t>>* kids = nullptr) {
    Rd r(res.data(), res.size()); uint8_t ok = r.u8(); parked_out = r.u8(); r.f32(); r.f32(); r.f32();
    std::vector<uint8_t> body = r.bytes();
    if (kids && r.pos + 4 <= r.n) { uint32_t k = r.u32(); for (uint32_t i = 0; i < k; i++) kids->push_back(r.bytes()); }
    if (!ok) { err = std::string(body.begin(), body.end()); return -1; }
    Obs o; parse_observe(body, o);
    return make_node(o, depth);
  }
  // attach the children delivered with a full-width expansion of node ni
  void attach_kids(int ni, const std::vector<std::vector<uint8_t>>& kids, const std::vector<int>& path) {
    if (kids.size() != T[ni].responses.size()) return;
    std::vector<int> path2 = path; path2.push_back(ni);
    for (size_t i = 0; i < kids.size(); i++) {
      forks++; g_timers.expansions++;
      bool po; std::string err; int c = node_from_result(kids[i], path2.size(), po, err);
      Rd h(kids[i].data(), kids[i].size()); h.u8(); h.u8(); float tr = h.f32(), to = h.f32(), tq = h.f32();
      g_timers.replay += tr; g_timers.observe += to; g_timers.quiesce += tq;
      if (c < 0) { rejected++; SNode t; t.terminal = true; t.tv = T[ni].player == 0 ? -1.0 : 1.0; t.depth = path2.size(); T.push_back(t); c = T.size() - 1; }
      c = attach(ni, i, c, path2, nullptr);
      if (T[c].pending_eval) extra_pending.push_back(c);
    }
  }
  static bool same_sigs(const SNode& a, const SNode& b) {
    if (a.sigs.empty() || a.sigs.size() != b.sigs.size()) return a.responses == b.responses;
    std::vector<CandKey> x = a.sigs, y = b.sigs; std::sort(x.begin(), x.end()); std::sort(y.begin(), y.end()); return x == y;
  }
  // attach a freshly built child under (parent, edge), handling no-progress and transpositions
  int attach(int parent, int edge, int c, const std::vector<int>& path, const std::vector<uint8_t>* autos_src) {
    SNode& P = T[parent];
    std::vector<Resp> edge_autos = T[c].autos;   // the forced prompts THIS path stepped through (a transposition target's own list belongs to another path)
    if (!T[c].terminal && T[c].has_key) {
      bool rep = false; for (int pn : path) if (T[pn].has_key && memcmp(T[pn].key, T[c].key, 16) == 0) { rep = true; break; }
      if (rep) { double pen = P.player == 0 ? NO_PROGRESS_PENALTY : -NO_PROGRESS_PENALTY; double lv = T[c].leaf_value; int sl = T[c].slot; T[c] = SNode(); T[c].terminal = true; T[c].tv = lv - pen; T[c].player = P.player; T[c].depth = path.size(); T[c].slot = sl; }
      else if (g_transpose) {
        std::array<uint8_t, 16> kk; memcpy(kk.data(), T[c].key, 16);
        auto it = by_key.find(kk);
        if (it != by_key.end() && it->second != parent && !T[it->second].terminal && same_sigs(T[it->second], T[c])) {
          bool on = false; for (int pn : path) if (pn == it->second) { on = true; break; }
          if (!on && g_debug_reject) { int old = it->second; auto show = [](const std::vector<CandKey>& pth) { std::string o; for (const CandKey& k : pth) { o += "["; for (uint64_t v : k) o += std::to_string(v) + ","; o += "]"; } return o; };
            fprintf(stderr, "[duelserver] MERGE msg %d: new path %s | old path %s\n", (int)T[c].msg, show(T[c].dbg_path).c_str(), show(T[old].dbg_path).c_str()); }
          if (!on) { transpositions++; int old = it->second; if (T[c].slot >= 0) { if (T[old].slot < 0) { T[old].slot = T[c].slot; parked.push_back(old); } else unpark(c); } T[c].slot = -1; c = old; if (edge < (int)P.edge_merged.size()) P.edge_merged[edge] = 1; }
        } else by_key.emplace(kk, c);
      }
    }
    T[parent].edge_autos[edge] = edge_autos; T[parent].children[edge] = c;
    if (T[c].slot >= 0 && std::find(parked.begin(), parked.end(), c) == parked.end()) parked.push_back(c);
    return c;
  }
  // expand every child of a freshly parked node from its own process (no replay)
  void expand_all(int ni, const std::vector<int>& path) {
    SNode& n = T[ni]; if (n.slot < 0 || n.responses.size() < 2) return;
    Buf w; w.u32(n.responses.size()); for (const Resp& r : n.responses) w.bytes(r);
    if (!send_msg(g_pairs[n.slot][0], M_EXPAND_ALL, w)) return;
    std::vector<int> path2 = path; path2.push_back(ni);
    for (size_t i = 0; i < T[ni].responses.size(); i++) {
      uint8_t t2; std::vector<uint8_t> res; double t0 = now_us();
      if (!recv_msg(g_pairs[T[ni].slot][0], t2, res)) return;
      forks++; g_timers.expansions++;
      bool parked_out; std::string err; int c = node_from_result(res, path2.size(), parked_out, err);
      Rd h(res.data(), res.size()); h.u8(); h.u8(); float tr = h.f32(), to = h.f32(), tq = h.f32();
      g_timers.replay += tr; g_timers.observe += to; g_timers.quiesce += tq; g_timers.fork_wait += (now_us() - t0) - tr - to - tq;
      if (c < 0) { rejected++; SNode t; t.terminal = true; t.tv = T[ni].player == 0 ? -1.0 : 1.0; t.depth = path2.size(); T.push_back(t); c = T.size() - 1; }
      c = attach(ni, i, c, path2, nullptr);
      if (T[c].pending_eval) extra_pending.push_back(c);
    }
  }
  // a replay through a transposition target failed: the merge was false (some
  // state no query exposes differed). Cut the last merged edge on the path so
  // that line is expanded afresh from now on instead of poisoning every sim
  int unlinked = 0;
  struct Descent { std::vector<int> path, edges; bool has_value = false; double value = 0; int child = -1; int attach_node = -1, attach_edge = -1; bool needs_eval = false; bool fresh = false; };
  void unlink_merged(const Descent& ds) {
    for (int k = (int)ds.edges.size() - 1; k >= 0; k--) { int n = ds.path[k], e = ds.edges[k];
      if (e < (int)T[n].edge_merged.size() && T[n].edge_merged[e]) { T[n].children[e] = -1; T[n].edge_merged[e] = 0; unlinked++; if (g_debug_reject) fprintf(stderr, "[duelserver] unlinked merged edge at path depth %d\n", k); return; } }
    if (g_debug_reject) fprintf(stderr, "[duelserver] rejected with no merged edge on the path (depth %zu)\n", ds.edges.size());
  }
  Descent descend(int root, int forced) {
    Descent ds; ds.path.push_back(root); int node = root; bool first = true;
    while (!T[node].terminal) {
      if ((int)ds.path.size() > cfg.max_depth) { ds.has_value = true; ds.value = T[node].q(); return ds; }
      int i = (first && forced >= 0) ? forced : select(node); first = false; ds.edges.push_back(i);
      int c = T[node].children[i]; if (c < 0) break;
      ds.path.push_back(c); node = c;
      if (!T[c].visits && !T[c].terminal) {   // evaluated but never visited (expand-all child): this descent lands here
        ds.edges.clear(); ds.child = -1;
        if (T[c].pending_eval) ds.needs_eval = true; else { ds.has_value = true; ds.value = T[c].leaf_value; }
        ds.fresh = true; return ds;
      }
    }
    const SNode& lp = T[ds.path.back()];
    if (lp.terminal) { ds.has_value = true; ds.value = lp.tv; ds.edges.clear(); return ds; }
    if (lp.responses.empty()) { ds.has_value = true; ds.value = lp.leaf_value; ds.edges.clear(); return ds; }
    // nearest parked ancestor on the path (or the root process)
    int start = 0; for (int k = (int)ds.path.size() - 1; k >= 1; k--) if (T[ds.path[k]].slot >= 0) { start = k; break; }
    ExpandReq q;
    for (int k = start; k + 1 < (int)ds.path.size(); k++) { const SNode& n = T[ds.path[k]]; int e = ds.edges[k]; q.replay.push_back(n.sigs[e]); }
    q.final = lp.sigs[ds.edges.back()];
    q.park_slot = g_park ? take_slot(ds.path) : -1;
    q.children = g_expand_all && !g_park;
    int from = start == 0 ? -1 : T[ds.path[start]].slot;
    std::vector<uint8_t> res; int attach_node = ds.path.back(), attach_edge = ds.edges.back();
    if (!request(from, q, res)) { if (q.park_slot >= 0) free_slots.push_back(q.park_slot);
      unlink_merged(ds);
      rejected++; SNode t; t.terminal = true; t.tv = lp.player == 0 ? -1.0 : 1.0; t.depth = ds.path.size(); T.push_back(t);
      ds.child = T.size() - 1; ds.attach_node = attach_node; ds.attach_edge = attach_edge; ds.has_value = true; ds.value = t.tv; return ds; }
    bool parked_out; std::string err; std::vector<std::vector<uint8_t>> kids; int c = node_from_result(res, ds.path.size(), parked_out, err, &kids);
    if (c >= 0 && g_debug_reject) { T[c].dbg_path = q.replay; T[c].dbg_path.push_back(q.final); }
    if (c < 0) { if (q.park_slot >= 0) free_slots.push_back(q.park_slot);
      unlink_merged(ds);
      if (g_debug_reject) { std::string path; for (const CandKey& k : q.replay) { path += "["; for (uint64_t v : k) path += std::to_string(v) + ","; path += "]"; }
        std::string fin; for (uint64_t v : q.final) fin += std::to_string(v) + ",";
        fprintf(stderr, "[duelserver] rejected expansion: %s | path %s final [%s] depth %zu\n", err.c_str(), path.c_str(), fin.c_str(), ds.path.size()); }
      rejected++; SNode t; t.terminal = true; t.tv = lp.player == 0 ? -1.0 : 1.0; t.depth = ds.path.size(); T.push_back(t);
      ds.child = T.size() - 1; ds.attach_node = attach_node; ds.attach_edge = attach_edge; ds.has_value = true; ds.value = t.tv; return ds; }
    if (parked_out) T[c].slot = q.park_slot; else if (q.park_slot >= 0) free_slots.push_back(q.park_slot);
    c = attach(attach_node, attach_edge, c, ds.path, nullptr);
    ds.child = c; ds.attach_node = -2; ds.attach_edge = attach_edge;   // already attached
    if (T[c].terminal) { ds.has_value = true; ds.value = T[c].tv; }
    else if (T[c].pending_eval) ds.needs_eval = true;
    else { ds.has_value = true; ds.value = T[c].visits ? T[c].q() : T[c].leaf_value; }
    if (g_expand_all && T[c].slot >= 0 && T[c].visits == 0) expand_all(c, ds.path);
    else if (!kids.empty() && !T[c].terminal && T[c].children.size() == kids.size() && T[c].visits == 0) attach_kids(c, kids, ds.path);
    return ds;
  }
  void finish(Descent& ds) {
    if (ds.child >= 0 && ds.attach_node == -2) ds.path.push_back(ds.child);
    if (!ds.has_value) { ds.value = ds.child >= 0 ? T[ds.child].leaf_value : T[ds.path.back()].leaf_value; ds.has_value = true; }
    for (int n : ds.path) { T[n].visits++; T[n].wsum += ds.value; }
    sims++;
  }
  bool eval_pending(std::vector<Descent>& ds, std::string& err) {
    std::vector<int> pend;
    for (auto& d : ds) if (d.needs_eval) { int c = d.child >= 0 ? d.child : d.path.back(); if (T[c].pending_eval) pend.push_back(c); }
    for (int c : extra_pending) if (T[c].pending_eval) pend.push_back(c);
    extra_pending.clear();
    std::sort(pend.begin(), pend.end()); pend.erase(std::unique(pend.begin(), pend.end()), pend.end());
    if (pend.empty()) { for (auto& d : ds) if (d.needs_eval) { int c = d.child >= 0 ? d.child : d.path.back(); d.value = T[c].leaf_value; d.has_value = true; d.needs_eval = false; } return true; }
    Buf b; b.u32(pend.size());
    for (int c : pend) { const SNode& n = T[c]; b.u8(n.player); b.u16(n.depth); b.f32(n.heur_raw); b.u8(n.responses.size()); b.bytes(n.enc); }
    double te0 = now_us();
    if (!send_msg(fd, RP_EVAL, b)) { err = "eval send failed"; return false; }
    uint8_t tag; std::vector<uint8_t> payload;
    if (!recv_msg(fd, tag, payload) || tag != C_EVAL) { err = "eval reply missing"; return false; }
    g_timers.eval_rt += now_us() - te0;
    Rd r(payload.data(), payload.size()); uint32_t n = r.u32();
    if (n != pend.size()) { err = "eval reply count"; return false; }
    for (int c : pend) { SNode& nd = T[c]; uint8_t k = r.u8(); nd.logits.resize(k); for (int i = 0; i < k; i++) nd.logits[i] = r.f32(); nd.has_logits = true;
      float v = r.f32(); nd.leaf_value = nd.player == 0 ? v : -v; nd.pending_eval = false; if (!cfg.record_children && c != root) { nd.has_enc = false; nd.enc.clear(); nd.enc.shrink_to_fit(); } }
    for (auto& d : ds) if (d.needs_eval) { int c = d.child >= 0 ? d.child : d.path.back(); d.value = T[c].leaf_value; d.has_value = true; d.needs_eval = false; }
    return true;
  }
  bool sweep(int root, const std::vector<int>& cand, std::string& err) {
    std::vector<Descent> ds; for (int e : cand) ds.push_back(descend(root, e));
    if (!eval_pending(ds, err)) return false;
    for (auto& x : ds) finish(x); return true;
  }
  double gumbel() { double u = urand(); return -std::log(-std::log(std::max(u, 1e-12))); }
  int run(int root, int sims, std::string& err) {
    SNode& R = T[root]; int n = R.responses.size(); if (n <= 1) return 0;
    sims = std::min(sims, std::max(8, g_sims_per_cand * n));
    std::vector<double> logits(n, 0.0); if (R.has_logits) logits = R.logits;
    std::vector<double> g(n); for (int i = 0; i < n; i++) g[i] = cfg.explore ? gumbel() : 0.0;
    std::vector<int> order(n); for (int i = 0; i < n; i++) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return g[a] + logits[a] > g[b] + logits[b]; });
    std::vector<int> cand(order.begin(), order.begin() + std::min(cfg.m, n));
    int rounds = std::max(1, (int)std::ceil(std::log2((double)cand.size()))); int used = 0;
    double sign = R.player == 0 ? 1.0 : -1.0;
    if (g_expand_all && !g_park) {
      bool any = false; for (int c : T[root].children) if (c >= 0) any = true;
      if (!any) {   // the root's children from this process, one small fork each
        std::vector<std::vector<uint8_t>> kids;
        for (size_t i = 0; i < T[root].responses.size(); i++) {
          ExpandReq q; q.final_raw = T[root].responses[i]; q.park_slot = -1; q.children = false;
          std::vector<uint8_t> res; if (request(-1, q, res)) kids.push_back(res); else { Buf w2; w2.u8(0); w2.u8(0); w2.f32(0); w2.f32(0); w2.f32(0); std::string ee = "x"; w2.bytes((const uint8_t*)ee.data(), ee.size()); kids.push_back(w2.d); }
        }
        std::vector<int> p0; attach_kids(root, kids, p0);
        std::vector<Descent> none; if (!eval_pending(none, err)) return -1;
      }
    }
    for (int r = 0; r < rounds; r++) {
      int per = std::max(1, (sims - used) / ((rounds - r) * (int)cand.size()));
      for (int k = 0; k < per; k++) { if (!sweep(root, cand, err)) return -1; used += cand.size(); }
      if (cand.size() <= 1) break;
      double s = sigma(T[root]);
      auto score = [&](int i) { int c = T[root].children[i]; double q = (c >= 0 && (T[c].visits || T[c].terminal)) ? sign * child_value(T[c]) : sign * T[root].q(); return g[i] + logits[i] + s * q; };
      std::sort(cand.begin(), cand.end(), [&](int a, int b) { return score(a) > score(b); });
      cand.resize(std::max<size_t>(1, (cand.size() + 1) / 2));
    }
    return cand[0];
  }
  // the root process's prompt may list the same candidates in another zone order
  // than the node remembers (it was first reached along another path): reorder
  // the node's per-edge state to this prompt and adopt its raw responses
  bool realign(int ni, const Obs& obs) {
    SNode& n = T[ni];
    if (n.responses == obs.cands) return true;
    if (obs.sigs.empty() || n.sigs.size() != obs.sigs.size() || obs.sigs.size() != obs.cands.size()) return false;
    std::vector<int> perm(obs.sigs.size(), -1); std::vector<bool> used(n.sigs.size(), false);
    for (size_t i = 0; i < obs.sigs.size(); i++) { for (size_t j = 0; j < n.sigs.size(); j++) if (!used[j] && n.sigs[j] == obs.sigs[i]) { perm[i] = j; used[j] = true; break; } if (perm[i] < 0) return false; }
    SNode m = n; m.responses = obs.cands; m.sigs = obs.sigs; m.raw = obs.raw; m.msg = obs.msg;
    m.edge_merged.assign(perm.size(), 0);
    for (size_t i = 0; i < perm.size(); i++) { m.children[i] = n.children[perm[i]]; m.edge_autos[i] = n.edge_autos[perm[i]]; if (perm[i] < (int)n.edge_merged.size()) m.edge_merged[i] = n.edge_merged[perm[i]]; if (n.has_logits) m.logits[i] = n.logits[perm[i]]; }
    n = m; return true;
  }
  int reroot() {
    if (root < 0) { unconsumed.clear(); by_key.clear(); return -1; }
    int node = root; size_t k = 0; const std::vector<Resp>& played = unconsumed;
    while (k < played.size()) {
      if (node < 0 || T[node].terminal) { node = -1; break; }
      const SNode& n = T[node]; int i = -1; for (size_t j = 0; j < n.responses.size(); j++) if (n.responses[j] == played[k]) { i = j; break; }
      if (i < 0) { node = -1; break; }
      int c = n.children[i]; if (c < 0) { node = -1; break; }
      const std::vector<Resp>& autos = n.edge_autos[i]; bool okk = true;
      for (size_t a = 0; a < autos.size() && k + 1 + a < played.size(); a++) if (played[k + 1 + a] != autos[a]) { okk = false; break; }
      if (!okk) { node = -1; break; }
      k += 1 + autos.size(); node = c;
    }
    if (node >= 0 && k > played.size()) return 0;
    if (node < 0 || T[node].terminal || T[node].responses.empty()) { unpark_all(); T.clear(); by_key.clear(); root = -1; unconsumed.clear(); return -1; }
    std::vector<SNode> nt; std::vector<int> map(T.size(), -1); std::vector<int> stack{node};
    while (!stack.empty()) { int x = stack.back(); stack.pop_back(); if (map[x] >= 0) continue; map[x] = nt.size(); nt.push_back(T[x]); for (int c : T[x].children) if (c >= 0) stack.push_back(c); }
    for (size_t i = 0; i < T.size(); i++) if (map[i] < 0 && T[i].slot >= 0) { Buf e; send_msg(g_pairs[T[i].slot][0], M_EXIT, e); free_slots.push_back(T[i].slot); T[i].slot = -1; }
    for (SNode& n : nt) for (int& c : n.children) if (c >= 0) c = map[c];
    int depth0 = nt[0].depth; for (SNode& n : nt) n.depth -= depth0;
    T.swap(nt); root = 0; unconsumed.clear();
    // the new root's state is this process's duel now; its parked process (if any) is redundant
    if (T[0].slot >= 0) { Buf e; send_msg(g_pairs[T[0].slot][0], M_EXIT, e); free_slots.push_back(T[0].slot); T[0].slot = -1; }
    parked.clear(); for (size_t i = 0; i < T.size(); i++) if (T[i].slot >= 0) parked.push_back(i);
    by_key.clear(); for (size_t i = 0; i < T.size(); i++) if (T[i].has_key && !T[i].terminal) { std::array<uint8_t, 16> kk; memcpy(kk.data(), T[i].key, 16); by_key.emplace(kk, (int)i); }
    return 1;
  }
  void serialize(Buf& b, int best) const {
    b.i32(best); b.u32(sims); b.u32(forks); b.u32(rejected); b.i32(root); b.u32(T.size()); b.u32(transpositions);
    for (const SNode& n : T) {
      b.u8(n.player); b.u8(n.terminal); b.f32(n.tv); b.u32(n.visits); b.f32(n.wsum); b.u16(n.depth);
      b.u8(n.has_logits); b.u8(n.logits.size()); for (double l : n.logits) b.f32(l);
      b.f32(n.leaf_value); b.f32(n.heur_raw); b.u8(n.has_key); b.raw(n.key, 16); b.u8(n.msg); b.bytes(n.raw);
      b.u8(n.responses.size()); for (const Resp& r : n.responses) b.bytes(r);
      b.u8(n.children.size()); for (int c : n.children) b.i32(c);
      for (size_t i = 0; i < n.children.size(); i++) { const auto& ea = i < n.edge_autos.size() ? n.edge_autos[i] : std::vector<Resp>(); b.u8(ea.size()); for (const Resp& r : ea) b.bytes(r); }
      b.u8(n.has_enc); if (n.has_enc) b.bytes(n.enc);
    }
    b.f32(g_timers.total); b.f32(g_timers.fork_wait); b.f32(g_timers.replay); b.f32(g_timers.observe); b.f32(g_timers.quiesce); b.f32(g_timers.eval_rt); b.u32(g_timers.expansions);
  }
};
static Tree g_tree;

static void snapshot_block(Duel& d, Buf& b) {
  PlayerState ps[2]; d.snapshot(ps);
  auto cnt = [](const std::vector<Card>& v) { int n = 0; for (const Card& c : v) if (c.exists) n++; return n; };
  for (int p = 0; p < 2; p++) { b.i32(ps[p].lp); b.u16(ps[p].hand.size()); b.u16(cnt(ps[p].mzone) + cnt(ps[p].szone)); b.u16(ps[p].deck.size()); b.u16(ps[p].grave.size()); }
}
static void info_block(Duel& d, Buf& b) {
  b.i8(d.winner); b.u16(d.turn); b.u16(d.phase); b.u8(d.turn_player); b.u32(d.responses.size()); b.u8(d.finished);
  b.u8(d.has_request); if (d.has_request) { b.u8(d.last_msg); b.bytes(d.last_raw); }
}
static bool setup_duel(Duel& d, Rd& r, std::string& err) {
  for (int i = 0; i < 4; i++) d.seed[i] = r.u64();
  d.flags = r.u64(); d.lp = r.u32();
  for (int k = 0; k < 4; k++) { uint32_t n = r.u32(); d.decks[k].resize(n); for (uint32_t i = 0; i < n; i++) d.decks[k][i] = r.u32(); }
  return d.create(err);
}
static int connect_unix(const std::string& path) {
  int fd = socket(AF_UNIX, SOCK_STREAM, 0);
  sockaddr_un a{}; a.sun_family = AF_UNIX; strncpy(a.sun_path, path.c_str(), sizeof(a.sun_path) - 1);
  if (connect(fd, (sockaddr*)&a, sizeof(a)) < 0) { close(fd); return -1; }
  return fd;
}
static void reap() { int st; while (waitpid(-1, &st, WNOHANG) > 0) {} }

int main(int argc, char** argv) {
  if (argc < 2) { fprintf(stderr, "usage: duelserver <fd>\n"); return 2; }
  int fd = atoi(argv[1]);
  signal(SIGPIPE, SIG_IGN);
  Duel* duel = nullptr;
  uint8_t tag; std::vector<uint8_t> payload;
  while (recv_msg(fd, tag, payload)) {
    reap();
    Rd r(payload.data(), payload.size());
    Buf reply; std::string err;
    bool ok = true;
    switch (tag) {
      case C_PING: break;
      case C_INIT: {
        g_eval_version = r.u8();
        if (const char* g = getenv("YGO_CHAIN_GATE")) g_chain_gate = std::string(g) != "0";
        if (const char* g = getenv("YGO_QUIESCE")) g_quiesce = std::string(g) != "0";
        if (const char* g = getenv("YGO_LEAF_TURN")) g_leaf_turn = std::string(g) == "1";
        if (const char* g = getenv("YGO_DEDUP")) g_dedup = std::string(g) != "0";
        if (const char* g = getenv("YGO_AUTO_STEP")) g_auto_step = std::string(g) != "0";
        if (const char* g = getenv("YGO_SET_SPELLS")) g_set_spells = std::string(g) != "0";
        if (const char* g = getenv("YGO_SIMS_PER_CAND")) g_sims_per_cand = atoi(g);
        if (const char* g = getenv("YGO_PRIOR_MIX")) g_prior_mix = atof(g);
        if (const char* g = getenv("YGO_TRANSPOSE")) g_transpose = std::string(g) != "0";
        if (const char* g = getenv("YGO_EXPAND_ALL")) g_expand_all = std::string(g) == "1";
        if (const char* g = getenv("YGO_PARK")) g_park = std::string(g) == "1";
        if (const char* g = getenv("YGO_POOL")) g_pool = std::max(2, atoi(g));
        g_cache_dir = r.str();
        uint32_t n = r.u32();
        for (uint32_t i = 0; i < n; i++) {
          CardRow c; c.code = r.u32(); c.alias = r.u32(); c.type = r.u32(); c.level_raw = r.u32(); c.attribute = r.u32();
          c.race = r.u64(); c.atk = r.i32(); c.def = r.i32(); c.setcode = r.u64(); g_cards[c.code] = c;
        }
        n = r.u32(); for (uint32_t i = 0; i < n; i++) { uint32_t code = r.u32(); uint16_t idx = r.u16(); g_vocab[code] = idx; }
        n = r.u32(); for (uint32_t i = 0; i < n; i++) { std::string k = r.str(); g_scripts[k] = r.str(); }
        break; }
      case C_NEW_DUEL: {
        delete duel; duel = new Duel();
        ok = setup_duel(*duel, r, err); break; }
      case C_REPLAY: {
        delete duel; duel = new Duel();
        ok = setup_duel(*duel, r, err);
        if (ok) {
          uint32_t n = r.u32();
          for (uint32_t i = 0; i < n && ok; i++) {
            std::vector<uint8_t> resp = r.bytes();
            if (!duel->next_request(err)) { if (!err.empty()) ok = false; break; }
            duel->respond(resp);
          }
          if (ok) { duel->next_request(err); if (!err.empty()) ok = false; }
        }
        break; }
      case C_NEXT: {
        if (!duel) { ok = false; err = "no duel"; break; }
        // idempotent: REPLAY already advanced to the pending request, and
        // processing again would answer it with a stale response buffer
        if (!duel->has_request && !duel->finished) { duel->next_request(err); if (!err.empty()) { ok = false; break; } }
        info_block(*duel, reply); break; }
      case C_RESPOND: {
        if (!duel) { ok = false; err = "no duel"; break; }
        duel->respond(r.bytes()); break; }
      case C_STEP: case C_OBSERVE: {
        if (!duel) { ok = false; err = "no duel"; break; }
        std::vector<uint8_t> stepr; if (tag == C_STEP) stepr = r.bytes();
        Opts o = read_opts(r); g_key_opts = o;
        if (tag == C_STEP) { duel->respond(stepr); duel->next_request(err); if (!err.empty()) { ok = false; break; }
          if (auto_advance(*duel, o, err) < 0) { ok = false; break; } }
        ok = observe(*duel, o, reply, err); break; }
      case C_KEY: {
        if (!duel) { ok = false; err = "no duel"; break; }
        uint8_t key[16]; current_key(*duel, g_key_opts, key); reply.raw(key, 16); break; }
      case C_ADVANCE: {   // the game played these responses since the tree's root: advance the root duel, walk the tree
        if (!duel) { ok = false; err = "no duel"; break; }
        uint32_t n = r.u32();
        for (uint32_t i = 0; i < n && ok; i++) {
          std::vector<uint8_t> resp = r.bytes(); g_tree.unconsumed.push_back(resp);
          if (!duel->has_request && !duel->finished) { duel->next_request(err); if (!err.empty()) { ok = false; break; } }
          duel->respond(resp); duel->next_request(err); if (!err.empty()) { ok = false; break; }
        }
        if (!ok) { g_tree.unpark_all(); g_tree.T.clear(); g_tree.by_key.clear(); g_tree.root = -1; g_tree.unconsumed.clear(); break; }
        reply.i8(g_tree.reroot()); break; }
      case C_SEARCH: {
        if (!duel) { ok = false; err = "no duel"; break; }
        SearchCfg& c = g_tree.cfg; g_root_duel = duel; if (g_park) { ensure_pool(); g_tree.init_slots(); }
        c.sims = r.u16(); c.m = r.u8(); c.cap = r.u8(); c.seed = r.u64(); c.eval_version = r.i8(); c.explore = r.u8(); c.mode = r.u8();
        c.record_children = r.u8(); c.want_root_enc = r.u8(); c.max_depth = r.u16();
        g_tree.rng.seed(c.seed); g_tree.fd = fd; g_tree.sims = g_tree.forks = g_tree.rejected = g_tree.transpositions = 0;
        g_timers = SearchTimers(); double t_search0 = now_us();
        Opts& o = g_opts; o.cap = c.cap; o.seed = c.seed; o.eval_version = c.eval_version; o.want_encode = (c.mode == 1) || c.want_root_enc || c.record_children; o.want_players = false;
        if (!duel->has_request && !duel->finished) { duel->next_request(err); if (!err.empty()) { ok = false; break; } }
        g_root_player = duel->has_request && !duel->last_raw.empty() ? (int)duel->last_raw[0] : -1;   // every request starts with the player byte
        Buf ob; if (!observe(*duel, o, ob, err)) { ok = false; break; }
        Obs obs; parse_observe(ob.d, obs);
        // root: reuse the rerooted node when it is the same decision, else a fresh node
        int rt = -1;
        if (g_tree.root >= 0 && g_tree.unconsumed.empty()) {
          SNode& R = g_tree.T[g_tree.root];
          if (!getenv("YGO_NO_REUSE") && !R.terminal && R.has_key && memcmp(R.key, obs.key, 16) == 0 && R.visits > 0 && g_tree.realign(g_tree.root, obs)) rt = g_tree.root;
        }
        bool keep_tree = rt >= 0;
        if (!keep_tree) {
          if (!g_tree.unconsumed.empty() && g_tree.root >= 0 && obs.cands.size() == 1) {
            // a forced prompt inside the reused tree's run: answer it, keep the tree
            SNode n; n.player = obs.player; n.responses = obs.cands; n.children.assign(1, -1); n.msg = obs.msg; n.raw = obs.raw; n.has_key = true; memcpy(n.key, obs.key, 16); n.heur_raw = obs.heur; n.heur = std::tanh(obs.heur); n.leaf_value = n.heur;
            std::vector<SNode> one{n}; Tree tmp; tmp.T = one; tmp.root = 0; tmp.serialize(reply, 0); break;
          }
          g_tree.unpark_all(); g_tree.T.clear(); g_tree.by_key.clear(); g_tree.unconsumed.clear();
          rt = g_tree.make_node(obs, 0); g_tree.root = rt;
          if (g_tree.T[rt].has_key) { std::array<uint8_t, 16> kk; memcpy(kk.data(), g_tree.T[rt].key, 16); g_tree.by_key.emplace(kk, rt); }
        } else { SNode& R = g_tree.T[rt]; if (o.want_encode && obs.has_enc) { R.has_enc = true; R.enc = obs.enc; } R.msg = obs.msg; R.raw = obs.raw; }
        SNode& R = g_tree.T[rt];
        if (R.terminal || R.responses.size() <= 1) { g_tree.serialize(reply, R.responses.empty() ? -1 : 0); break; }
        if (R.pending_eval) { Tree::Descent d0; d0.child = rt; d0.needs_eval = true; std::vector<Tree::Descent> v{d0}; if (!g_tree.eval_pending(v, err)) { ok = false; break; } }
        int best = g_tree.run(rt, c.sims, err);
        if (best < 0) { ok = false; break; }
        g_timers.total = now_us() - t_search0;
        g_tree.serialize(reply, best); break; }
      case C_SNAPSHOT: { if (!duel) { ok = false; err = "no duel"; break; } snapshot_block(*duel, reply); break; }
      case C_INFO: { if (!duel) { ok = false; err = "no duel"; break; } info_block(*duel, reply); break; }
      case C_CLONE: case C_CLONE_STEP: {
        std::string path = r.str(); std::vector<uint8_t> token = r.bytes();
        pid_t pid = fork();
        if (pid == 0) {
          close(fd);
          int nfd = connect_unix(path);
          if (nfd < 0) _exit(1);
          Buf hello; hello.bytes(token); hello.u32(getpid());
          bool sok = true; std::string serr;
          if (tag == C_CLONE_STEP) {
            std::vector<uint8_t> resp = r.bytes(); Opts o = read_opts(r);
            Buf ob;
            if (!duel) { sok = false; serr = "no duel"; }
            else { duel->respond(resp); duel->next_request(serr); if (!serr.empty()) sok = false;
              else if (auto_advance(*duel, o, serr) < 0) sok = false; else sok = observe(*duel, o, ob, serr); }
            hello.u8(1); hello.u8(sok); if (sok) hello.raw(ob.d.data(), ob.d.size()); else hello.bytes((const uint8_t*)serr.data(), serr.size());
          } else hello.u8(0);
          if (!send_msg(nfd, RP_HELLO, hello)) _exit(1);
          fd = nfd;  // serve on the new connection
          continue;
        }
        if (pid < 0) { ok = false; err = "fork failed"; break; }
        reply.u32(pid); break; }
      default: ok = false; err = "unknown command " + std::to_string(tag);
    }
    if (ok) { if (!send_msg(fd, RP_OK, reply)) break; }
    else { Buf e; e.bytes((const uint8_t*)err.data(), err.size()); if (!send_msg(fd, RP_ERR, e)) break; }
  }
  delete duel;
  _exit(0);
}
