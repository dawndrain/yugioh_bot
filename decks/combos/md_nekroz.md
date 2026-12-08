# Nekroz (md_nekroz) - combo lines
# Notes for the pilot (checked against the EDOPro scripts in deps/CardScripts/official):
# - Nekroz Mirror / Nekroz Kaleidoscope / Nekroz Cycle: the Ritual Summon activation is HARD once per turn per name
#   (SetCountLimit(1,id)). This matches the original 2015 TCG text (THSF), so it is not an errata change. You can activate
#   one Mirror, one Kaleidoscope and one Cycle in the same turn, never two copies of the same name.
#   Their GY effect ("If you control no monsters: banish this card + 1 Nekroz monster from GY; add 1 Nekroz Spell") has no
#   count limit in the engine, but it needs an empty monster zone.
# - Mirror summons from the hand only. Its materials are tributes from hand or field, and/or Nekroz monsters banished from
#   the GY. Cycle summons from the hand or the GY, using tributes from hand or field. Kaleidoscope takes exactly 1 material
#   (tributed from hand or field, or sent from the Extra Deck) and summons from the hand only.
#   Extra Deck monsters with a Level: Shooting Quasar Dragon (12) and Star Eater (11). Every other Extra Deck card is an
#   Xyz Monster with no Level and cannot be sent.
#   Shooting Quasar Dragon gives 12: Unicore 4 + Valkyrus 8, Clausolas 3 + Trishula 9, or Brionac 6 + Brionac 6.
#   Star Eater gives 11: Unicore 4 + Gungnir 7, or Clausolas 3 + Valkyrus 8.
# - Levels and Types. Clausolas: 3, Warrior. Unicore: 4, Spellcaster. Brionac: 6, Warrior. Gungnir: 7, Spellcaster.
#   Valkyrus: 8, Spellcaster. Trishula: 9, Warrior. Decisive Armor: 10, Dragon. Shurit: 3, Warrior. Great Sorcerer: 4,
#   Spellcaster. Djinn Releaser of Rituals: 3, Fiend. Manju and Senju: 4, Fairy.
# - Shurit's search finds a Warrior Nekroz Ritual Monster (Clausolas, Brionac or Trishula). Great Sorcerer's search finds
#   a Spellcaster one (Unicore, Valkyrus or Gungnir).
#   Brionac's discard effect finds any Nekroz monster except Brionac, including Shurit and Great Sorcerer.
#   Reinforcement of the Army can find Shurit or Nekroz of Clausolas (both are Level 3 Warriors).
# - Trishula's "When Ritual Summoned" banish effect can only be activated if the opponent has at least 1 card in each of
#   hand, field and GY. When going first, turn 1 never meets this.
# - Djinn's lock: the engine applies it to any Ritual Summon that uses Djinn as material, whether Djinn was tributed from
#   the hand or field or banished from the GY.
# - Errata check: none of the card texts used here changed in a way that alters these lines. Brionac's only change was the
#   removal of "cannot be Special Summoned by other ways". The ritual spells' once-per-turn was on the original print.

== Line: Senju + RotA -> Shurit Cycle Valkyrus, draw 2 (going first)
start: Senju of the Thousand Hands, Reinforcement of the Army, Nekroz of Valkyrus; Normal Summon unused
ends: Nekroz of Valkyrus (face-up ATK 2900) alone on field. Hand: Nekroz of Unicore + 2 drawn cards + 2 other opening cards. GY: Nekroz of Clausolas, Nekroz Cycle, Shurit, Nekroz of Brionac, Senju, Great Sorcerer. Spent this turn: Brionac hand effect, Clausolas hand effect, Shurit, Great Sorcerer, Valkyrus draw. Next turn: Unicore's hand effect can return Brionac, Clausolas, Cycle or Shurit from the GY. Cycle's GY search only works while you control no monsters.
1. Normal Summon Senju of the Thousand Hands → trigger: add Nekroz of Clausolas from Deck to hand
2. Activate Nekroz of Clausolas (hand) → cost: discard Nekroz of Clausolas; add Nekroz Cycle from Deck
3. Activate Reinforcement of the Army (hand) → add Shurit, Strategist of the Nekroz from Deck
4. Activate Nekroz Cycle (hand) → Ritual Summon Nekroz of Valkyrus from hand by Tributing Shurit, Strategist of the Nekroz (hand), with Shurit used as the entire Level requirement; Valkyrus face-up Attack
5. Activate Shurit trigger (GY; it was Tributed by a card effect) → add Nekroz of Brionac from Deck
6. Activate Nekroz of Brionac (hand) → cost: discard Nekroz of Brionac; add Great Sorcerer of the Nekroz from Deck
7. Activate Nekroz of Valkyrus (field) → at resolution, Tribute Senju of the Thousand Hands (field) + Great Sorcerer of the Nekroz (hand); draw 2
8. Activate Great Sorcerer of the Nekroz trigger (GY; Tributed by a card effect) → add Nekroz of Unicore from Deck (Nekroz of Gungnir if you want protection in hand instead)
choke: Step 1: Effect Veiler on Senju negates the search. Fallback: Reinforcement of the Army fetches Shurit; Kaleidoscope or Mirror (if in hand) Tributing Shurit can still summon Valkyrus. Otherwise hold Shurit and pass. Ghost Ogre on Senju destroys it but the search still resolves, so continue and Tribute only Great Sorcerer in step 7 (draw 1).
  Step 4: Vanity's Emptiness or Solemn Warning on Cycle. Shurit is not Tributed (or Valkyrus is negated), so there is no Brionac search; hold Shurit and Valkyrus.
  Step 7: Effect Veiler on Valkyrus means no draw and no Great Sorcerer trigger; keep Great Sorcerer for a later Valkyrus.
  Maxx "C" barely matters (1 Special Summon).
source: adapted from Barrett Keys, YCS San Jose 2015, Round 4 Duel 3 (https://yugiohblog.konami.com/2015/ycs/round-4-feature-match-barrett-keys-versus-denny-yu/). His Instant Fusion + Elder Entity Norden -> Abyss Dweller tail is omitted (those cards are not in this list). Same Shurit/Cycle -> Valkyrus core as Joseph Chou, https://yugiohblog.konami.com/2015/ycs/round-4-feature-match-martina-kolsch-versus-joseph-chou/
confidence: high. Every step was checked against the scripts: Cycle allows a hand Ritual Summon with Shurit as whole-Level material; Valkyrus picks its Tributes from hand and/or field at resolution; Shurit's and Great Sorcerer's triggers have separate hard once-per-turn limits.

== Line: Manju + Brionac + Clausolas -> Kaleidoscope (Shooting Quasar) Unicore + Valkyrus (going first)
start: Manju of the Ten Thousand Hands, Nekroz of Brionac, Nekroz of Clausolas; Normal Summon unused
ends: Nekroz of Unicore (face-up ATK 2300) + Nekroz of Valkyrus (face-up ATK 2900). Hand: 1 drawn card + 2 other opening cards. GY: Nekroz of Brionac, Nekroz of Clausolas, Nekroz Kaleidoscope, Shooting Quasar Dragon, Manju. Unicore negates the effects of all face-up monsters Special Summoned from the Extra Deck. Mirror and Cycle are still unused this turn.
1. Normal Summon Manju of the Ten Thousand Hands → trigger: add Nekroz of Unicore from Deck
2. Activate Nekroz of Brionac (hand) → cost: discard Nekroz of Brionac; add Nekroz of Valkyrus from Deck
3. Activate Nekroz of Clausolas (hand) → cost: discard Nekroz of Clausolas; add Nekroz Kaleidoscope from Deck
4. Activate Nekroz Kaleidoscope (hand) → send Shooting Quasar Dragon (Level 12) from Extra Deck to GY; Ritual Summon Nekroz of Unicore (4) + Nekroz of Valkyrus (8) from hand, both face-up Attack
5. Activate Nekroz of Valkyrus (field) → at resolution, Tribute Manju of the Ten Thousand Hands (field); draw 1
choke: Step 1: Effect Veiler on Manju negates the search. Fallback: steps 2-3 still give Valkyrus and Kaleidoscope, but you need a Level 4 partner. Kaleidoscope Tributing Manju summons only Unicore if you have it; otherwise hold.
  Step 4: Vanity's Emptiness, Solemn Warning or Solemn Judgment on Kaleidoscope costs 3 searched cards. If the opponent shows a set card, consider ending with Valkyrus in hand instead.
  Maxx "C" on Kaleidoscope gives the opponent 2 draws.
  Variant: with Nekroz of Gungnir instead of Valkyrus, send Star Eater (Level 11) for Unicore + Gungnir.
source: adapted from Darian Crevier, YCS Dallas 2015, Round 6 Duel 1 turn 2: Kaleidoscope sending Shooting Quasar Dragon for Valkyrus + Unicore (https://yugiohblog.konami.com/2015/ycs/round-6-feature-match-xinyu-jiang-versus-darian-crevier/). The Manju -> Brionac -> Clausolas -> Kaleidoscope search chain is from Jonathon Gomez, https://yugiohblog.konami.com/2015/ycs/top-8-feature-match-jonathon-gomez-versus-ryan-levine/
confidence: high. Kaleidoscope's script checks CheckWithSumEqual(Level, 12) over the hand Nekroz Ritual Monsters with free zones (4 of 5 available here). Valkyrus' "no Level 8" material rule is checked against Shooting Quasar Dragon (12), which passes.

== Line: Djinn lock Trishula via Mirror (going first; also going second)
start: Manju of the Ten Thousand Hands, Nekroz of Brionac, Djinn Releaser of Rituals; Normal Summon unused
ends: Manju (face-up ATK 1400) + Nekroz of Trishula (face-up ATK 2700). While Trishula stays face-up, the opponent cannot Special Summon (Djinn). Hand: 2 other opening cards. GY: Nekroz Mirror. Banished: Nekroz of Brionac. Kaleidoscope and Cycle are still unused this turn.
1. Normal Summon Manju of the Ten Thousand Hands → trigger: add Nekroz Mirror from Deck
2. Activate Nekroz of Brionac (hand) → cost: discard Nekroz of Brionac; add Nekroz of Trishula from Deck
3. Activate Nekroz Mirror (hand) → Ritual Summon Nekroz of Trishula from hand using Djinn Releaser of Rituals (Tributed from hand, Level 3) + Nekroz of Brionac (banished from GY, Level 6) = 9; Trishula face-up Attack; Djinn applies: the opponent cannot Special Summon while this Trishula is face-up
4. Trishula's "When Ritual Summoned" trigger → going first on turn 1: cannot activate (the opponent has no field or GY cards). Going second: activate it → banish 1 random card from the opponent's hand, 1 chosen card from their field, 1 chosen card from their GY; then attack with Trishula and Manju
choke: Step 1: Effect Veiler on Manju means no Mirror. Fallback: Brionac can fetch Nekroz of Clausolas, then discard Clausolas for Mirror (both Brionac and Clausolas end in the GY). Mirror then banishes Brionac (6), Tributes Djinn (3) and summons Trishula, but you need Trishula in hand, so this works only with Trishula already in hand.
  Step 3: Vanity's Emptiness or Solemn Warning on Mirror, or the Trishula summon.
  After the turn: Book of Moon, Castel or any other face-down or bounce effect on Trishula ends the Djinn lock. Trishula's own negation works only from the hand.
  Maxx "C" barely matters.
source: derived from card texts and scripts. Mirror banishing Brionac to make Trishula is from Brandon Wong, YCS Dallas 2015 (https://yugiohblog.konami.com/2015/ycs/round-8-feature-match-brandon-wong-versus-naveen-shankar/).
confidence: medium. Levels and materials are checked against the scripts: Mirror's equal-Level procedure mixes hand Tributes with GY Nekroz banishes; Djinn's EVENT_BE_MATERIAL with REASON_RITUAL grants the lock from any location. I found no period coverage of this exact Djinn sequence. Players more often banished Djinn from the GY, which needs Djinn already in the GY (e.g., Tributed by Valkyrus' draw effect).

== Line: Going second - Unicore + Trishula (Kaleidoscope then Mirror)
start: Manju of the Ten Thousand Hands, Nekroz of Brionac, Nekroz of Clausolas, Nekroz Mirror; Normal Summon unused; the opponent has at least 1 card each in hand, on field and in GY (ideally Extra Deck monsters on field)
ends: Nekroz of Unicore (face-up ATK 2300) + Nekroz of Trishula (face-up ATK 2700) attacking for up to 5000. The opponent has lost 3 cards to Trishula, and their Extra Deck monsters' effects are negated by Unicore. GY: Kaleidoscope, Mirror, Manju. Banished: Brionac, Clausolas. Cycle is still unused this turn.
1. Activate Nekroz of Clausolas (hand) → cost: discard Nekroz of Clausolas; add Nekroz Kaleidoscope from Deck
2. Activate Nekroz of Brionac (hand) → cost: discard Nekroz of Brionac; add Nekroz of Unicore from Deck
3. Normal Summon Manju of the Ten Thousand Hands → trigger: add Nekroz of Trishula from Deck
4. Activate Nekroz Kaleidoscope (hand) → Tribute Manju of the Ten Thousand Hands (field, Level 4); Ritual Summon Nekroz of Unicore from hand, face-up Attack
5. Activate Nekroz Mirror (hand) → banish Nekroz of Brionac (6) + Nekroz of Clausolas (3) from GY; Ritual Summon Nekroz of Trishula from hand, face-up Attack
6. Activate Trishula trigger → banish 1 random card from the opponent's hand, 1 card they control (their best monster or set card), 1 card in their GY
7. Battle Phase: attack with Nekroz of Unicore and Nekroz of Trishula
choke: Step 3: Effect Veiler or Ghost Ogre on Manju's search. Ghost Ogre: the search resolves but Manju is destroyed, so step 4 has no Level 4 material. Fallback: skip step 4 and do step 5 (Trishula) alone. Effect Veiler on Manju means no Trishula: Kaleidoscope Tributing Manju for Unicore still works; keep Mirror.
  Step 4/5: Solemn Warning or Solemn Judgment on a summon, or Vanity's Emptiness (stops both). If Vanity's Emptiness is face-up, the line is dead; use Mystical Space Typhoon on it first if you have it.
  Maxx "C": 2 Special Summons, 2 draws.
  Trishula's trigger needs a card in every zone; if the opponent's GY is empty, skip step 6.
source: adapted from Barrett Keys, YCS San Jose 2015, Round 4 Duel 1 turn 2: Clausolas -> Kaleidoscope, Brionac -> Unicore, Kaleidoscope -> Unicore, then Mirror banishing Brionac + Clausolas -> Trishula (https://yugiohblog.konami.com/2015/ycs/round-4-feature-match-barrett-keys-versus-denny-yu/). Keys sent Herald of the Arc Light, which is not in this list, so Manju is Tributed instead and searches Trishula.
confidence: high. Every material and Level was checked against the scripts. Kaleidoscope's single-material Level 4 makes Unicore; Mirror's GY banish of 9 total makes Trishula (whose "no Level 9" rule is satisfied).

== Line: Going second - Shurit Cycle revives Brionac, bounce 2 Extra Deck monsters
start: Reinforcement of the Army, Nekroz of Brionac, Nekroz of Clausolas; Normal Summon unused; the opponent controls 1-2 face-up monsters Special Summoned from the Extra Deck
ends: Nekroz of Brionac (face-up ATK 2300) on field; up to 2 of the opponent's Extra Deck monsters shuffled away. Hand: Nekroz of Unicore, Nekroz of Trishula (can discard to negate a targeting effect on Brionac), + 2 other cards, Normal Summon still free. GY: Clausolas, Cycle, Shurit.
1. Activate Nekroz of Brionac (hand) → cost: discard Nekroz of Brionac; add Nekroz of Unicore from Deck
2. Activate Nekroz of Clausolas (hand) → cost: discard Nekroz of Clausolas; add Nekroz Cycle from Deck
3. Activate Reinforcement of the Army (hand) → add Shurit, Strategist of the Nekroz from Deck
4. Activate Nekroz Cycle (hand) → Ritual Summon Nekroz of Brionac from the GY by Tributing Shurit, Strategist of the Nekroz (hand) as the entire Level requirement; Brionac face-up Attack
5. Activate Shurit trigger (GY) → add Nekroz of Trishula from Deck
6. Activate Nekroz of Brionac (field) → target up to 2 face-up monsters the opponent controls that were Special Summoned from the Extra Deck; shuffle them into the Deck
7. Battle Phase: attack with Nekroz of Brionac (and with a Normal Summoned monster if you have one)
choke: Step 4: Vanity's Emptiness or Solemn Warning means no Brionac. Shurit stays in hand if Cycle itself is negated.
  Step 6: the targeted opponent chains a Quick Effect, Effect Veiler on Brionac, or Breakthrough Skill. Fallback: discard Nekroz of Trishula (hand) to negate a targeting effect on Brionac.
  Maxx "C" is a minor cost (1 draw).
source: derived from card texts, with Cycle reviving a Nekroz from the GY by Tributing Shurit as in Darian Crevier's and Naveen Shankar's YCS Dallas 2015 turns (https://yugiohblog.konami.com/2015/ycs/round-6-feature-match-xinyu-jiang-versus-darian-crevier/, https://yugiohblog.konami.com/2015/ycs/round-8-feature-match-brandon-wong-versus-naveen-shankar/). The Clausolas -> Cycle and RotA -> Shurit pieces match Keys at YCS San Jose 2015.
confidence: high. Cycle's script allows the GY as summon location; Brionac's material rule (not Brionac) is satisfied by Shurit; Brionac's discard and field effects have separate once-per-turn counters.
