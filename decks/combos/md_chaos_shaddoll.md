# Chaos Shaddoll (md_chaos_shaddoll) - combo lines
# Notes for the pilot (checked against the EDOPro scripts in deps/CardScripts/official):
# - Every Shaddoll main-deck monster is a DARK Spellcaster.
#   Levels: Shaddoll Falco 2 (Tuner), Shaddoll Hedgehog 3, Shaddoll Squamata 4, Shaddoll Dragon 4, Shaddoll Beast 5.
#   LIGHT monsters in the deck: Lyla (Level 4 Spellcaster), Raiden (Level 4 Warrior, Tuner), White Dragon Wyverburster (4),
#   Black Luster Soldier - Envoy of the Beginning (8). DARK non-Shaddolls: Chaos Sorcerer (6), Black Dragon Collapserpent (4).
# - Each Shaddoll monster's "If this card is sent to the GY by a card effect" trigger checks REASON_EFFECT. Fusion materials
#   (Shaddoll Fusion, Super Polymerization), Squamata/Construct/Sinister Shadow Games sends, and Raiden/Lyla mills all
#   trigger it.
#   These do NOT trigger it: Charge of the Light Brigade's mill (a COST), Super Polymerization's discard (a COST), and
#   being used as Synchro/Xyz material.
#   Each Shaddoll monster has a hard "1 effect per turn" limit, so a second Beast in the same turn draws nothing.
# - El Shaddoll Winda: the engine counts Special Summons made earlier in the turn (EFFECT_SPSUMMON_COUNT_LIMIT with the
#   global count). Once Winda is on the field you cannot Special Summon again that turn, because Winda's own Fusion
#   Summon counts. Summon Winda last; don't plan a Falco Special Summon after it.
# - Shaddoll Fusion can use Deck materials only if the opponent controls a monster Special Summoned from the Extra Deck,
#   and only 1 Shaddoll Fusion can be activated per turn (hard, oath).
#   Collapserpent and Wyverburster: each name's summon procedure is once per turn.
# - Vanity's Emptiness destroys itself when a card is sent from your Deck or field to your GY while it is face-up.
#   Activate it after your own mills and sends are done; Raiden's/Lyla's End Phase mill and Construct/Squamata sends kill it.
# - Errata check:
#   - Raiden: the TCG ignition mill was hard once per turn from its first print. The later errata only changed the
#     End Phase mill from "During each of your End Phases" to "Once per turn, during your End Phase". Neither affects these
#     lines.
#   - El Shaddoll Winda: unchanged; it always read "Cannot be destroyed by an opponent's card effects".
#   - Other cards: no functional errata on Shaddoll Fusion, the Shaddoll monsters, Construct, Chaos Sorcerer, BLS-EotB,
#     Collapserpent, Wyverburster or Lyla relevant here.
#   - Note: this list runs 3 Super Polymerization (the card was Limited from 2014-10-01).

== Line: Shaddoll Fusion -> El Shaddoll Winda, Set a flip (going first)
start: Shaddoll Fusion, Shaddoll Squamata, Shaddoll Beast; Normal Summon/Set unused
ends: El Shaddoll Winda (face-up ATK 2200; each player can Special Summon only once per turn; it cannot be destroyed by the opponent's card effects). Shaddoll Dragon is Set face-down DEF, with backrow Set from hand (Sinister Shadow Games or Vanity's Emptiness if held). Hand: 1 drawn card + 2 other cards. GY: Shaddoll Fusion, Squamata, Beast, Hedgehog.
  Available on the opponent's turn: Sinister Shadow Games (send a Shaddoll card, then flip Shaddoll Dragon face-up → return 1 opponent card to hand).
  If Winda leaves the field: it adds Shaddoll Fusion back from the GY.
1. Activate Shaddoll Fusion (hand) → Fusion Summon El Shaddoll Winda using Shaddoll Squamata (hand) + Shaddoll Beast (hand); Winda face-up Attack
2. Activate triggers in one chain: CL1 Shaddoll Squamata (GY; sent by card effect) → send Shaddoll Hedgehog from Deck to GY; CL2 Shaddoll Beast (GY; sent by card effect) → draw 1. Beast resolves first, then Squamata
3. Activate Shaddoll Hedgehog trigger (GY; sent by card effect) → add Shaddoll Dragon from Deck to hand
4. Set Shaddoll Dragon (Normal Set, face-down Defense)
5. Set Spell/Trap cards from hand (Sinister Shadow Games and/or Vanity's Emptiness if held)
choke: Step 1: era hand traps can't touch a Spell (Effect Veiler hits only monsters on the field). Solemn Warning, Vanity's Emptiness or Black Horn of Heaven stop the Fusion Summon, and the materials are already in the GY (their triggers still happen). Fallback: Set the Hedgehog-searched Shaddoll anyway.
  Step 2: Effect Veiler cannot hit GY triggers. Maxx "C" draws 1 (only 1 Special Summon).
  After the turn: Winda is weak to battle and to non-destruction removal (bounce, banish, Castel, Book of Moon).
source: derived from card texts. The Squamata -> Hedgehog/Beast send pattern and Winda going first follow Hoban's Toronto deck notes (https://ygoprodeck.com/article/historic-decks-2014-ycs-toronto-1st-place-shaddolls-17175). For Shaddoll Fusion -> Winda with Squamata sending Shaddoll Dragon, see https://yugiohblog.konami.com/2014/ycs/round-5-feature-match-chancy-wigglestove-versus-nicolas-volk/
confidence: high. Winda materials (Shaddoll + DARK) and every trigger were checked in the scripts. Only Special Summon in the line is Winda itself, so its summon limit doesn't interfere.

== Line: Lightsworn mill turn - Charge -> Raiden, Shaddoll Fusion -> Construct (going first)
start: Charge of the Light Brigade, Shaddoll Fusion, Shaddoll Squamata, Lyla, Lightsworn Sorceress; Normal Summon unused
ends: El Shaddoll Construct (face-up ATK 2800), Raiden, Hand of the Lightsworn (face-up ATK 1700, or 1900 if its mill hit a Lightsworn), Shaddoll Falco (face-down DEF). Set backrow from hand. Hand: 1 drawn card (Beast) + 1 other + any cards from mill triggers. GY: Charge, Shaddoll Fusion, Squamata, Lyla, Beast + 3 (Charge) + 2 (Raiden) + 2 (End Phase) random milled cards. Raiden mills 2 at your End Phase (mandatory).
1. Activate Charge of the Light Brigade (hand) → cost: send the top 3 cards of your Deck to the GY (random; a cost, so milled Shaddoll monsters do NOT trigger); add Raiden, Hand of the Lightsworn from Deck
2. Normal Summon Raiden, Hand of the Lightsworn (face-up Attack)
3. Activate Raiden, Hand of the Lightsworn (field) → send the top 2 cards of your Deck to the GY (random; an effect, so each milled Shaddoll monster may activate its trigger: Beast draw 1, Falco Special Summons itself face-down, Hedgehog adds a Shaddoll monster, Squamata sends a Shaddoll card; Dragon has no target on turn 1). Raiden gains 200 ATK if a Lightsworn monster was milled
4. Activate Shaddoll Fusion (hand) → Fusion Summon El Shaddoll Construct using Shaddoll Squamata (hand) + Lyla, Lightsworn Sorceress (hand); Construct face-up Attack
5. Activate triggers in one chain: CL1 Shaddoll Squamata (GY) → send Shaddoll Beast from Deck to GY; CL2 El Shaddoll Construct (field; Special Summoned) → send Shaddoll Falco from Deck to GY. If step 3 already used Beast's or Falco's effect this turn, send Shaddoll Hedgehog (adds Shaddoll Dragon) instead
6. Activate triggers in one chain: Shaddoll Beast (GY) → draw 1; Shaddoll Falco (GY) → Special Summon itself in face-down Defense Position
7. Set Spell/Trap cards from hand (e.g., Sinister Shadow Games, Vanity's Emptiness)
8. End Phase: Raiden's mandatory trigger → send the top 2 cards of your Deck to the GY (random; Shaddoll triggers as in step 3 if that Shaddoll's effect is unused)
choke: Step 3: Effect Veiler on Raiden (the Lyla/Construct part still works).
  Step 4: Solemn Warning, Vanity's Emptiness or Black Horn of Heaven on the Construct summon. Fallback: Set Squamata (Normal Summon already used, so it stays in hand), keep Lyla.
  Maxx "C" on Construct/Falco: up to 2 draws.
  Mill variance: the cards milled in steps 1, 3 and 8 are random. A step-5 send must pick a Shaddoll whose effect is still unused this turn, so the exact sends depend on the mills.
source: adapted from the Lightsworn-Shaddoll description in https://ygoprodeck.com/article/historic-decks-2014-ycs-toronto-1st-place-shaddolls-17175 (Raiden/Lyla mill to start Shaddoll engine, Construct needs a LIGHT). The sequence itself is derived from card texts.
confidence: medium. The deterministic core (steps 1, 2, 4-7) is checked in the scripts. The milled cards (steps 1, 3, 8) and their triggers vary with Deck order. Charge's mill is a cost per its script, so do not expect Shaddoll triggers from it.

== Line: Construct into Collapserpent + Raiden Synchro (Stardust Spark Dragon) and Wyverburster (going first)
start: Shaddoll Fusion, Shaddoll Squamata, Lyla, Lightsworn Sorceress, Raiden, Hand of the Lightsworn, Black Dragon Collapserpent (a full 5-card opening); Normal Summon unused
ends: El Shaddoll Construct (face-up ATK 2800), Stardust Spark Dragon (face-up ATK 2500; Quick Effect once per turn: 1 face-up card you control can't be destroyed once this turn), White Dragon Wyverburster (face-up ATK 1700), Shaddoll Falco (face-down DEF). Hand: 1 card (Beast draw). GY: Shaddoll Fusion, Squamata, Raiden, Collapserpent (+2 random if step 6 used). Banished: Lyla, Shaddoll Beast.
  Next turn: Flip Summon Falco to Special Summon Squamata face-down from the GY. If Wyverburster leaves the field to the GY, it adds Collapserpent.
1. Activate Shaddoll Fusion (hand) → Fusion Summon El Shaddoll Construct using Shaddoll Squamata (hand) + Lyla, Lightsworn Sorceress (hand); Construct face-up Attack
2. Activate triggers in one chain: CL1 Shaddoll Squamata (GY) → send Shaddoll Beast from Deck to GY; CL2 El Shaddoll Construct (field) → send Shaddoll Falco from Deck to GY
3. Activate triggers in one chain: Shaddoll Beast (GY) → draw 1; Shaddoll Falco (GY) → Special Summon itself in face-down Defense Position
4. Special Summon Black Dragon Collapserpent (by its own procedure: banish Lyla, Lightsworn Sorceress (LIGHT) from GY), face-up Attack
5. Normal Summon Raiden, Hand of the Lightsworn (face-up Attack)
6. (optional, random) Activate Raiden (field) → send the top 2 cards of Deck to GY; resolve any Shaddoll triggers. Skip this step when verifying deterministically
7. Synchro Summon Stardust Spark Dragon using Raiden, Hand of the Lightsworn (Level 4 Tuner) + Black Dragon Collapserpent (Level 4); face-up Attack
8. Activate Black Dragon Collapserpent trigger (GY; sent from the field) → add White Dragon Wyverburster from Deck
9. Special Summon White Dragon Wyverburster (by its own procedure: banish Shaddoll Beast (DARK) from GY), face-up Attack
choke: Step 1: Solemn Warning, Vanity's Emptiness or Black Horn on Construct. Fallback: Normal Summon Raiden; with no LIGHT in the GY, Collapserpent is stuck unless Raiden mills one.
  Step 4/7/9: Maxx "C" (4-5 Special Summons in the line). If Maxx "C" is chained, stop after step 3 or 4 and keep Collapserpent and Raiden for the next turn.
  Step 7: Solemn Warning on Stardust Spark Dragon. Collapserpent still goes to the GY as material, so step 8 still happens.
  Effect Veiler cannot stop Collapserpent's GY trigger.
  Variants: Scrap Dragon instead of Stardust Spark (going second, to destroy 1 own + 1 opponent card). Black Rose Dragon (Level 7) needs Raiden + Shaddoll Hedgehog instead.
source: derived from card texts. The Collapserpent/Wyverburster as Synchro/Xyz fodder role is from https://ygoprodeck.com/article/historic-decks-2014-ycs-toronto-1st-place-shaddolls-17175 ("They can replace themselves when used for Synchro Summons"; Raiden as the convenient Level 4 Tuner for Level 8 Synchros).
confidence: medium-high. Every summon condition and trigger was checked in the scripts (Collapserpent's/Wyverburster's IsPreviousLocation(ONFIELD) search; Synchro procedure 1 Tuner + 1+ non-Tuner). Zone count is fine (4 Main Monster Zones at the end). It needs a precise 5-card hand.

== Line: Going second - Shaddoll Fusion from the Deck (opponent has an Extra Deck monster) + Chaos Sorcerer
start: Shaddoll Fusion, Chaos Sorcerer, Raiden, Hand of the Lightsworn; Normal Summon unused; the opponent controls at least 1 face-up monster Special Summoned from the Extra Deck (and ideally a Spell/Trap for Shaddoll Dragon)
ends: El Shaddoll Construct (face-up ATK 2800), Chaos Sorcerer (face-up ATK 2300; it banished 1 opponent monster, so it cannot attack this turn), Raiden (face-up ATK 1700). 1 opponent Spell/Trap destroyed. Hand: 1 drawn card (Beast) + other cards. GY: Shaddoll Fusion, Beast, Dragon. Banished: Lyla, Squamata. Damage: Construct 2800 + Raiden 1700 if the opponent's field is clear. Construct destroys any Special Summoned monster it battles at the start of the Damage Step.
1. Activate Shaddoll Fusion (hand) → Fusion Summon El Shaddoll Construct using Shaddoll Squamata (Deck) + Lyla, Lightsworn Sorceress (Deck); Construct face-up Attack
2. Activate triggers in one chain: CL1 Shaddoll Squamata (GY) → send Shaddoll Dragon from Deck to GY; CL2 El Shaddoll Construct (field) → send Shaddoll Beast from Deck to GY
3. Activate triggers in one chain: Shaddoll Beast (GY) → draw 1; Shaddoll Dragon (GY) → target 1 Spell/Trap the opponent controls → destroy it. If the opponent has no Spell/Trap, have Squamata send Shaddoll Hedgehog instead in step 2 (adds a Shaddoll monster)
4. Special Summon Chaos Sorcerer (by its own procedure: banish Lyla, Lightsworn Sorceress (LIGHT) + Shaddoll Squamata (DARK) from GY), face-up Attack
5. Activate Chaos Sorcerer (field) → target 1 face-up monster the opponent controls (the one Construct can't run over, e.g., a non-Special-Summoned or the biggest one) → banish it
6. Normal Summon Raiden, Hand of the Lightsworn (face-up Attack)
7. (optional, random) Activate Raiden (field) → send the top 2 cards of Deck to GY
8. Battle Phase: attack with El Shaddoll Construct and Raiden (Chaos Sorcerer cannot attack this turn)
choke: Step 1: the opponent removes their only Extra Deck monster in response (bounce, flip face-down, Tribute it, etc.). Deck materials are then illegal at resolution and the Fusion fails unless the hand has materials. Fallback: Shaddoll + LIGHT from hand.
  Steps 1/4: Solemn Warning or Black Horn of Heaven on Construct or Chaos Sorcerer.
  Step 5: Effect Veiler on Chaos Sorcerer. Fallback: attack into the monster with Construct (it destroys Special Summoned monsters).
  Maxx "C": 2 Special Summons.
  The opponent's face-up Vanity's Emptiness stops the whole line. It is destroyed only when a card goes to ITS CONTROLLER's GY from their Deck or field; your sends don't count. Fallback: Normal Summon Lyla and use her effect to destroy it, then continue without Raiden's summon.
source: derived from card texts. The Deck-fusion advantage ("completely circumvented the card advantage issues associated with fusion decks") and Chaos cards banishing hard-to-remove monsters are from https://ygoprodeck.com/article/historic-decks-2014-ycs-toronto-1st-place-shaddolls-17175
confidence: high. Shaddoll Fusion's fextra Deck condition (IsSummonLocation(LOCATION_EXTRA) on the opponent's monster), Construct's materials and every trigger were checked in the scripts. Black Luster Soldier - Envoy of the Beginning can replace Chaos Sorcerer in step 4 with the same LIGHT + DARK banish (it can target any monster, face-down included).

== Line: Going second - Super Polymerization on the opponent's monster
start: Super Polymerization, Shaddoll Squamata, 1 other card to discard; Normal Summon unused; the opponent controls a face-up LIGHT monster (for Construct) or a face-up DARK monster (for Winda)
ends: El Shaddoll Construct (face-up ATK 2800) or El Shaddoll Winda (face-up ATK 2200). The opponent's monster has been used as material (it is not destroyed, so no "destroyed" floating effects), and 1 opponent Spell/Trap is destroyed by Shaddoll Dragon. Hand: 1 drawn card (Beast) + rest. GY: Super Polymerization, discarded card, Squamata, Beast, Dragon.
1. Normal Summon Shaddoll Squamata (face-up Attack)
2. Activate Super Polymerization (hand) → cost: discard 1 card (a cost, so a discarded Shaddoll does not trigger); Fusion Summon El Shaddoll Construct using Shaddoll Squamata (your field) + the opponent's face-up LIGHT monster (or El Shaddoll Winda using Squamata + the opponent's face-up DARK monster). Neither player can respond to Super Polymerization
3. Activate triggers in one chain: CL1 Shaddoll Squamata (GY) → send Shaddoll Beast from Deck to GY; CL2 El Shaddoll Construct (field; skip if you made Winda) → send Shaddoll Dragon from Deck to GY
4. Activate triggers in one chain: Shaddoll Beast (GY) → draw 1; Shaddoll Dragon (GY) → target 1 Spell/Trap the opponent controls → destroy it (if you made Winda, Squamata sends Shaddoll Dragon instead of Beast to get this)
5. Battle Phase: attack with El Shaddoll Construct (or Winda)
choke: Step 1: Bottomless Trap Hole, Solemn Warning, Torrential Tribute or Book of Moon (face-down Squamata is not a legal material) on Squamata before Super Polymerization kills the line. Fallback: if Squamata is destroyed by effect it still triggers (send a Shaddoll card); hold Super Polymerization for the next Shaddoll.
  Step 2: Super Polymerization itself can't be responded to. Solemn Warning on the resulting Fusion Summon still works.
  Maxx "C": 1 Special Summon.
  Follow-up: if the opponent still controls an Extra Deck monster, Shaddoll Fusion can use Deck materials (check after Super Polymerization resolves).
source: adapted from Super Polymerization plays in 2014 YCS coverage (Marc Carisse discarding for Construct: https://yugiohblog.konami.com/2014/ycs/round-9-feature-match-bo-tang-versus-marc-carisse/; Volk/Wigglestove: https://yugiohblog.konami.com/2014/ycs/round-5-feature-match-chancy-wigglestove-versus-nicolas-volk/), and the Super Poly description in https://ygoprodeck.com/article/historic-decks-2014-ycs-toronto-1st-place-shaddolls-17175
confidence: medium-high. Materials and triggers were checked in the scripts. The engine's Super Polymerization script only accepts face-up monsters from the opponent's field (fextra uses IsFaceup). The discard is a cost and won't trigger Shaddolls.
