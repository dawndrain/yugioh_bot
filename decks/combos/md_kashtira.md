# Kashtira (md_kashtira) combo lines
# Notes for the pilot:
# - Kashtira Fenrir / Kashtira Unicorn: Special Summon from hand only if you control NO monsters (summoning procedure, not an effect).
#   Their search effects are once per turn BY NAME (a 2nd Fenrir cannot search again the same turn).
# - Kashtira Riseheart's hand Special Summon is an activated effect (needs a "Kashtira" monster on your field) and locks you to
#   Xyz-only from the Extra Deck for the turn; Kashtiratheosis applies the same lock. Every line here only uses Xyz Monsters.
# - Riseheart's effect: the banished "Kashtira" card is a COST; the opponent's top 3 are banished face-down on resolution, which is
#   what triggers Kashtira Shangri-Ira's zone lock. A Shangri-Ira effect activation is what enables Kashtira Arise-Heart's 1-material
#   Xyz Summon, so Riseheart must still be on the field (not used as Xyz Material) when its effect resolves.
# - Kashtira Big Bang is a Normal Trap; banishing it from the Deck with Riseheart triggers its "If this card is banished" effect.
# - Extra Deck cards such as Fossil Machine Skull Wagon, Fossil Warrior Skull Knight, Infinitrack Goliath, Donner, Dagger Fur Hire and
#   Baronne de Fleur are not summonable by this Deck; they are Pot of Prosperity banish fodder. Never banish Kashtira Shangri-Ira or
#   Kashtira Arise-Heart to Pot of Prosperity (keep at least 1 Shangri-Ira; 2 if you might want the double-Shangri-Ira lock).

== Line: Kashtira Unicorn 1-card (Arise-Heart + Shangri-Ira + Fenrir)
start: Kashtira Unicorn in hand; you control no monsters. Normal Summon not needed (stays unused).
ends: Kashtira Shangri-Ira (Defense, 1 material: Kashtira Unicorn) + Kashtira Arise-Heart (Attack, 3000, 0 materials) + Kashtira Fenrir (Attack, 2400) on field; 1 opponent zone locked; 4 cards in hand; Kashtiratheosis in GY. Available on opponent's turn: Shangri-Ira Standby Phase effect (Special Summon 1 "Kashtira" monster from Deck, e.g. Kashtira Unicorn or Scareclaw Kashtira); Shangri-Ira locks 1 more zone every time opponent cards are banished face-down; Kashtira Fenrir banishes 1 opponent face-up card face-down when the opponent activates a monster effect; Arise-Heart banishes every card that would go to the GY and attaches 1 banished card per chain (its Quick banish needs 3 materials, usually not ready until later); Shangri-Ira can detach to survive destruction.
1. Special Summon Kashtira Unicorn (by its own procedure: you control no monsters) → Attack Position.
2. Activate Kashtira Unicorn (field, Main Phase ignition) → add Kashtiratheosis from Deck to hand.
3. Activate Kashtiratheosis (hand) → target Kashtira Unicorn (WIND) → Special Summon Kashtira Fenrir (EARTH) from Deck in Defense Position. (Xyz-only lock for the rest of the turn.)
4. Activate Kashtira Fenrir (field, Main Phase ignition) → add Kashtira Riseheart from Deck to hand.
5. Activate Kashtira Riseheart (hand; you control a "Kashtira" monster) → Special Summon Kashtira Riseheart → Attack Position.
6. Xyz Summon Kashtira Shangri-Ira using Kashtira Unicorn + Kashtira Fenrir → Defense Position.
7. Activate Kashtira Riseheart (field, Main Phase ignition; it was Special Summoned this turn) → cost: banish Kashtira Big Bang from Deck → resolution: banish the top 3 cards of the opponent's Deck face-down; Riseheart becomes Level 7.
8. Activate Kashtira Shangri-Ira (field, trigger: opponent's cards banished face-down) as Chain Link 1 → choose 1 unused opponent Main Monster Zone (or S/T Zone) to lock.
9. Activate Kashtira Big Bang (banished, trigger: this card was banished) as Chain Link 2 → target Kashtira Shangri-Ira → add Kashtira Fenrir (attached material) to hand, then Special Summon Kashtira Fenrir from hand → Attack Position. Chain resolves (CL2 then CL1).
10. Xyz Summon Kashtira Arise-Heart by its alternate procedure using Kashtira Riseheart (a Shangri-Ira effect was activated this turn) → Attack Position.
choke: (a) Step 2 Ash Blossom / Effect Veiler / Infinite Impermanence on Unicorn's search: no Kashtiratheosis. Fallback: with Kashtira Riseheart in hand, activate Riseheart (hand), use its effect banishing Kashtira Fenrir from Deck (not Big Bang: no Xyz is on the field yet, so Big Bang would have no target; a banished Fenrir can later be revived by Kashtira Birth), then Xyz Summon Kashtira Shangri-Ira using Kashtira Unicorn + Level 7 Kashtira Riseheart. With Kashtira Birth in hand instead, activate Birth and Normal Summon a Level 7 Kashtira without Tributing, then Xyz Summon Shangri-Ira. (b) Step 3 Ash Blossom on Kashtiratheosis (Special Summon from Deck): Unicorn alone; same fallback as (a). (c) Step 4 Effect Veiler / Infinite Impermanence / Ash Blossom on Fenrir's search: no Riseheart; still Xyz Summon Kashtira Shangri-Ira using Unicorn + Fenrir (an Imperm/Veiler-negated monster can still be Xyz Material), no Arise-Heart. (d) Nibiru: step 9's Fenrir is the 5th summon (Unicorn, Fenrir, Riseheart, Shangri-Ira, Fenrir). If Nibiru is likely, use the guide's anti-Nibiru version: skip step 6, do step 7 (Riseheart becomes Level 7; Big Bang's trigger has no Xyz to target, so nothing happens), then Xyz Summon Kashtira Arise-Heart by its normal procedure using Kashtira Unicorn + Kashtira Fenrir + Level 7 Kashtira Riseheart (4 summons total; ends Arise-Heart alone with 3 materials, so its Quick banish is live on the opponent's turn).
source: adapted from https://ygoprodeck.com/deck/master-1-guide-to-kashtira-october-2022-371033 ("1-Card Combo" and "Anti-Nibiru Combo")
confidence: high for the main steps (checked against card texts: Kashtiratheosis needs different Attributes – Unicorn WIND, Fenrir EARTH; Riseheart's banish is a cost so Big Bang triggers; Arise-Heart's alternate summon only needs a Shangri-Ira effect activation this turn). Medium on how the engine offers the two simultaneous triggers in steps 8-9 (Big Bang's trigger happened at cost time, Shangri-Ira's at resolution; both should be offered together after the chain, either order works).

== Line: Pressured Planet Wraitsoth / Terraforming 1-card (Unicorn line + field spell)
start: Pressured Planet Wraitsoth in hand (or Terraforming: prepend "Activate Terraforming → add Pressured Planet Wraitsoth from Deck"); you control no monsters. Normal Summon stays unused.
ends: Same monsters as the Unicorn line: Kashtira Shangri-Ira (Defense, 1 material) + Kashtira Arise-Heart (Attack) + Kashtira Fenrir (Attack); Pressured Planet Wraitsoth face-up in the Field Zone (monsters gain 100 ATK/DEF per different Attribute on the field: FIRE + DARK + EARTH = +300 here); 1 opponent zone locked; 4 cards in hand (opening 5 minus Wraitsoth, or minus Terraforming when Terraforming fetched Wraitsoth). Available on opponent's turn: everything from the Unicorn line, plus Wraitsoth's once-per-turn trigger: whenever a Kashtira Shangri-Ira you control activates an effect (Standby Phase summon or a zone lock), target and destroy 1 card on the field.
1. Activate Pressured Planet Wraitsoth (hand, Field Spell) → on-activation option: add Kashtira Unicorn from Deck to hand.
2. Special Summon Kashtira Unicorn (by its own procedure: you control no monsters) → Attack Position.
3. Activate Kashtira Unicorn (field, ignition) → add Kashtiratheosis from Deck to hand.
4. Activate Kashtiratheosis (hand) → target Kashtira Unicorn → Special Summon Kashtira Fenrir from Deck in Defense Position.
5. Activate Kashtira Fenrir (field, ignition) → add Kashtira Riseheart from Deck to hand.
6. Activate Kashtira Riseheart (hand) → Special Summon Kashtira Riseheart → Attack Position.
7. Xyz Summon Kashtira Shangri-Ira using Kashtira Unicorn + Kashtira Fenrir → Defense Position.
8. Activate Kashtira Riseheart (field, ignition) → cost: banish Kashtira Big Bang from Deck → banish the top 3 cards of the opponent's Deck face-down; Riseheart becomes Level 7.
9. Activate Kashtira Shangri-Ira (trigger) as Chain Link 1 → lock 1 unused opponent zone.
10. Activate Kashtira Big Bang (banished, trigger) as Chain Link 2 → target Kashtira Shangri-Ira → add Kashtira Fenrir from its materials to hand, then Special Summon it → Attack Position. Chain resolves.
11. Decline Pressured Planet Wraitsoth's trigger (offered because Shangri-Ira activated an effect; going first there is no opponent card to destroy). Its once-per-turn use is then still fresh for the opponent's turn.
12. Xyz Summon Kashtira Arise-Heart by its alternate procedure using Kashtira Riseheart → Attack Position.
choke: (a) Step 1 Ash Blossom on Wraitsoth's search: field spell stays; fallback to any other starter in hand (Kashtira Unicorn / Kashtira Fenrir + Kashtira Birth / Kashtira Fenrir + Kashtiratheosis). (b) Steps 3 and 4 (Unicorn search, Kashtiratheosis) and step 5 (Fenrir search): same fallbacks as the Unicorn line. (c) Nibiru on the 5th summon (step 10): Wraitsoth stays on field; same anti-Nibiru option as the Unicorn line.
source: adapted from https://ygoprodeck.com/deck/master-1-guide-to-kashtira-october-2022-371033 (1-Card Combo) plus Pressured Planet Wraitsoth card text (derived)
confidence: high for steps 1-10 and 12 (same verified sequence as the Unicorn line). Medium for step 11: if the engine offers Wraitsoth's trigger in the same chain as Shangri-Ira/Big Bang rather than afterwards, simply decline it there; whether declining keeps the once-per-turn unused is standard (it does, nothing was activated).

== Line: Kashtira Fenrir + Kashtira Birth 2-card (Arise-Heart + Shangri-Ira with 2 materials + Fenrir, Birth face-up)
start: Kashtira Fenrir + Kashtira Birth in hand; you control no monsters; Normal Summon unused.
ends: Kashtira Shangri-Ira (Defense, 2 materials: Kashtira Fenrir + Kashtira Unicorn) + Kashtira Arise-Heart (Attack, 0 materials) + Kashtira Fenrir (2nd copy, Attack) on field; Kashtira Birth face-up in S/T; Kashtira Big Bang still in Deck; 1 opponent zone locked; 3 cards in hand. Available on opponent's turn: Kashtira Birth's 3rd effect (when the opponent activates a Spell Card or effect and you control a Kashtira monster: banish 3 cards from the opponent's GY face-down → Shangri-Ira locks another zone, Arise-Heart attaches 1); Fenrir's face-down banish on opponent monster effect; Shangri-Ira Standby summon from Deck; Shangri-Ira destruction protection (2 materials).
1. Special Summon Kashtira Fenrir (by its own procedure: you control no monsters) → Attack Position.
2. Activate Kashtira Fenrir (field, ignition) → add Kashtira Unicorn from Deck to hand.
3. Activate Kashtira Birth (hand, Continuous Spell).
4. Normal Summon Kashtira Unicorn without Tributing (Kashtira Birth's continuous effect) → Attack Position.
5. Activate Kashtira Unicorn (field, ignition) → add Kashtiratheosis from Deck to hand.
6. Activate Kashtiratheosis (hand) → target Kashtira Unicorn (WIND) → Special Summon Kashtira Riseheart (FIRE) from Deck in Defense Position. (Riseheart counts as Special Summoned this turn; Xyz-only lock.)
7. Xyz Summon Kashtira Shangri-Ira using Kashtira Fenrir + Kashtira Unicorn → Defense Position.
8. Activate Kashtira Riseheart (field, ignition) → cost: banish Kashtira Fenrir (a 2nd copy) from Deck → banish the top 3 cards of the opponent's Deck face-down; Riseheart becomes Level 7.
9. Activate Kashtira Shangri-Ira (trigger: opponent's cards banished face-down) → lock 1 unused opponent zone.
10. Activate Kashtira Birth (S/T, Main Phase ignition) → Special Summon Kashtira Fenrir from your banished cards → Attack Position. (Its search is already used this turn by name.)
11. Xyz Summon Kashtira Arise-Heart by its alternate procedure using Kashtira Riseheart → Attack Position.
choke: (a) Step 2 Ash Blossom / Veiler / Imperm on Fenrir's search: no Unicorn. Fallback: Kashtira Birth still lets you Normal Summon a Level 7 from hand without Tributing; if you hold Kashtira Riseheart, activate it (hand) and continue Riseheart → Level 7 → Shangri-Ira with Fenrir. (b) Step 5 negation of Unicorn's search: no Kashtiratheosis; Xyz Summon Kashtira Shangri-Ira using Fenrir + Unicorn and stop (Birth stays up for the opponent's turn). (c) Step 6 Ash Blossom on Kashtiratheosis: same as (b). (d) Nibiru: the 5th summon is step 10 (Fenrir, Unicorn, Riseheart, Shangri-Ira, Fenrir). Against Nibiru there is no clean way around it (swapping steps 10 and 11 just makes Arise-Heart the 5th summon). Option: skip step 10 entirely (end Shangri-Ira + Arise-Heart + Birth, 4 summons); Birth's revive is Main Phase only, so it is simply lost that turn.
source: adapted from https://ygoprodeck.com/deck/master-1-guide-to-kashtira-october-2022-371033 ("Fenrir + Kashtira Birth" 2-card combo). The guide continues with "repeat the 1-card combo (Kashtiratheosis → Fenrir → search Riseheart)", which does not work because Fenrir's search is once per turn by name; adapted to Kashtiratheosis → Riseheart and Birth reviving a banished Fenrir.
confidence: high for steps 1-11 (each checked against card text: Birth allows tribute-free Normal Summon of Level 7s; Kashtiratheosis can summon Riseheart directly because FIRE ≠ WIND; Birth revives a banished non-Xyz Kashtira). Alternative at step 8: banish Kashtira Big Bang instead and use its trigger (target Shangri-Ira → add + Special Summon Fenrir) as in the Unicorn line; then Birth's revive is unused and Shangri-Ira has only 1 material.

== Line: Going second – Dark Hole + Kashtira Unicorn (clear monsters, Unicorn line, attack with Fenrir + Arise-Heart)
start: Dark Hole + Kashtira Unicorn in hand, going second; opponent controls monsters, you control none. Normal Summon unused. Pressured Planet Wraitsoth in hand adds damage/removal if available (activate it before step 3 instead of searching nothing).
ends: After battle: Kashtira Shangri-Ira (Defense, 1 material) + Kashtira Arise-Heart (Attack, 3000, 1 material if step 13 resolved) + Kashtira Fenrir (Attack, 2400) on field; 5400 direct damage dealt (more with Wraitsoth); opponent monsters destroyed by Dark Hole; 1 opponent face-up card banished face-down by Fenrir's attack trigger (if they had one); 1-2 opponent zones locked; 3 cards in hand.
1. Activate Dark Hole (hand) → destroy all monsters on the field.
2. Special Summon Kashtira Unicorn (by its own procedure: you control no monsters) → Attack Position.
3. Activate Kashtira Unicorn (field, ignition) → add Kashtiratheosis from Deck to hand.
4. Activate Kashtiratheosis (hand) → target Kashtira Unicorn → Special Summon Kashtira Fenrir from Deck in Defense Position.
5. Activate Kashtira Fenrir (field, ignition) → add Kashtira Riseheart from Deck to hand.
6. Activate Kashtira Riseheart (hand) → Special Summon Kashtira Riseheart → Attack Position.
7. Xyz Summon Kashtira Shangri-Ira using Kashtira Unicorn + Kashtira Fenrir → Defense Position.
8. Activate Kashtira Riseheart (field, ignition) → cost: banish Kashtira Big Bang from Deck → banish the top 3 cards of the opponent's Deck face-down; Riseheart becomes Level 7.
9. Activate Kashtira Shangri-Ira (trigger) as Chain Link 1 → lock 1 unused opponent Main Monster Zone.
10. Activate Kashtira Big Bang (banished, trigger) as Chain Link 2 → target Kashtira Shangri-Ira → add Kashtira Fenrir from its materials to hand, then Special Summon it in Attack Position (it must be in Attack Position to attack; the Kashtiratheosis copy was in Defense). Chain resolves.
11. Xyz Summon Kashtira Arise-Heart by its alternate procedure using Kashtira Riseheart → Attack Position.
12. Enter Battle Phase; declare an attack directly with Kashtira Fenrir.
13. Activate Kashtira Fenrir (field, trigger: this card declares an attack) → target 1 face-up card the opponent controls (e.g. a face-up Continuous/Field Spell) → banish it face-down. (Skip if they have no face-up card.) Follow-ups: Kashtira Shangri-Ira trigger → lock 1 more zone; Kashtira Arise-Heart attaches 1 banished card as material.
14. Declare a direct attack with Kashtira Arise-Heart (5400 total with Fenrir).
choke: (a) Step 1: if the opponent saves a monster in response to Dark Hole, the combo still works (Unicorn's procedure only checks YOUR monsters), but the direct attacks become attacks into that monster; use Forbidden Lance (-800 ATK) or Book of Moon on it. (b) Step 3 / step 5 negations (Ash Blossom, Effect Veiler, Infinite Impermanence): as in the Unicorn line, end with Shangri-Ira or just Unicorn; use Forbidden Lance / Book of Moon to push damage or protect. (c) Opponent's Effect Veiler/Imperm on Fenrir at step 13 only stops the banish; attacks continue. Triple Tactics Talent becomes live if the opponent activated a monster effect during your Main Phase (draw 2 or take control of 1 monster before battle).
source: derived from card texts (Dark Hole, Kashtira Unicorn/Fenrir/Riseheart, Kashtiratheosis, Kashtira Big Bang, Kashtira Shangri-Ira, Kashtira Arise-Heart); combo core adapted from https://ygoprodeck.com/deck/master-1-guide-to-kashtira-october-2022-371033
confidence: medium. Steps are legal per card texts, but this is not a published "standard" going-second line; Kashtira's real going-second plan is the same combo plus Dark Hole / Forbidden Lance / Book of Moon / Triple Tactics Talent as situational breakers, and it does not reach lethal on its own (5400 + 300 with Wraitsoth).
