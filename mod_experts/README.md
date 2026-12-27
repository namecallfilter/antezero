# AnteZero Experts & Combo Finisher (Steamodded Mod)

Playtest all **9 AnteZero v2 specialist ShopTilt modes** and the **Ante-8 Combo Finisher Boss** directly in Balatro.

## Install
1. Copy (or symlink) this `mod_experts/` folder into your Balatro `Mods/` folder (requires **Steamodded >= 1.0.0~BETA-1221a** + Lovely).
2. Launch Balatro → **Mods → AnteZero Experts & Combo Boss → Config**:
   - **Specialist Mode (ShopTilt):** Pick `Off (Vanilla)` or any of the 9 v2 niches (`Low Ranks`, `Straights`, `Single-Suit & Flush`, `4/5-of-a-Kind`, `Held-in-Hand Steel Kings / Queens`, `Deck Growth`, `Played Face Cards`, `Weird Scaling`, `Economy & Scaling`).
   - **Gift anchor Joker in 1st Buffoon Pack:** Optional toggle to force a plain, sticker-free anchor Joker into slot 1 of your first Buffoon pack.
   - **Force Ante-8 Combo Finisher Boss:** Forces `The Combo Finisher` (**Violet Vessel 6× + Cerulean Bell + Crimson Heart + Verdant Leaf**, where selling a Joker lifts only Verdant Leaf) as your Ante-8 boss — works both with Specialist Mode on or off!

## Regenerating `presets.lua`
If you tweak `agent/scripts/build_experts.py`, re-run:
```bash
python3 agent/scripts/build_smods_experts.py
```
