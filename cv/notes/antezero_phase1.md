# AnteZero's simulator in BalatroEngine's video pipeline: phase 1

2026-11-27. Everything here was run on CPU with at most 4 threads. Upstream code is
BalatroEngine at `a3fea4c`, imported under `cv/`.

## Answers

**Can AnteZero's simulator replace their engine?** Yes for the game rules. One gap is left:
their ground-truth log comes from an old Steamodded build that starts a blind differently
with Marble Joker or Certificate (section 2). The Steamodded of today does not, so the
simulator does not model it, and a video recorded on such a build stops at that point.

- On a real video it was exact. For `youtube.com/watch?v=wInI1W_EaEw` (Magic Deck, Gold
  Stake, seed `LNDW2KK8` from the description) the simulator, given only the seed, deck and
  stake, predicted the first hand, both redraws, the score, the first shop and the jokers
  Riff-Raff created. The prototype below then followed the first 10 minutes (87 actions,
  into ante 3): all 532 HUD numbers read along the way equal the simulator's, and the deck at
  the end equals the deck view on the video's last frame (47 cards, same count for every suit
  and every rank).
- On their one ground-truth log (299 entries, a stress run with 89 jokers) the simulator
  reproduces 273 of 299 logged states exactly, RNG streams included, when each transition is
  tested on its own; 7 more differ only because the log's snapshot was taken mid-action. The
  other 19 are two ways that game's old Steamodded build departs from vanilla, and from
  the Steamodded of today (below). Given only the actions, it diverges at the first blind
  (entry 3) for the same reason.
- Their engine passes its own parity test on that log (0 discrepancies), but that test copies
  the hand, shop, pack, consumables, jokers, blind and score from the log before every step
  and checks a few counters. Their engine cannot deal a hand or fill a shop from a seed.

**What "97%" is.** The share of trajectory steps the pipeline did not flag as `corrupted`
(`clean_pct`). It is the pipeline's own consistency check, not accuracy against a known game.

**What "6 minutes" is.** Almost all stage 1 (finding button clicks in every other frame).
The figure itself is not in the repo; their measured stage 1 speed and the batch runner's
defaults give 5 to 6 minutes for a 50 to 60 minute video on their Ryzen 9800X3D + RTX 5090.

**The seed** comes from the YouTube description, not from OCR. Doc writes it there ("I put
the seeds in the video descriptions"); the seed OCR model is an optional fallback.

## 1. Their pipeline

Stage 1 (`main.py`, CPU): template matching finds which button is pressed in each kept
frame. Output: `{frame: button, box}`.

Stage 2 (`post_processing.py`): removes held-button duplicates, finds the play that ended
each round with a video classifier, decodes the frames it needs in a second pass, runs the
detectors and classifiers on them (hand, joker bar, consumables, shop, pack, HUD OCR), and
steps their Python engine, overwriting engine state with what the classifiers and the OCR
read ("drift recovery").

### "97% data retention"

- Definition: `_summarize_trajectory_cleanliness` and `_aggregate_cleanliness_summary` in
  `vod_pipeline/runner.py`: `clean_steps / total_steps`, where a step is clean unless its
  action has `metadata["corrupted"]`.
- Flags are set by `_flag_corrupted_action` and `_scan_and_quarantine_corrupted_segments`
  (`post_processing.py:3226`, `:3281`). Reasons, by reach:
  - one step: `unexplained_joker_drift`, `transient_inventory_glitch`, `large_ocr_override`
    (the HUD's ante disagrees with the engine, the round is off by 2 or more, or money is off
    by $15 or more), `location_mismatch`, `unexpected_deck_addition`,
    `deck_drift_before_full_deck_resync`;
  - to the end of the round: `hand_size_over_15`, `empty_hand_cv`, `missing_shop_cv`,
    `cashout_without_round_won`;
  - to the end of the run: `downstream_cascade_quarantine`, when several of the above occur
    together.
- Not in the number: videos skipped before processing (no seed or deck in the description,
  shorter than 30 minutes), play after ante 8 (dropped), and steps that are wrong without
  tripping a check. Their batch reports are not in the repo, so the real mix of reasons
  behind the 3% is not known.
- On my 10-minute clip their stage 2 flagged 3 of 95 steps (96.8% clean): one
  `unexplained_joker_drift` (stage 1 missed a Sell click) and two `large_ocr_override` (their
  engine's ante was wrong, 2 against the HUD's 3). It also ended on round 8; the HUD says 7.

### Where the time goes

Their numbers (`notes/template_matching_optimization_README.md`, 9800X3D + RTX 5090):
stage 1 runs at 165.7 kept frames/s (decode on the GPU's NVDEC 42%, template matching 45%).
The batch runner keeps every other frame (`--skip-frames 1`, 30 per second of a 60 fps video)
and runs two stage 1 processes at once; stage 2 is estimated at 10 to 15 s on the GPU. A 55
minute video is 99,000 kept frames: 10 minutes for one process, 5 with two in parallel.

Measured here on the first 10 minutes of the video above (1080p60 H.264, 36,001 frames):

| step | wall time | notes |
|---|---|---|
| stage 1 | 445 s | 3 matching threads, 40 kept frames/s; template matching 80% |
| their stage 2 | 70 s | round-end classifier 19.8, second decode pass 21.7, detectors + classifiers + OCR on 247 frames 21.7, engine 1.9 |
| decode alone | 48.6 s | ffmpeg, 4 threads; keyframes only: 2.8 s |

So on CPU alone a 58 minute video costs about 43 minutes of stage 1 and 7 of stage 2.
Needs a GPU in their setup: video decode in stage 1 (there is a CPU fallback) and the
classifiers in stage 2 (they run on CPU; see above).

### Seed, deck, stake

`vod_pipeline/metadata.py` reads them from the title and description: a labelled seed
(`Magic Deck:` then `LNDW2KK8`), the deck name, and the stake (Gold unless stated). A video
without both is skipped. Fallbacks: the deck by template matching on a few frames
(`vod_pipeline/deck_matcher.py`), and the seed by OCR (`classifiers/seed_ocr/pipeline.py`,
off unless `--allow-ocr-seed-fallback`), which scans the last 7 minutes backwards for the
end-of-run screen and votes over 12 frames.

## 2. Parity

### The log

`testing/telemetry_data/` holds one log: `run_DMF1SJ5Y_299steps.jsonl`, Ghost Deck, White
Stake, 8 antes, 13 hands played with scores up to 1.9e19. It is not a normal game: the mod's
"Setup Test Suite" gave the run 89 negative jokers and 33 negative consumables and made half
the deck Lucky and half Glass. The log has the seed, the full state before every action
(hand, draw pile in order, discard pile, jokers with their counters, consumables, shop, pack,
money, score, every RNG stream) and the action with its target. Nothing needed is missing.

`antezero_bridge/telemetry.py` rebuilds the edited start (injecting the cards in the mod's
order, then two quirks of how the mod made them: under an open menu the game does not mark a
card as seen, and the mod raises the slot limits before the negative editions add theirs).
After that the simulator equals the log's first settled state in every compared field,
including all 13 RNG streams, the draw pile order and To Do List's hand.

Compared at every entry: money, ante, round, hands and discards left, score, blind target,
reroll cost, free rerolls, skips, slot limits, location, blind, boss, tags, the rotating
joker targets, vouchers, hand levels and play counts, the cards of the hand, draw pile,
discard pile, jokers (with cost, sell value, stickers and counters), consumables, shop,
vouchers, packs and open pack, and every RNG stream to 11 digits.

### Results

| | AnteZero simulator | their engine |
|---|---|---|
| given only seed, deck, stake and the actions | start state exact; diverges at entry 3 (the first blind); an action becomes illegal at entry 43 | cannot run this way |
| each transition tested alone (state restored from the log after a miss) | 273 of 299 exact, 7 snapshot timing, 19 Steamodded; all 298 actions legal | 0 discrepancies, on money, hands, discards, reroll cost, deck and discard counts and joker counters only, with every card on screen copied from the log first |

The 7 timing entries: the setup snapshot itself, a $1 payout still easing, and five entries
that are the game's own doing logged as actions (four packs opened by skip tags, one Boss
Tag reroll).

The 19 misses have two causes. Both are ways the logged game, which ran under an old
Steamodded build, departs from vanilla; the log does not say which version it was.

1. **Blind start with Marble Joker and Certificate (13 entries, every blind of the run).**
   The game shuffled before Marble Joker's Stone card joined the deck (the card is the
   bottom card of the logged draw pile at every blind); vanilla, and the simulator, shuffle
   after. Checked directly: with Marble Joker removed the simulator deals the logged hand
   and draw pile exactly. Certificate advanced the `stdseal<ante>` stream, which vanilla
   keeps for Standard Packs.

   **Neither is what Steamodded does today.** Checked in the real game on this PC
   (Steamodded 26.1002, seed `MARBCERT`, both jokers held, six blinds): the vanilla
   simulator matched all 24 transitions in every compared field, the deck's order and every
   RNG stream included. The Stone card is shuffled in, and no `stdseal` stream is rolled.
   The installed code agrees: `SMODS.poll_seal` is called with `guaranteed = true`, which
   skips the `stdseal` roll (`if guaranteed or pseudorandom(...)`), and Marble Joker's events
   are queued before the shuffle. Upstream's history has "make marble joker timing work like
   vanilla (#1386)" on 2026-05-20, and its current `poll_seal` (26.1121) is the same as the
   installed one. So the simulator's `steamodded` rules leave both jokers as in vanilla
   (`sim/tests/steamodded.rs` holds the real game's deal), and the 13 entries stay misses of
   this log.
2. **Sigil, Grim, Familiar, Incantation (6 entries).** Same RNG stream values, different
   suit or rank. The picks fit a suit list in the order Spades, Hearts, Clubs, Diamonds
   (Steamodded's suit table) where vanilla has Spades, Hearts, Diamonds, Clubs. This one
   depends on the version: the copy installed here uses the vanilla lists for these cards.
   Ouija, used once, matched.

I took the simulator to be right about vanilla in both cases (its oracle tests are for
that); I did not rerun the oracle on these cards.

Two more differences are harmless and ignored by the comparison: Steamodded keeps extra
`soul_smods_*` streams, and the art of the first shop's Buffoon Pack comes from
`math.random`.

The first divergence the brief asks for is therefore entry 3: the old build's blind start. With
5 ordinary jokers it would not happen; with Marble Joker in the lineup it happens every round.

The simulator's Steamodded rounding flag made no difference on this log.

### The real video

Doc's mod list (linked from every description) includes Steamodded, so the question is how
often these differences bite in real runs. In the 10 minutes tested: never. Marble Joker,
Certificate and the four spectral cards did not appear, and everything else matched: eight
packs (four Arcana, a Spectral with Immolate and Medium, a Standard whose Gold Seal ace is in
the final deck, two Buffoon), fourteen consumables used (The Fool, Strength, Judgement, The
Emperor, The High Priestess and others), Riff-Raff's four jokers, and The Hook's random
discards. That is one video; see the open points.

## 3. The combined pipeline

Stage 1 stays as it is. Stage 2 becomes a walk over the clicks with the simulator holding
the game. Steps 3 to 5 below are the walk of 2026-11-27, which was measured on ten minutes;
a whole video needed more, and "Whole videos" further down says what replaced them.

1. **Start** `Game(seed, deck, stake)` under vanilla rules (`--rules vanilla`). The
   description gives all three before any frame is decoded. Doc's mod list includes
   Steamodded, but his games multiply the vanilla way: two videos show a score that only
   vanilla's `mult * x` gives (FpKb00LsNcc frame 30942: 10,898, where Steamodded's
   `mult + mult * (x - 1)` gives 10,899; tIu3nyD178A frame 67142), and no recording shows a
   difference of Steamodded's rules (each replays under vanilla to the same game on every
   screen, The Soul's legendaries included).
2. **For each click**, ask the simulator for the legal actions of that button.
   - One legal action (Cash Out, Next Round, Select Blind, Reroll, Skip Pack, a shop with one
     card): take it. No classifier runs. 33 of 90 clicks in the test clip.
   - Several: the hand detector's boxes say which cards are raised (their geometric test, no
     card classifier), and the item detector's boxes say which slot the button sits at.
3. **Check against the next screen** (`reconcile.settle`). Before the next click the HUD
   (money, round score, hands, discards, ante, round) is read and compared with the result
   of every legal action of that button, and of "nothing happened", each with the sales the
   joker bar shows (step 4). A result fits if no other has more of the HUD's numbers and the
   next click's button is legal after it: a Next Round click after which the shop's buttons
   are still clicked did nothing. If the fits differ in the joker bar, the consumables or
   the hand, those are read too. This is where wrong reads are repaired (3 sell slots in the
   clip) and clicks that did nothing are rejected (3 in the clip).
   - The read is recorded if it is one of the fits. If results other than its own fit as
     well, its line gets the comment `# unconfirmed: N other results fit the next screen`:
     it rests on the classifiers alone (12 of the clip's 87 lines, the first of them the
     fifth action, so cutting at the first one would leave nothing). A Skip Blind click is
     always one of these: no number or card read tells it from a click that did nothing.
   - A read that does not fit, or a click the classifiers read nothing of, is replaced only
     if all the fits have one result, and on the cards' word only if they are exactly the
     cards read: a partly matching hand never replaces a read.
   - The walk stops if the fits have several results, if they differ in a HUD number the
     OCR did not read (the round score tells a 324-chip straight from a 308-chip flush that
     both win the blind; without it nothing does), or if the next click's button is legal
     after none of them.
4. **Missed clicks.** A click that is not legal now may be legal after a forced step (Cash
   Out, Next Round, Skip Pack, Select Blind); that step is inserted. A joker missing from the
   bar while the money is up by its sell value is a missed sale (1 in the clip, the one their
   stage 2 flagged); none is inferred of a joker held twice, since the bar does not say which
   copy went. A click whose button is legal neither way stops the walk.
5. **Hold the result to the screen.** After the action (and any missed sale) every HUD
   number the OCR read must be the simulator's, and at least 4 of the 6 must have been read
   (the OCR leaves the ante and the round score unread on 4 of the clip's 90 screens). If
   not, the walk stops and the click is not recorded. The first screen is held to the new
   run the same way. The last click has no screen after it and is not recorded (the clip's
   last, a reroll).
6. **Write** the header and one line per action as a `.bal` file and replay it through
   `antezero_sim.StartPool` as the last check. The header ends in `rules steamodded` for a
   run played by Steamodded's rules, and a replay follows it (`Game.from_recording`); a
   header without it is a vanilla run. Recordings this walk wrote before the header had the
   rules were Steamodded runs with no mark and have to be relabelled, as the fixture was.
   The screen cannot tell the two rule sets apart (on the clip both give the same lines), so
   `--rules` has to be right. A walk that stopped ends in a `# stopped at` comment with the
   reason. Comments are not part of a recording: a start point's script does not keep them.

What happens to their models:

| model | today | with the simulator |
|---|---|---|
| card detector (hand) | every hand action | still needed: which cards are raised |
| card classifier (rank, suit, enhancement, edition, seal) | every hand action | check only, when the HUD leaves a tie |
| shop / joker / pack detector | every action | slot of a button; joker bar for missed sales |
| shop item classifier (which joker, which tarot) | every action | check only |
| HUD OCR | every action, overrides the engine | every action, as the check; never overrides |
| round-end video classifier | every round | not needed: the simulator knows which play wins |
| deck view detector + classifier | when the deck view is open | not needed (optional end-of-run check) |
| seed OCR | fallback | fallback |
| deck matcher | fallback | fallback |

**Seed unknown until the end.** Stage 1 does not use the seed, so it runs first either way.
Before stage 2, read the seed from the end screen (seeking to the tail costs seconds). A
misread seed shows in the first hand, which is not the one the simulator deals, so the few
look-alike readings (8/B, 5/S, 1/I, 2/Z) can be tried and the one whose first hand matches
kept. The walk does not make that comparison yet: with a wrong seed it stops at the first
play, whose score is not the simulator's, after recording the blind's selection and any
discards before it. A video with no readable seed cannot use the simulator and stays on
their stage 2; it also cannot become a `.bal` file, whose header is the seed.

**When the simulator and the video part ways** (an old Steamodded build's difference, a
drag not yet read, a classifier failure nothing repairs): the next screen is not the
simulator's game after any legal action. The walk stops there (steps 3 and 5) and keeps what
came before. This replaces their quarantine rules: a step is either reproduced by the
simulator or not written. What it cannot rule out is a wrong read that the next screen fits
as well as the right one; those lines are the ones marked `unconfirmed`, and a wrong one
among them stays in the recording when the walk stops later.

### Estimates

Accuracy. In the clip, 100% of 532 HUD checks (446 before the round score was read too)
and the final deck. On 2,859 actions of 8
human Gold Stake games (`antezero_bridge/measure.py`):

| what is read after the action | actions it pins to one legal action |
|---|---|
| HUD numbers only | 58.0% (plays 12.9%, discards 0%) |
| + the hand's cards | 81.7% (plays 68.4%, discards 96.9%) |
| + jokers, consumables, shop, pack | 86.6% |

So the screen cannot replace reading which cards are raised, but it checks the read: with
3.2% of actions misread by one card or one slot, the check repaired 75 of 91 and changed no
correct read, leaving 0.56% wrong. Most of those are a kicker in a round's last play, which
leaves the same game. (`measure.py` still breaks ties by the action nearest the read; the
walk now stops instead, so its share of wrong lines is lower and its share of stops is not
measured.) How often the walk reaches the end of a full run is the number to measure.

Speed. Stage 2 is no longer a cost: the prototype took 58 s for the clip on CPU (48 s with
the checks above; frame
decode 21.6, item detector 18.7, hand detector 9.1, simulator 6.7, OCR 1.8), unbatched and
with model loading. Total time stays stage 1. The simulator opens three savings there:
fewer frames (see the experiment below), no second decode pass if stage 1 hands the frames
on, and matching only the buttons legal in the simulator's phase. A fair target is half of
today's time on the same hardware; it has to be measured.

Frame rate experiment, same clip, CPU: stage 1 on every fourth frame (`--skip-frames 3`, 15
per second) took 241 s instead of 445 s (on 4 threads instead of 3), and the walk produced
the same recording with the same HUD agreements. On every sixth frame
(`--skip-frames 5`, 189 s) stage 1 missed a Discard click in the first round and the walk
lost the game: the prototype fills in missed forced clicks and missed sales, not missed
plays or discards. So half the frames is free on this clip, and going further needs plays
and discards inferred from the hand, which the simulator makes possible but which is not
built.

### Speed, second pass (2026-11-28)

Same clip, same machine (i7-10700F, 8 cores; RTX 4060 Ti), nothing else running. Every row
gives the same files: stage 1's actions byte for byte, the walk's recording line for line.

| stage 1 (`main.py --skip-post-processing`) | wall time |
|---|---|
| `--max-workers 3`, as measured in section 1 but on an idle machine | 330 s |
| default (8 threads) | about 205 s |
| `--max-workers 16` | about 180 s |
| `--match-device cuda` | about 110 s |

| the walk (`antezero_bridge/video.py`) | wall time |
|---|---|
| before | 45 s |
| now | 31 s |

Runs differ by about 5%. For a 58 minute video that is 36 minutes before and 14 now with
the GPU, 20 without it (16 threads).

What changed:

- **Stage 1 on all cores.** The 445 s and 330 s runs used 3 threads beside a training job.
  More threads help less than their number: 8 processes scale no better than 8 threads, so
  the limit is the CPU's memory, not Python.
- **Templates matched on the GPU** (`matcher_gpu.py`, `--match-device cuda`, off by
  default so that it never runs beside a training job). OpenCV scores a masked template
  with float64 FFTs and rounds the result to float32; the GPU computes the same sums for a
  batch of 64 frames at once, so its scores are OpenCV's to 2e-7 (measured on every position
  of 21,000 score maps). A match that a difference of 1e-5 could change goes back to OpenCV:
  a score that close to a threshold, two positions that close to each other, a black area.
  That is 8% of the matches, mostly flat areas of the screen, where every
  position scores the same and OpenCV's pick is a matter of rounding. The frame's result
  then compares scores in two more places (`main._process_frame`), and a frame where those
  are within 1e-5 is done again by OpenCV alone. The next chunk of frames is matched while
  the current one is processed, with the templates of the screen state at that moment; a
  state change adds the templates the guess missed.
- **The walk** runs each detector once per frame and shelf (it ran the joker bar's up to
  three times on one frame, and all five shop shelves to find one button's slot), does not
  serialize the game to see that no sale is missing, and filters legal actions by prefix.

What did not help, each measured:

- Keeping a template's result for the next frame whose pixels are the same: 14% of coarse
  passes and 31% of fine ones repeat, 8% of the time. Cards and the background move.
- float32 on the GPU: five times the speed of float64 on this card or more, but its scores
  are not OpenCV's closely enough to tell two positions of a smooth peak apart.
- The same matcher on the CPU through torch: slower than OpenCV.
- Several decoders for the walk's 90 frames: 7.5 s against 8.5 s. FFmpeg already uses every
  core.
- The classifiers on the GPU for the walk (`--device cuda`): 29 s against 32 s, one frame
  at a time and with the models' loading.
- OpenCV's own threads off during stage 1: faster at 8 threads in one run, slower at 3.

Found on the way: `--use-hwaccel` does nothing with FFmpeg 8 or later. `frame.py` passes
`-vsync 0`, which those versions reject, and falls back to OpenCV's decoder without a word.
Every run here decoded with OpenCV. Fixing the flag would change the pixels stage 1 sees
(another conversion from YUV), so it is left alone; decoding is not what limits stage 1 now.

What limits it now: with the GPU, the float64 FFTs (4 ms a frame) and OpenCV's decoder (4 ms
a frame, one thread converting to BGR). Half the frames (`--skip-frames 3`) would halve
both, at the risk the experiment above shows.

### Whole videos (2026-11-28)

The same video in full: 58 minutes, 211,034 frames, one run from the first blind to the win
of the ante 8 boss. Stage 1 with the GPU took 641 s and found 10,682 pressed-button frames.

The walk of 2026-11-27 stopped after 126 actions, at a Sell click it could not place. With
its checks (HUD numbers on every screen; cards only where the HUD left a choice) it would
also have gone wrong without noticing: a planet was used by a click stage 1 missed, and the
simulator kept the card for five screens while every HUD number agreed. What a whole video
has that the clip did not:

| what happens | how often in this video | what the walk does now |
|---|---|---|
| stage 1 misses a click: the pressed Buy button is half under a price tag, a Use or Sell is clicked 8 frames before another button, a pack's Select | 27 found on the cards and the money, 6 without which the next button was not legal | finds the clicks that turn the game into the one on screen (`reconcile.missed_clicks`); for a click without which the next button is not legal, follows each possibility (`reconcile.reaching`) |
| the player drags jokers or hand cards; the order decides scores and what a tarot copies | 54 moves | reads the order off the screen and records `move_joker` / `move_hand` lines |
| two clicks a few frames apart: the screen before the second does not show the first yet | 18 clicks "did nothing", most of them this | the click counts as doing nothing, and its effect as a missed click one screen later |
| stage 1 reports a greyed-out button as pressed | seen once | a click whose button is legal after no result is dropped |
| the score OCR loses a digit ("15,875" read as "15,87", the same on every frame) | under one boss blind | a number not written as the game writes numbers is not read (`video.hud_numbers`) |
| a boss blind colours the HUD and the OCR reads three numbers of six | the last boss | three numbers are enough (`MIN_AGREEMENT`), now that the cards are checked too |

The rules now (`reconcile.results`, `video.follow`):

- **Every screen is checked in full.** After a click, the simulator's game must be the one
  on the screen before the next click in every HUD number read, in the jokers and the
  consumables (the item detector), and in every hand card read (the card classifier). On
  this video the detectors did not once disagree with the simulator where the simulator was
  right: 128 screens of jokers and consumables and 121 hands were compared before the
  checks were made binding.
- **The walk takes the likeliest result and comes back for another.** Where a screen fits
  more than one result (a play whose score was not read, a pack left by a missed click:
  skipped, or which card picked), the classifiers' read is taken first. A wrong one shows
  later (the hand dealt next round tells which card joined the deck): at a click that then
  has no result, the walk goes back click by click, takes another result there, and keeps
  the first that leads past that click (`video.follow`). The recording marks the lines that
  another result fitted as well on their own screen (`# unconfirmed`).
- **Missed clicks are searched for only where no result fits without them**, and a use on
  hand cards counts only if it leaves the hand on screen.

Result: 571 lines to the winning hand, no stop. The recording replays to the same state
under vanilla rules, so a loader that does not know the `rules steamodded` header plays it
too. It is `cv/testing/antezero_fixtures/wInI1W_EaEw.bal`; the clip's fixture is its first
99 lines (the same actions as before, with the drags and with the Sell slots as they are on
screen: the slot reads that looked off by one were right, the simulator's joker order was
not the player's).

The walk took 10 minutes on this video when it first reached the end (640 s; the clip 83 s),
nearly all of it in the search.

**Four more videos (2026-11-28).** Each is a whole Gold Stake run of a later day.

| video | deck | actions recorded | ends |
|---|---|---|---|
| `wInI1W_EaEw` | Magic | 571 | the video's last click (the win) |
| `DDu8tXvMTD4` | Magic | 461 | the video's last click (the ante 8 boss) |
| `jkfdaahxZIc` | Erratic | 509 | the video's last click (the ante 8 boss) |
| `9p7qcNq_79s` | Anaglyph | 350 | stops in the ante 8 boss round, at a Play: 13 jokers, whose order the bar does not show |
| `VmFa2kLrmWg` | Magic | 41 | stops in ante 2: Two Pair is a level higher in the video |

What they had that the first video did not:

- A wrong pack pick that fits its own screen: going back (above) instead of following 16
  games at once, which lost the right one where choices multiplied.
- Whole shop visits that stage 1 saw no click of. The screen of a shop must not sell a card
  the simulator's shop does not (then it was rerolled), and a card gone from the shop that is
  not held was bought and used (`reconcile.holds`, `missed_clicks`). A shop sliding back in
  after a pack shows none of its cards, so the screen may sell fewer.
- Amber Acorn turns the jokers face down; the item detector names the backs as some joker.
  A joker face down in the simulator is any card on the bar.
- Under boss blinds the OCR loses the last digit of a number or reads it twice: round 24 as
  "244", 11 as "1", 21 as "2", $51 as "5", a score of 65 as "6". Such a read counts as the
  number's, for every HUD number (`reconcile._reads`).
- A Wee Joker is the Joker's picture at 0.7 of its size, and the item detector names it a
  Joker: a Joker that low on the screen is a Wee Joker (`video.WEE_HEIGHT`).
- Twelve or more jokers lie so close that the detector reads two of twelve wrong and finds
  eleven of thirteen: a shelf with a card mostly under the next names none (`video.COVERED`),
  and the game may hold more cards than it shows. The joker order is then not read either.
- Cerulean Bell forces a card into every play, so which plays are legal changes when the
  hand is dragged: the legal plays are listed after the drag.

Going back two levels deep (for a way that itself needs a correction the walk made before)
was tried and dropped: no video got further, and the Erratic one used up the replays before
it reached the result that one level finds.

**Speed of the walk (2026-11-28, after a review by four models).** The search read the
simulator's state after every candidate action as the full state dump: 27 KB of JSON, built
in Rust and parsed in Python, 0.8 ms, where the action itself takes 0.007 ms. The walk reads a
dozen fields of it. The binding now gives those alone (`Game.seen()`, 0.006 ms; a test holds
it to the dump on every state of this run), and says whether a button has a legal action
without listing all of them as text (`Game.has_legal`, `Game.legal_codes_of`). The search
also stops at the 16 results it keeps instead of finding up to 1,212 first.

| | before | now |
|---|---|---|
| the clip's walk | 83 s | 30 s |
| the whole video's walk | 640 s | 181 s |
| of which the search | about 510 s | about 38 s |

The recordings are the same (the clip's byte for byte). What is left is not search: 55 s of
seeking to 700 frames that stage 1 had already decoded, and 88 s of the detectors, which run
on the CPU one frame and one shelf at a time. Stage 1 (641 s) is now three quarters of a
video's time.

**A video's walk beside the next video's stage 1.** Two new videos one after the other, each
walk started when its stage 1 ended: stage 1 took 607 s alone and 643 s with the first
video's walk (149 s) running beside it. So a batch costs about one stage 1 per video.

**Stage 1, measured after the review and not changed:**

- Single precision on the GPU with an exact recheck near the top (the review's proposal).
  On this card the coarse pass in single precision takes 39 ms for 64 frames against 101 ms
  in double, and it is 118 of the 300 ms a batch of all 23 templates takes (fine pass 110,
  gathering windows on the CPU 75). Its scores are within 8e-6 of double's at every position
  of 11,200 maps, so a recheck of the positions within 2e-4 of the top would be exact; but
  10 to 20% of the maps have more than eight such positions (flat areas) and would go to
  OpenCV on top of today's 8%. At best a fifth off the matching, less after that. Not built.
- Decoding. One `cv2.VideoCapture` gives a kept frame in 3.9 ms; two at once 2.9 ms each,
  four 2.5 ms, six 2.4 ms. FFmpeg already uses the cores, so decoding the video in pieces
  gains 1.5 times at most, and 105,517 kept frames cost 260 s whatever the matching does.
- So stage 1 with the same pixels has about 1.5 times left in it. More needs the GPU's
  decoder, which gives other pixels (the review measured about 20 levels after the colour
  conversion) and so other stage 1 output; the walk, which now holds every screen to the
  simulator, would be what says whether a recording is still right.

**A start pool from the channel (2026-11-29).** Of the channel's 1,157 videos, 548
descriptions were read before YouTube limited the requests; 268 name one deck and one seed
(December 2025 to November 2026, all 15 decks). `antezero_bridge/pool.py` turns recordings into
a pool in the trainer's layout: the shop after each Cash Out and each blind selection, about 46
start points for a whole game. 23 videos went through before YouTube refused further downloads
("Sign in to confirm you're not a bot"). With the five above: 28 recordings and 923 start
points; 7 walk to the last click, 14 have their last start point in ante 8, 17 in ante 6 or
later. A recording that stops gives the start points before the stop. Stops that the walk
cannot make up for: a whole round of which stage 1 found no click, and artwork drawn over the
play area that the item detector takes for a joker. Stops still open: several Plays or
Discards in quick succession that stage 1 reports as one, and scores that differ for a reason
not found (hand levels or card enhancements that no screen showed).

**Tried on 2026-11-28 with the recordings as the test, and not kept:**

- Every fourth frame instead of every second. Stage 1 takes 300 s instead of 640. The
  10-minute clip and one whole video give the same start points, a second differs in one of
  57, and the third stops after 279 actions instead of 461: clicks are lost that the walk
  does not make up for.
- The frame reader's FFmpeg path (`frame.VideoReader`). It asks FFmpeg for `-vsync 0`, which
  FFmpeg 8 and later refuse, so it has been falling back to `cv2.VideoCapture` without a
  word. With `-fps_mode passthrough` it works, and FFmpeg alone decodes a kept frame in
  1.4 ms on the CPU (2.0 to 2.5 ms with the GPU's decoder and the copy back). But the frames
  come through a pipe, 3 MB each, and in stage 1 a frame then costs 4.4 ms against 3.9 ms:
  three whole videos gave the same recordings in 759, 577 and 572 s (637 and 602 s before
  for the first two). The decoder is where stage 1 spends its time (the GPU matches a frame
  in 1.1 ms of 6), and it would have to hand frames over without a pipe to be faster.

Not known: how many other videos walk to the end. The first needed nine rounds of "see where
it stops, find out why", and each cause was a new one.

## 4. What was built

All under `cv/` in the worktree `C:\Users\Admin\Code\antezero-wt-cv`, branch `cv`.

| file | what |
|---|---|
| `cv/antezero_bridge/telemetry.py` | a telemetry log's start state and actions in the simulator; the field-by-field comparison |
| `cv/antezero_bridge/resync.py` | loads a logged state into the simulator after a miss |
| `cv/antezero_bridge/replay.py` | plays a log, scores every entry, names the Steamodded cause of a miss |
| `cv/antezero_bridge/codes.py` | the numbers of the simulator's injection codes |
| `cv/antezero_bridge/bal.py` | action codes to `.bal` lines and back; replay check |
| `cv/antezero_bridge/reconcile.py` | legal actions of a button, the ones that fit a screen, repair of a read |
| `cv/antezero_bridge/measure.py` | the table and repair numbers above, from `.bal` recordings |
| `cv/antezero_bridge/video.py` | the prototype stage 2: stage 1's clicks to a `.bal` file |
| `cv/matcher_gpu.py` | stage 1's template matching for a batch of frames on the GPU |
| `sim/py/src/screen.rs` | `Game.seen()`: the part of the state dump the walk reads |
| `cv/testing/test_matcher_gpu.py` | the GPU's matches against OpenCV's |
| `cv/testing/test_antezero_parity.py` | the parity test of section 2 |
| `cv/testing/test_antezero_bridge.py` | `.bal` round trip, repair, and the clip's recording against the video's deck view |
| `cv/testing/antezero_fixtures/wInI1W_EaEw_0-600.bal` | the clip's recording: 87 actions and 12 drags |
| `cv/testing/antezero_fixtures/wInI1W_EaEw.bal` | the whole video's recording, 571 lines |
| `cv/notes/antezero_phase1.md` | this report |

On disk but ignored: the clip `cv/assets/local/wInI1W_EaEw_0-600.mp4` (233 MB, the only
download) and `cv/output/` (stage 1 actions, their trajectory, the `.bal` files).

Environment: `C:\Users\Admin\Code\antezero-cv\.venv` (Python 3.12, torch 2.15 for CUDA 13.2,
`antezero_sim` built from this worktree's `sim/py`). From `cv/`; the GPU is used only where a
command names it:

```
PY=/c/Users/Admin/Code/antezero-cv/.venv/Scripts/python.exe
$PY -m unittest testing.test_antezero_parity testing.test_antezero_bridge testing.test_matcher_gpu
$PY testing/test_engine_parity.py --all          # their engine's own test
$PY -m antezero_bridge.measure <folder of .bal files> --games 8 --error 0.05
$PY main.py --input-video assets/local/wInI1W_EaEw_0-600.mp4 --full-video \
    --skip-post-processing --match-device cuda \
    --actions-out output/vod_actions/clip.json --deck magic --stake gold --seed LNDW2KK8
PYTHONPATH=. $PY antezero_bridge/video.py assets/local/wInI1W_EaEw_0-600.mp4 \
    output/vod_actions/clip.json --seed LNDW2KK8 --deck b_magic --stake 8 --rules vanilla \
    --out output/clip.bal
```

## 5. Open: GPU, and the owner's decisions

Decisions:

1. **Old Steamodded builds in the simulator.** All three differences of the log (Marble
   Joker, Certificate, the picks of Sigil, Grim, Familiar and Incantation) are an old
   build's: the Steamodded installed here plays these cards as vanilla does (the two jokers
   checked in the real game, the spectral cards read in its code), and upstream's current
   code agrees for the two jokers. A video recorded on such a build stops where one of these
   cards acts. Marble Joker's changed on 2026-05-20; when the other two changed, and which
   build Doc ran on each video's date, I do not know. Modelling them would need a second set of rules for
   old builds, chosen per video; whether that is worth it depends on how many videos stop
   there (point 4).
2. **Unseeded videos**: keep their stage 2 for them, or leave them out.
3. **License**: upstream has none; nothing here can be published as is.

To measure, on the GPU or over a night of CPU:

4. Full videos: how many runs the walk follows to the end, and where the others stop. One
   video followed to its end is not a rate.
5. Stage 1 on every fourth frame on full videos.
6. The GPU matcher on full videos: its share of matches left to OpenCV, and its memory, on
   more than one clip.

Not verified, or not built:

- Joker and hand drags. The log replay turns them into `move_joker` / `move_hand`; the video
  prototype does not read them. Joker order changes scores, so the HUD check will catch it,
  but the order has to be read from the joker bar to repair it.
- Game speed. Doc's mods allow speeds above 4x and skipped animations; the simulator times
  events at 60 frames per second. No event-order race showed in the clip. The log's first
  divergence looked like one and turned out to be the setup quirk described above.
- The slot read for Sell buttons was off by one in 3 of 4 sales in the clip (repaired by the
  check each time); the geometry needs calibrating.
- Boss blinds with face-down cards, endless mode, runs that are lost: not exercised.
- The 5 to 6 minute figure is derived from their notes and defaults, not measured.
