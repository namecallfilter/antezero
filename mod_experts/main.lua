-- AnteZero Experts & Combo Finisher — Steamodded playtest mod
-- Drop this folder into your Balatro Mods/ directory and configure under:
--   Mods -> AnteZero Experts & Combo Boss -> Config

AZE = AZE or {}
AZE.mod = SMODS.current_mod
AZE.cfg = AZE.mod.config
AZE.presets = assert(SMODS.load_file("presets.lua"))()

local function current_preset()
  local idx = tonumber(AZE.cfg.preset_idx) or 1
  if idx < 1 or idx > #AZE.presets then idx = 1 end
  local p = AZE.presets[idx]
  if p and p.id ~= "off" then return p end
  return nil
end

-- ============================================================================
-- 1. Combo Finisher Showdown Boss
--    Violet Vessel (6x) + Cerulean Bell + Crimson Heart + Verdant Leaf
--    Selling 1 Joker lifts the Verdant Leaf card debuff, while Vessel/Bell/Heart
--    stay active (exact AnteZero boss_gauntlet combo rules).
-- ============================================================================
SMODS.Blind({
  key = "combo",
  loc_txt = {
    name = "The Combo Finisher",
    text = {
      "Very large blind (6x),",
      "1 card always forced selected,",
      "1 random Joker disabled each hand,",
      "cards debuffed until 1 Joker sold",
    },
  },
  dollars = 8,
  mult = 6,
  boss = { showdown = true },
  boss_colour = HEX("7C3AED"),
  pos = { x = 0, y = 29 }, -- Violet Vessel icon

  set_blind = function(self)
    G.GAME.blind.az_leaf_lifted = (#G.jokers.cards == 0)
    G.GAME.blind.prepped = true
  end,

  recalc_debuff = function(self, card, from_blind)
    if G.GAME.blind.disabled then return false end
    if card.area == G.jokers then
      return card.debuff
    end
    if not G.GAME.blind.az_leaf_lifted then
      return true
    end
    return false
  end,

  press_play = function(self)
    if not G.GAME.blind.disabled and G.jokers and G.jokers.cards[1] then
      G.GAME.blind.triggered = true
      G.GAME.blind.prepped = true
    end
  end,

  drawn_to_hand = function(self)
    if G.GAME.blind.disabled then return end
    -- Cerulean Bell: force 1 card selected in hand
    if G.hand and G.hand.cards and #G.hand.cards > 0 then
      local any_forced = false
      for _, v in ipairs(G.hand.cards) do
        if v.ability and v.ability.forced_selection then
          any_forced = true
          break
        end
      end
      if not any_forced then
        G.hand:unhighlight_all()
        local forced = pseudorandom_element(G.hand.cards, pseudoseed("cerulean_bell"))
        if forced then
          forced.ability.forced_selection = true
          G.hand:add_to_highlighted(forced)
        end
      end
    end
    -- Crimson Heart: disable 1 random Joker every hand
    if G.GAME.blind.prepped and G.jokers and G.jokers.cards[1] then
      local cands = {}
      for i = 1, #G.jokers.cards do
        if not G.jokers.cards[i].debuff or #G.jokers.cards < 2 then
          cands[#cands + 1] = G.jokers.cards[i]
        end
        G.jokers.cards[i]:set_debuff(false)
      end
      local pick = pseudorandom_element(cands, pseudoseed("crimson_heart"))
      if pick then
        pick:set_debuff(true)
        pick:juice_up()
        G.GAME.blind:wiggle()
      end
      G.GAME.blind.prepped = false
    end
  end,

  disable = function(self)
    G.GAME.blind.az_leaf_lifted = true
    for _, v in ipairs(G.playing_cards or {}) do
      if v.ability then v.ability.forced_selection = nil end
      v:set_debuff(false)
    end
    for _, j in ipairs((G.jokers and G.jokers.cards) or {}) do
      j:set_debuff(false)
    end
  end,

  defeat = function(self)
    for _, v in ipairs(G.playing_cards or {}) do
      if v.ability then v.ability.forced_selection = nil end
    end
    for _, j in ipairs((G.jokers and G.jokers.cards) or {}) do
      j:set_debuff(false)
    end
  end,
})

-- Selling a Joker lifts ONLY the Verdant Leaf portion of bl_aze_combo
local orig_sell_card = Card.sell_card
function Card:sell_card(...)
  local was_joker = self.ability and self.ability.set == "Joker"
  local ret = orig_sell_card(self, ...)
  if was_joker and G.GAME and G.GAME.blind and G.GAME.blind.config
      and G.GAME.blind.config.blind and G.GAME.blind.config.blind.key == "bl_aze_combo"
      and not G.GAME.blind.az_leaf_lifted then
    G.GAME.blind.az_leaf_lifted = true
    G.GAME.blind:wiggle()
    for _, c in ipairs(G.playing_cards or {}) do
      G.GAME.blind:debuff_card(c)
    end
  end
  return ret
end

-- Optionally force Combo Finisher on Ante 8
local orig_get_new_boss = get_new_boss
function get_new_boss(...)
  if AZE.cfg.force_combo_boss and G.GAME and G.GAME.round_resets
      and G.GAME.round_resets.ante == (G.GAME.win_ante or 8) then
    return "bl_aze_combo"
  end
  return orig_get_new_boss(...)
end

-- ============================================================================
-- 2. Specialist ShopTilt (within-rarity weighted draws + perishable tilt)
--    + optional first-Buffoon-pack anchor gift
-- ============================================================================
local function weighted_joker_key(preset, rarity_num, key_append)
  local pool, pool_key = get_current_pool("Joker", rarity_num, false, key_append)
  local total = 0
  local items = {}
  for _, k in ipairs(pool) do
    if k ~= "UNAVAILABLE" then
      local w = 1.0
      if preset.soft_ban[k] then
        w = preset.ban_keep_prob
      elseif preset.boost[k] then
        w = preset.boost_mult
      end
      if w > 0 then
        total = total + w
        items[#items + 1] = { key = k, w = w }
      end
    end
  end
  if total <= 0 or #items == 0 then return nil end
  local target = pseudorandom(pseudoseed("aze_tilt_" .. (pool_key or "j"))) * total
  for _, it in ipairs(items) do
    if target < it.w then return it.key end
    target = target - it.w
  end
  return items[#items].key
end

local orig_create_card = create_card
function create_card(_type, area, legendary, _rarity, skip_materialize, soulable, forced_key, key_append)
  local preset = current_preset()
  local is_shop_or_pack = (area == G.shop_jokers) or (area == G.pack_cards)
  local did_tilt = false

  if preset and _type == "Joker" and is_shop_or_pack and not legendary and not forced_key then
    -- Mirror vanilla rarity roll, then do weighted within-rarity sample
    local r = _rarity
    if not r then
      local poll = pseudorandom("rarity" .. G.GAME.round_resets.ante .. (key_append or ""))
      r = (poll > 0.95 and 3) or (poll > 0.7 and 2) or 1
    end
    local picked = weighted_joker_key(preset, r, key_append)
    if picked then
      forced_key = picked
      did_tilt = true
    end
  end

  local card = orig_create_card(_type, area, legendary, _rarity, skip_materialize, soulable, forced_key, key_append)

  -- Apply perishable / eternal sticker tilt on Gold/Orange stakes
  if preset and card and card.config and card.config.center and card.config.center.set == "Joker"
      and is_shop_or_pack and G.GAME.modifiers and G.GAME.modifiers.enable_perishables_in_shop
      and not G.GAME.modifiers.all_eternal then
    local key = card.config.center.key
    local poll = pseudorandom("aze_perish_" .. G.GAME.round_resets.ante .. "_" .. key)
    -- Reset vanilla eternal/perishable roll cleanly before applying tilted roll
    card.ability.eternal = nil
    card.ability.perishable = nil
    card.ability.perish_tally = nil
    if preset.soft_ban[key] then
      -- Soft-banned crutches: 85% perishable, 0% eternal
      if poll > (1.0 - preset.ban_perishable_prob) then
        card:set_perishable(true)
      end
    else
      local p = preset.boost[key] and preset.boost_perishable_prob
        or math.min(0.7, 0.3 * preset.other_perishable_mult)
      if G.GAME.modifiers.enable_eternals_in_shop and poll > 0.7 then
        card:set_eternal(true)
      elseif poll > (0.7 - p) and poll <= 0.7 then
        card:set_perishable(true)
      end
    end
  end

  return card
end

-- Optional first-Buffoon-pack anchor gift (plain, no stickers)
local orig_card_open = Card.open
function Card:open(...)
  local is_buffoon = self.ability and self.ability.set == "Booster"
      and self.config and self.config.center and self.config.center.kind == "Buffoon"
  local ret = orig_card_open(self, ...)
  local preset = current_preset()
  if preset and AZE.cfg.gift_first_pack and is_buffoon and G.GAME and not G.GAME.aze_gifted
      and preset.targets and #preset.targets > 0 then
    G.GAME.aze_gifted = true
    G.E_MANAGER:add_event(Event({
      trigger = "after",
      delay = 0.25,
      func = function()
        if G.pack_cards and G.pack_cards.cards and G.pack_cards.cards[1] then
          local tgt_key = pseudorandom_element(preset.targets, pseudoseed("aze_gift"))
          local old = G.pack_cards.cards[1]
          local gift = orig_create_card("Joker", G.pack_cards, false, nil, true, false, tgt_key, "aze_gift")
          gift.ability.eternal = nil
          gift.ability.perishable = nil
          gift.ability.perish_tally = nil
          gift.ability.rental = nil
          gift:set_edition(nil, true, true)
          gift:set_cost()
          G.pack_cards:remove_card(old)
          old:remove()
          G.pack_cards:emplace(gift)
          gift:juice_up(0.5, 0.5)
        end
        return true
      end,
    }))
  end
  return ret
end

-- ============================================================================
-- 3. Steamodded Config Menu (Mods -> AnteZero Experts & Combo Boss -> Config)
-- ============================================================================
G.FUNCS.aze_cycle_preset = function(args)
  AZE.cfg.preset_idx = args.to_key
  SMODS.save_mod_config(AZE.mod)
end

AZE.mod.config_tab = function()
  local options = {}
  for i, p in ipairs(AZE.presets) do
    options[i] = p.label
  end
  return {
    n = G.UIT.ROOT,
    config = { align = "cm", padding = 0.15, colour = G.C.BLACK, r = 0.1 },
    nodes = {
      {
        n = G.UIT.R,
        config = { align = "cm", padding = 0.08 },
        nodes = {
          create_option_cycle({
            label = "Specialist Mode (ShopTilt)",
            scale = 0.85,
            w = 6.2,
            options = options,
            opt_callback = "aze_cycle_preset",
            current_option = AZE.cfg.preset_idx or 1,
          }),
        },
      },
      {
        n = G.UIT.R,
        config = { align = "cm", padding = 0.08 },
        nodes = {
          create_toggle({
            label = "Gift anchor Joker in 1st Buffoon Pack",
            ref_table = AZE.cfg,
            ref_value = "gift_first_pack",
          }),
        },
      },
      {
        n = G.UIT.R,
        config = { align = "cm", padding = 0.08 },
        nodes = {
          create_toggle({
            label = "Force Ante-8 Combo Finisher Boss",
            ref_table = AZE.cfg,
            ref_value = "force_combo_boss",
          }),
        },
      },
    },
  }
end

sendInfoMessage("AnteZero Experts & Combo Finisher loaded (" .. (#AZE.presets - 1) .. " presets)", "AZExperts")
