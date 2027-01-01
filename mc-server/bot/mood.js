// mood.js — Persistent mood state driven exclusively by factual events.
// Code tracks valence/arousal/energy and expiring mood flags; the LLM interprets them.
// Never emits chat.

'use strict'

const fs = require('fs')
const path = require('path')

const DEFAULT_PERSIST_PATH = path.join(__dirname, 'mood.json')
const HALF_LIFE_MS = 5 * 60 * 1000 // ~5 real minutes
const BASELINE_AROUSAL = 0.25
const SAVE_DEBOUNCE_MS = 1500

const GRIEVING_TTL_MS   = 4 * 60 * 1000 // 4 minutes
const FRUSTRATED_TTL_MS = 3 * 60 * 1000 // 3 minutes

function clamp(v, min, max) {
  return Math.min(Math.max(v, min), max)
}

function round2(v) {
  return Number(v.toFixed(2))
}

function deriveMoodLabel(valence, arousal, energy, activeFlags) {
  if (activeFlags.includes('grieving')) return 'sad'
  if (activeFlags.includes('frustrated')) return valence < -0.3 ? 'angry' : 'irritated'
  if (energy < 0.25 && arousal < 0.5) return 'tired'
  if (valence <= -0.45 && arousal >= 0.55) return 'angry'
  if (valence <= -0.25 && arousal >= 0.4) return 'irritated'
  if (valence <= -0.35 && arousal < 0.4) return 'sad'
  if (valence >= 0.45 && arousal >= 0.6) return 'playful'
  if (valence >= 0.25 && arousal >= 0.45) return 'determined'
  if (valence >= 0.25 && arousal < 0.45) return 'content'
  if (arousal >= 0.5 && valence >= -0.15) return 'focused'
  return 'calm'
}

function createMoodStore(bot, log, persistPath = DEFAULT_PERSIST_PATH) {
  let state = {
    valence: 0,
    arousal: BASELINE_AROUSAL,
    energy: 1,
    flags: {}, // flagName -> expiresAt epoch ms
    lastUpdatedAt: Date.now(),
  }

  let saveTimer = null

  function load() {
    try {
      if (!fs.existsSync(persistPath)) return
      const raw = JSON.parse(fs.readFileSync(persistPath, 'utf8'))
      if (!raw || typeof raw !== 'object') return
      if (Number.isFinite(raw.valence)) state.valence = clamp(raw.valence, -1, 1)
      if (Number.isFinite(raw.arousal)) state.arousal = clamp(raw.arousal, 0, 1)
      if (Number.isFinite(raw.energy)) state.energy = clamp(raw.energy, 0, 1)
      if (raw.flags && typeof raw.flags === 'object') {
        const now = Date.now()
        const kept = {}
        for (const [k, exp] of Object.entries(raw.flags)) {
          if (typeof exp === 'number' && exp > now) kept[k] = exp
        }
        state.flags = kept
      }
      if (Number.isFinite(raw.lastUpdatedAt)) state.lastUpdatedAt = raw.lastUpdatedAt
    } catch (e) {
      log?.warn?.('mood_load_error', { message: e.message })
    }
  }

  function flush() {
    if (saveTimer) {
      clearTimeout(saveTimer)
      saveTimer = null
    }
    try {
      fs.writeFileSync(persistPath, JSON.stringify(state, null, 2))
    } catch (e) {
      log?.warn?.('mood_save_error', { message: e.message })
    }
  }

  function scheduleSave() {
    if (saveTimer) return
    saveTimer = setTimeout(() => {
      saveTimer = null
      flush()
    }, SAVE_DEBOUNCE_MS)
  }

  function applyDecay(now = Date.now()) {
    const dt = Math.max(0, now - state.lastUpdatedAt)
    if (dt > 0) {
      const factor = Math.pow(0.5, dt / HALF_LIFE_MS)
      state.valence *= factor
      state.arousal = BASELINE_AROUSAL + (state.arousal - BASELINE_AROUSAL) * factor
      if (Math.abs(state.valence) < 0.005) state.valence = 0
      state.lastUpdatedAt = now
    }

    for (const [flag, expiresAt] of Object.entries(state.flags)) {
      if (expiresAt <= now) delete state.flags[flag]
    }

    // Mirror current HP / food into energy (0..1)
    const hp = typeof bot?.health === 'number' && Number.isFinite(bot.health) ? bot.health / 20 : null
    const food = typeof bot?.food === 'number' && Number.isFinite(bot.food) ? bot.food / 20 : null
    if (hp != null && food != null) {
      state.energy = clamp((hp * 0.6) + (food * 0.4), 0, 1)
    } else if (hp != null) {
      state.energy = clamp(hp, 0, 1)
    } else if (food != null) {
      state.energy = clamp(food, 0, 1)
    }
  }

  function setFlag(flagName, ttlMs) {
    state.flags[flagName] = Date.now() + ttlMs
  }

  function recordEvent(type, meta = {}) {
    applyDecay()
    const scale = typeof meta.novelty === 'number' ? clamp(meta.novelty, 0.1, 1) : 1

    switch (type) {
      case 'player_damage':
        state.valence = clamp(state.valence - 0.25, -1, 1)
        state.arousal = clamp(state.arousal + 0.30, 0, 1)
        break
      case 'mob_damage':
        state.valence = clamp(state.valence - 0.08, -1, 1)
        state.arousal = clamp(state.arousal + 0.20, 0, 1)
        break
      case 'env_damage':
        state.valence = clamp(state.valence - 0.06, -1, 1)
        state.arousal = clamp(state.arousal + 0.15, 0, 1)
        break
      case 'died':
        state.valence = clamp(state.valence - 0.70, -1, 1)
        state.arousal = clamp(state.arousal - 0.35, 0, 1)
        setFlag('grieving', GRIEVING_TTL_MS)
        break
      case 'lost_gear':
        state.valence = clamp(state.valence - 0.30, -1, 1)
        state.arousal = clamp(state.arousal + 0.15, 0, 1)
        setFlag('frustrated', FRUSTRATED_TTL_MS)
        break
      case 'killed_mob':
        state.valence = clamp(state.valence + (0.12 * scale), -1, 1)
        state.arousal = clamp(state.arousal + (0.08 * scale), 0, 1)
        break
      case 'found_rare_ore':
        state.valence = clamp(state.valence + (0.35 * scale), -1, 1)
        state.arousal = clamp(state.arousal + (0.35 * scale), 0, 1)
        break
      case 'crafted':
      case 'built':
        state.valence = clamp(state.valence + (0.15 * scale), -1, 1)
        state.arousal = clamp(state.arousal + (0.05 * scale), 0, 1)
        break
      case 'player_friendly':
        state.valence = clamp(state.valence + 0.18, -1, 1)
        state.arousal = clamp(state.arousal + 0.05, 0, 1)
        break
      case 'player_insult':
      case 'player_hostile':
        state.valence = clamp(state.valence - 0.22, -1, 1)
        state.arousal = clamp(state.arousal + 0.25, 0, 1)
        break
      case 'ate_food':
        state.valence = clamp(state.valence + 0.08, -1, 1)
        state.arousal = clamp(state.arousal - 0.04, 0, 1)
        break
      case 'low_hp_food':
        state.valence = clamp(state.valence - 0.05, -1, 1)
        break
      case 'idle_tick':
        // Gentle drift already handled by applyDecay
        break
      default:
        break
    }

    log?.debug?.('mood_update', {
      event: type,
      valence: round2(state.valence),
      arousal: round2(state.arousal),
      energy: round2(state.energy),
      flags: Object.keys(state.flags),
    })
    scheduleSave()
  }

  function getSnapshot() {
    applyDecay()
    const flags = Object.keys(state.flags)
    const v = round2(state.valence)
    const a = round2(state.arousal)
    const e = round2(state.energy)
    return {
      valence: v,
      arousal: a,
      energy: e,
      label: deriveMoodLabel(v, a, e, flags),
      flags,
    }
  }

  load()

  return {
    recordEvent,
    getSnapshot,
    deriveMoodLabel,
    flush,
  }
}

module.exports = { createMoodStore, deriveMoodLabel }
