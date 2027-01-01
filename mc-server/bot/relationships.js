// relationships.js — Persistent per-player relationship memory & notes store.
// Purely factual tallies and LLM-authored short notes. Never decides tone or dialogue.

'use strict'

const fs = require('fs')
const path = require('path')

const DEFAULT_PERSIST_PATH = path.join(__dirname, 'relationships.json')
const SAVE_DEBOUNCE_MS = 1500
const MAX_PLAYER_NOTES = 20
const MAX_GLOBAL_NOTES = 30
const MAX_NOTE_LEN = 120

function clamp(v, min, max) {
  return Math.min(Math.max(v, min), max)
}

function round2(v) {
  return Number(v.toFixed(2))
}

function sanitizeNote(text) {
  if (typeof text !== 'string') return ''
  return text.replace(/[\r\n\t]+/g, ' ').replace(/\s{2,}/g, ' ').trim().slice(0, MAX_NOTE_LEN)
}

function createRelationshipStore(log, persistPath = DEFAULT_PERSIST_PATH) {
  let data = {
    players: {},    // lowerUsername -> record
    globalNotes: [], // [{ ts, text }]
  }
  let saveTimer = null

  function load() {
    try {
      if (!fs.existsSync(persistPath)) return
      const raw = JSON.parse(fs.readFileSync(persistPath, 'utf8'))
      if (!raw || typeof raw !== 'object') return
      if (raw.players && typeof raw.players === 'object') data.players = raw.players
      if (Array.isArray(raw.globalNotes)) data.globalNotes = raw.globalNotes.slice(-MAX_GLOBAL_NOTES)
    } catch (e) {
      log?.warn?.('relationships_load_error', { message: e.message })
    }
  }

  function flush() {
    if (saveTimer) {
      clearTimeout(saveTimer)
      saveTimer = null
    }
    try {
      fs.writeFileSync(persistPath, JSON.stringify(data, null, 2))
    } catch (e) {
      log?.warn?.('relationships_save_error', { message: e.message })
    }
  }

  function scheduleSave() {
    if (saveTimer) return
    saveTimer = setTimeout(() => {
      saveTimer = null
      flush()
    }, SAVE_DEBOUNCE_MS)
  }

  function getOrCreate(username) {
    if (!username || typeof username !== 'string') return null
    const clean = username.trim()
    if (!clean) return null
    const key = clean.toLowerCase()
    const now = Date.now()
    if (!data.players[key]) {
      data.players[key] = {
        username: clean,
        firstMet: now,
        lastSeen: now,
        interactions: 0,
        trust: 0,
        respect: 0.5,
        tags: ['new_player'],
        notes: [],
        lastTone: 'calm',
        attacks: 0,
        insults: 0,
        hostileCount: 0,
        friendlyCount: 0,
        helpedCount: 0,
        ignoredCount: 0,
      }
      scheduleSave()
    }
    return data.players[key]
  }

  function ensureTag(rec, tag) {
    if (!Array.isArray(rec.tags)) rec.tags = []
    if (!rec.tags.includes(tag)) rec.tags.push(tag)
  }

  function removeTag(rec, tag) {
    if (!Array.isArray(rec.tags)) return
    const idx = rec.tags.indexOf(tag)
    if (idx !== -1) rec.tags.splice(idx, 1)
  }

  function appendNote(rec, text) {
    const clean = sanitizeNote(text)
    if (!clean) return
    if (!Array.isArray(rec.notes)) rec.notes = []
    const last = rec.notes[rec.notes.length - 1]
    if (last && last.text === clean) return
    rec.notes.push({ ts: Date.now(), text: clean })
    if (rec.notes.length > MAX_PLAYER_NOTES) {
      rec.notes = rec.notes.slice(-MAX_PLAYER_NOTES)
    }
  }

  function recordGlobalNote(text) {
    const clean = sanitizeNote(text)
    if (!clean) return
    const last = data.globalNotes[data.globalNotes.length - 1]
    if (last && last.text === clean) return
    data.globalNotes.push({ ts: Date.now(), text: clean })
    if (data.globalNotes.length > MAX_GLOBAL_NOTES) {
      data.globalNotes = data.globalNotes.slice(-MAX_GLOBAL_NOTES)
    }
    scheduleSave()
  }

  function updateDerivedTags(rec) {
    if (rec.interactions >= 3) removeTag(rec, 'new_player')
    if ((rec.insults || 0) >= 2) ensureTag(rec, 'toxic')
    if ((rec.hostileCount || 0) >= 2 || (rec.attacks || 0) >= 2) ensureTag(rec, 'griefer')
    if ((rec.friendlyCount || 0) >= 3 || (rec.helpedCount || 0) >= 2) ensureTag(rec, 'helpful')
  }

  function recordInteraction(username, { moodLabel = null, perception = null, remember = null, helped = false, ignored = false } = {}) {
    const rec = getOrCreate(username)
    if (!rec) return null
    rec.lastSeen = Date.now()
    rec.interactions = (rec.interactions || 0) + 1
    if (moodLabel) rec.lastTone = moodLabel

    if (helped) {
      rec.helpedCount = (rec.helpedCount || 0) + 1
      rec.trust = clamp((rec.trust || 0) + 0.08, -1, 1)
      rec.respect = clamp((rec.respect ?? 0.5) + 0.05, 0, 1)
    }
    if (ignored) {
      rec.ignoredCount = (rec.ignoredCount || 0) + 1
    }

    if (perception && typeof perception === 'object') {
      if (perception.insult) {
        rec.insults = (rec.insults || 0) + 1
        rec.trust = clamp((rec.trust || 0) - 0.15, -1, 1)
        rec.respect = clamp((rec.respect ?? 0.5) - 0.08, 0, 1)
      }
      if (perception.hostile) {
        rec.hostileCount = (rec.hostileCount || 0) + 1
        rec.trust = clamp((rec.trust || 0) - 0.2, -1, 1)
        rec.respect = clamp((rec.respect ?? 0.5) - 0.1, 0, 1)
      }
      if (perception.friendly) {
        rec.friendlyCount = (rec.friendlyCount || 0) + 1
        rec.trust = clamp((rec.trust || 0) + 0.12, -1, 1)
        rec.respect = clamp((rec.respect ?? 0.5) + 0.06, 0, 1)
      }
      if (perception.note) {
        appendNote(rec, perception.note)
      }
    }

    if (remember) {
      appendNote(rec, remember)
    }

    updateDerivedTags(rec)
    scheduleSave()
    return rec
  }

  function recordAttack(username, { moodLabel = null } = {}) {
    const rec = getOrCreate(username)
    if (!rec) return null
    rec.lastSeen = Date.now()
    rec.attacks = (rec.attacks || 0) + 1
    rec.hostileCount = (rec.hostileCount || 0) + 1
    rec.trust = clamp((rec.trust || 0) - 0.22, -1, 1)
    rec.respect = clamp((rec.respect ?? 0.5) - 0.1, 0, 1)
    if (moodLabel) rec.lastTone = moodLabel
    updateDerivedTags(rec)
    scheduleSave()
    return rec
  }

  function projectRecord(rec) {
    return {
      username: rec.username,
      trust: round2(rec.trust || 0),
      respect: round2(rec.respect ?? 0.5),
      tags: Array.isArray(rec.tags) ? [...rec.tags] : [],
      lastSeen: rec.lastSeen,
      interactions: rec.interactions || 0,
      lastTone: rec.lastTone || 'calm',
      recentNotes: (rec.notes || []).slice(-5).map(n => n.text),
    }
  }

  function getForLLM(username) {
    if (!username || typeof username !== 'string') return null
    const rec = data.players[username.trim().toLowerCase()]
    if (!rec) return null
    return projectRecord(rec)
  }

  function getAllForLLM(limit = 10) {
    const sorted = Object.values(data.players)
      .sort((a, b) => (b.lastSeen || 0) - (a.lastSeen || 0))
      .slice(0, limit)
    const out = {}
    for (const rec of sorted) {
      out[rec.username] = {
        trust: round2(rec.trust || 0),
        respect: round2(rec.respect ?? 0.5),
        tags: Array.isArray(rec.tags) ? [...rec.tags] : [],
        lastSeen: rec.lastSeen,
        interactions: rec.interactions || 0,
        recentNotes: (rec.notes || []).slice(-3).map(n => n.text),
      }
    }
    return out
  }

  function getGlobalNotes(limit = 5) {
    return data.globalNotes.slice(-limit).map(n => n.text)
  }

  load()

  return {
    getOrCreate,
    recordInteraction,
    recordAttack,
    recordGlobalNote,
    getForLLM,
    getAllForLLM,
    getGlobalNotes,
    flush,
  }
}

module.exports = { createRelationshipStore }
