// novelty.js — Persistent novelty / satiation tracker for world events.
// Lets the LLM know when something is brand new vs routine so reactions feel human.

'use strict'

const fs = require('fs')
const path = require('path')

const DEFAULT_PERSIST_PATH = path.join(__dirname, 'novelty.json')
const SAVE_DEBOUNCE_MS = 1500
const MAX_RECENT_EVENTS = 5

function scoreNovelty(key, count) {
  if (key === 'died') {
    if (count <= 1) return { novelty: 1.0, label: 'brand_new' }
    if (count <= 9) return { novelty: 0.7, label: 'exciting' }
    return { novelty: 0.4, label: 'normal' }
  }
  if (count <= 2) return { novelty: 1.0, label: 'brand_new' }
  if (count <= 5) return { novelty: 0.7, label: 'exciting' }
  if (count <= 20) return { novelty: 0.4, label: 'normal' }
  return { novelty: 0.1, label: 'routine' }
}

function createNoveltyStore(log, persistPath = DEFAULT_PERSIST_PATH) {
  let data = {
    counts: {},       // eventKey -> number
    recentEvents: [], // [{ key, count, novelty, label, ts }]
  }
  let saveTimer = null

  function load() {
    try {
      if (!fs.existsSync(persistPath)) return
      const raw = JSON.parse(fs.readFileSync(persistPath, 'utf8'))
      if (!raw || typeof raw !== 'object') return
      if (raw.counts && typeof raw.counts === 'object') data.counts = raw.counts
      if (Array.isArray(raw.recentEvents)) data.recentEvents = raw.recentEvents.slice(-MAX_RECENT_EVENTS)
    } catch (e) {
      log?.warn?.('novelty_load_error', { message: e.message })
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
      log?.warn?.('novelty_save_error', { message: e.message })
    }
  }

  function scheduleSave() {
    if (saveTimer) return
    saveTimer = setTimeout(() => {
      saveTimer = null
      flush()
    }, SAVE_DEBOUNCE_MS)
  }

  function registerEvent(key) {
    const cleanKey = String(key || 'unknown').trim().toLowerCase().slice(0, 80)
    const count = (data.counts[cleanKey] || 0) + 1
    data.counts[cleanKey] = count
    const { novelty, label } = scoreNovelty(cleanKey, count)
    const entry = { key: cleanKey, count, novelty, label, ts: Date.now() }

    data.recentEvents.push(entry)
    if (data.recentEvents.length > MAX_RECENT_EVENTS) {
      data.recentEvents = data.recentEvents.slice(-MAX_RECENT_EVENTS)
    }

    scheduleSave()
    return { count, novelty, label }
  }

  function getSnapshot() {
    return {
      recentEvents: data.recentEvents.map(({ key, count, novelty, label }) => ({
        key, count, novelty, label,
      })),
    }
  }

  load()

  return {
    registerEvent,
    getSnapshot,
    flush,
  }
}

module.exports = { createNoveltyStore, scoreNovelty }
