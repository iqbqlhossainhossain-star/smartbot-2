// engine.js — Strict LLM Output Schema Validator
// All decisions, actions, and chat text come exclusively from the LLM.
// No hardcoded intent rules, insult detectors, survival trees, or canned fallbacks.

'use strict'

const VALID_ACTIONS = [
  'follow', 'stop', 'explore', 'gather_wood', 'craft_planks', 'go_to', 'remember_here',
  'attack_mobs', 'attack_player', 'collect_items', 'craft', 'place_block',
  'mine_block', 'eat_food', 'flee', 'escape', 'build_house_smart', 'none',
]

const VALID_DECISIONS = ['accept', 'reject', 'delay']

const MAX_SAY_LEN = 100
const MAX_REASON_LEN = 200
const MAX_TARGET_LEN = 80

function sanitizePlainText(text, maxLen) {
  const cleaned = String(text)
    .replace(/[\r\n\t]+/g, ' ')
    .replace(/\s{2,}/g, ' ')
    .trim()
  if (!cleaned) return ''
  if (cleaned.length <= maxLen) return cleaned
  return cleaned.slice(0, maxLen).trim()
}

function validateLLMOutput(raw) {
  if (!raw || typeof raw !== 'object' || Array.isArray(raw)) return null

  const decision = typeof raw.decision === 'string' ? raw.decision.trim().toLowerCase() : ''
  const action = typeof raw.action === 'string' ? raw.action.trim().toLowerCase() : ''

  if (!VALID_DECISIONS.includes(decision)) return null
  if (!VALID_ACTIONS.includes(action)) return null

  // `say` must be plain text under 100 chars; empty string is allowed when no reply is needed.
  let rawSay = ''
  if (raw.say === undefined || raw.say === null) {
    rawSay = ''
  } else if (typeof raw.say === 'string') {
    rawSay = raw.say
  } else {
    return null
  }

  const say = sanitizePlainText(rawSay, MAX_SAY_LEN)
  // Reject accidental nested JSON inside `say`
  if (/^\{[\s\S]*\}$/.test(say) && /"(decision|action|say|reason)"/.test(say)) {
    return null
  }

  const reason = typeof raw.reason === 'string'
    ? sanitizePlainText(raw.reason, MAX_REASON_LEN)
    : ''

  let target = undefined
  if (typeof raw.target === 'string') {
    const t = sanitizePlainText(raw.target, MAX_TARGET_LEN)
    if (t && t.toLowerCase() !== 'none' && t.toLowerCase() !== 'null') {
      target = t
    }
  }

  return { decision, reason, action, say, target }
}

module.exports = {
  VALID_ACTIONS,
  VALID_DECISIONS,
  validateLLMOutput,
}
