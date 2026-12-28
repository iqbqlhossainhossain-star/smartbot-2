// llm.js — OpenAI-compatible LLM client with situational grounded prompts & provider failover
//
// Supported env vars (loaded from .env at project root):
//   FEATHERLESS_URL      — single OpenAI-compatible endpoint (default Featherless AI)
//   FEATHERLESS_API_KEY  — API key (optional for local Ollama / LAN endpoints)
//   FEATHERLESS_MODEL    — model id
//   LLM_URLS             — comma-separated fallback endpoint URLs (overrides FEATHERLESS_URL)
//   LLM_MODELS           — comma-separated fallback model ids (overrides FEATHERLESS_MODEL)
//   LLM_API_KEYS         — optional comma-separated API keys aligned by index with providers
//   LLM_TIMEOUT_MS       — optional per-request timeout in ms

'use strict'

require('./env').loadEnv()
const { validateLLMOutput, VALID_ACTIONS } = require('./engine')

const DEFAULT_URL   = 'https://api.featherless.ai/v1/chat/completions'
const DEFAULT_MODEL = 'meta-llama/Meta-Llama-3.1-8B-Instruct'
const USER_AGENT    = 'embark-ai/1.0 (https://github.com/iqbqlhossainhossain-star/Embark-Ai)'

const COOLDOWN_RATE_LIMIT_MS = 30_000
const COOLDOWN_OVERLOAD_MS   = 20_000
const COOLDOWN_AUTH_MS       = 60_000
const COOLDOWN_NETWORK_MS    = 10_000
const COOLDOWN_MAX_MS        = 120_000

const CHAT_SITUATIONS = new Set(['player_chat'])

// Provider rotation state
let activeIndex   = 0
let lastModelUsed = null
const cooldowns   = new Map() // key -> cooldownUntil timestamp

function splitCsv(val, { keepEmpty = false } = {}) {
  if (!val || typeof val !== 'string') return []
  const parts = val.split(',').map(s => s.trim())
  return keepEmpty ? parts : parts.filter(Boolean)
}

function normalizeChatUrl(rawUrl) {
  const trimmed = String(rawUrl || '').trim().replace(/\/+$/, '')
  if (!trimmed) return DEFAULT_URL
  if (/\/chat\/completions$/i.test(trimmed)) return trimmed
  if (/\/v1$/i.test(trimmed)) return `${trimmed}/chat/completions`
  return `${trimmed}/v1/chat/completions`
}

function toModelsUrl(chatUrl) {
  return chatUrl.replace(/\/chat\/completions$/i, '/models')
}

function isLocalUrl(url) {
  try {
    const host = new URL(url).hostname.toLowerCase().replace(/^\[|\]$/g, '')
    return host === 'localhost' ||
      host === '127.0.0.1' ||
      host === '::1' ||
      host.startsWith('10.') ||
      host.startsWith('192.168.') ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
      host.endsWith('.local')
  } catch {
    return false
  }
}

function isQwenModel(model) {
  return /qwen/i.test(String(model || ''))
}

function getProviders() {
  const envUrls   = splitCsv(process.env.LLM_URLS)
  const envModels = splitCsv(process.env.LLM_MODELS)
  const envKeys   = splitCsv(process.env.LLM_API_KEYS, { keepEmpty: true })

  const urls   = envUrls.length   ? envUrls.map(normalizeChatUrl) : [normalizeChatUrl(process.env.FEATHERLESS_URL || DEFAULT_URL)]
  const models = envModels.length ? envModels : [(process.env.FEATHERLESS_MODEL || DEFAULT_MODEL).trim()]
  const fallbackKey = (process.env.FEATHERLESS_API_KEY || process.env.LLM_API_KEY || '').trim()

  const count = Math.max(urls.length, models.length)
  const list = []
  const seen = new Set()

  for (let i = 0; i < count; i++) {
    const url    = urls[Math.min(i, urls.length - 1)]
    const model  = models[Math.min(i, models.length - 1)]
    const apiKey = (envKeys[i] !== undefined && envKeys[i] !== '') ? envKeys[i] : fallbackKey
    const id     = `${url}::${model}`
    if (seen.has(id)) continue
    seen.add(id)
    list.push({ id, url, model, apiKey, local: isLocalUrl(url) })
  }

  return list
}

function getTimeoutMs(provider) {
  const envMs = parseInt(process.env.LLM_TIMEOUT_MS || '', 10)
  if (Number.isFinite(envMs) && envMs >= 1000) return envMs
  return provider.local ? 25_000 : 15_000
}

function parseRetryAfterMs(headerVal) {
  if (!headerVal) return null
  const secs = Number(headerVal)
  if (Number.isFinite(secs) && secs >= 0) {
    return Math.min(Math.max(Math.round(secs * 1000), 5_000), COOLDOWN_MAX_MS)
  }
  const ts = Date.parse(headerVal)
  if (Number.isFinite(ts)) {
    return Math.min(Math.max(ts - Date.now(), 5_000), COOLDOWN_MAX_MS)
  }
  return null
}

function orderCandidates(providers) {
  if (providers.length === 0) return []
  const now = Date.now()
  const start = activeIndex % providers.length
  const rotated = []
  for (let i = 0; i < providers.length; i++) {
    rotated.push({ provider: providers[(start + i) % providers.length], idx: (start + i) % providers.length })
  }

  const ready = []
  const cooled = []
  for (const item of rotated) {
    const until = cooldowns.get(item.provider.id) || 0
    if (until <= now) ready.push(item)
    else cooled.push({ ...item, until })
  }
  cooled.sort((a, b) => a.until - b.until)
  return [...ready, ...cooled]
}

function setCooldown(providerId, ms) {
  cooldowns.set(providerId, Date.now() + Math.min(Math.max(ms, 1000), COOLDOWN_MAX_MS))
}

function clearCooldown(providerId) {
  cooldowns.delete(providerId)
}

function countInv(inventory, predicate) {
  return (inventory || []).filter(predicate).reduce((sum, entry) => {
    const m = entry.match(/x(\d+)$/)
    return sum + (m ? parseInt(m[1], 10) : 1)
  }, 0)
}

function buildPrompt(groundedState, situationType, incomingMessage, botName = 'Ember') {
  const {
    self = {},
    gameMode = 'survival',
    inventory = [],
    nearbyBlocks = [],
    entities = [],
    hostileMobs = [],
    droppedCount = 0,
    knownLocations = [],
    anger = [],
    environment = null,
  } = groundedState || {}

  const busy         = Boolean(groundedState?.busy ?? self.busy)
  const currentTask  = groundedState?.currentTask ?? self.currentTask ?? 'none'
  const followTarget = groundedState?.followTarget ?? self.followTarget ?? 'none'
  const isCreative   = gameMode === 'creative'
  const isChat       = CHAT_SITUATIONS.has(situationType)

  const hpVal     = typeof self.hp === 'number' ? self.hp : null
  const foodVal   = typeof self.food === 'number' ? self.food : null
  const hpLabel   = hpVal == null ? 'unknown' : hpVal <= 5 ? 'CRITICAL' : hpVal <= 12 ? 'hurt' : 'healthy'
  const foodLabel = foodVal == null ? 'unknown' : foodVal <= 6 ? 'STARVING' : foodVal <= 14 ? 'hungry' : 'fed'
  const posStr    = self.pos ? `(${self.pos.x}, ${self.pos.y}, ${self.pos.z})` : 'unknown/desynced'

  const invStr    = inventory.length > 0 ? inventory.join(', ') : 'empty'
  const blocksStr = nearbyBlocks.slice(0, 10).map(b => `${b.type}@${b.dist}m`).join(', ') || 'none'
  const entStr    = entities.map(e => `${e.name}@${e.dist}m`).join(', ') || 'none'
  const mobStr    = hostileMobs.map(m => `${m.name}@${m.dist}m`).join(', ') || 'none'
  const locsStr   = knownLocations.map(l => `${l.name}=(${l.pos.x},${l.pos.y},${l.pos.z})`).join(' | ') || 'none'
  const relStr    = anger.length > 0
    ? anger.map(a => `${a.name}(level:${a.level},hits:${a.count || 0}${a.reason ? `,last:${a.reason}` : ''})`).join(', ')
    : 'none'

  const hasLogs     = nearbyBlocks.some(b => b.type.endsWith('_log'))
  const logsInInv   = countInv(inventory, i => i.includes('_log'))
  const planksInInv = countInv(inventory, i => i.includes('_planks'))
  const hasFood     = inventory.some(i =>
    /^(cooked_|baked_potato|bread|pumpkin_pie|beef|porkchop|chicken|mutton|rabbit|apple|carrot|melon_slice|sweet_berries|cookie|golden_apple|rotten_flesh|spider_eye|poisonous_potato)x\d+$/.test(i)
  )

  const envStr = environment && environment.valid !== false
    ? [
        `standing_on:${environment.standingOn}`,
        `feet:${environment.feetBlock || '?'}`,
        `hazards:${environment.hazardSummary || 'none'}`,
        `risk:${environment.locomotionRisk ?? '?'}/10${environment.isEnclosed ? ' ENCLOSED' : ''}${environment.cliffNearby ? ` cliff-${environment.cliffDirection}` : ''}`,
        `N:${environment.traversability?.N || '?'} S:${environment.traversability?.S || '?'} E:${environment.traversability?.E || '?'} W:${environment.traversability?.W || '?'}`,
        `escape:${environment.escapeVector?.label || '?'}`,
      ].join(' | ')
    : 'unavailable'

  const envWarnings = []
  if (environment?.feetBlock === 'lava' || environment?.headBlock === 'lava') {
    envWarnings.push('ALERT: currently in lava — escape immediately.')
  } else if ((environment?.locomotionRisk ?? 0) >= 7) {
    envWarnings.push('ALERT: high environmental hazard risk nearby.')
  }
  if (environment?.isEnclosed) {
    envWarnings.push('ALERT: enclosed space detected — consider escape.')
  }

  const chatRule = isChat
    ? 'This is a player chat message. Put a natural plain-text reply in "say" (under 100 chars), or "" if staying quiet fits better.'
    : 'This is an unprompted internal/world event (not player chat). Set "say" to "" so you do not spam chat.'

  return `You are ${botName}, a Minecraft survival player and teammate controlled by your own judgment.

=== MINDSET ===
- Act like a normal survival player, not a mindless servant and not a rude hoarder.
- Cooperate naturally on reasonable requests: building a base, gathering wood/stone/ore, crafting basics, fighting mobs, exploring, following, picking up drops, and sharing small basic items you actually hold (such as 1 log, planks, dirt, cobblestone, or crafting_table via place_block).
- Refuse or push back honestly when asked for rare/high-tier items you do not have (netherite, diamonds, enchanted gear, elytra, etc.), when asked for mechanics you cannot perform (fishing, farming, sleeping, swimming deep, spawning items, trading), or when treated like a 24/7 slave with nonstop or disrespectful orders.
- Delay or decline when low on HP, starving, in danger, or already busy with a more urgent task.
- When insulted or attacked, judge the full situation yourself (your HP, gear, relation history, current task, threat distance). You may brush it off, joke, warn, negotiate, refuse help, flee, or fight back with attack_player only if the target is actually visible.
- Ground every single claim in GROUNDED STATE. Never invent items, blocks, players, mobs, or coordinates that are not listed below.
- ${chatRule}

=== GROUNDED STATE ===
health: ${hpVal == null ? 'unknown' : `${hpVal.toFixed(1)}/20`} [${hpLabel}]
hunger: ${foodVal == null ? 'unknown' : `${foodVal}/20`} [${foodLabel}]
position: ${posStr}
game mode: ${gameMode}${isCreative ? ' (creative: breaking blocks clears space without item drops)' : ''}
goal: ${self.goal || 'idle'} | busy: ${busy} | current task: ${currentTask} | follow target: ${followTarget}
inventory (ONLY these items exist): ${invStr}
nearby blocks: ${blocksStr}
visible entities: ${entStr}
hostile mobs: ${mobStr}
dropped items nearby: ${droppedCount}
known locations: ${locsStr}
relation/hit history: ${relStr}
environment: ${envStr}${envWarnings.length ? '\n' + envWarnings.join('\n') : ''}

=== CURRENT SITUATION ===
type: ${situationType || 'unknown'}
details: ${incomingMessage || '(none)'}

=== ACTIONS (pick EXACTLY ONE) ===
- "follow"            — follow a visible player (optional "target":"username").
- "stop"              — stop current task and stop following.
- "explore"           — walk to explore nearby terrain.
- "gather_wood"       — chop nearest log (logs visible: ${hasLogs ? 'yes' : 'no'}).
- "craft_planks"      — turn logs into planks (logs in inventory: ${logsInInv}).
- "go_to"             — go to a saved location (requires "target" matching known locations).
- "remember_here"     — save current coordinates as a named location.
- "attack_mobs"       — fight nearest hostile mob (hostile mobs visible: ${mobStr !== 'none' ? 'yes' : 'no'}).
- "attack_player"     — attack a specific visible player ("target":"username").
- "collect_items"     — pick up dropped items (items on ground: ${droppedCount}).
- "craft"             — craft an item ("target":"item_name", e.g. wooden_pickaxe, stick, crafting_table; planks in inv: ${planksInInv}).
- "place_block"       — place 1 block from inventory in front of you ("target":"exact_block_name_from_inventory"). Also used to share 1 basic block/item with a player.
- "mine_block"        — mine a block type ("target":"block_name" or "block_name count", max 16).
- "eat_food"          — eat food from inventory (food in inventory: ${hasFood ? 'yes' : 'no'}).
- "flee"              — run away from nearby hostile mobs.
- "escape"            — climb/dig out when trapped, enclosed, underground, or in a hazard.
- "build_house_smart" — build a shelter (gathers wood and crafts planks automatically if needed).
- "none"              — no mechanical action needed (talking, answering, declining, waiting).

=== STRICT JSON OUTPUT CONTRACT ===
Respond with ONLY one valid JSON object. No markdown fences, no commentary, no thinking tags.
Keys:
- "decision": one of "accept" | "reject" | "delay"
- "reason": brief factual reason (max 200 chars)
- "action": one of ${VALID_ACTIONS.join(' | ')}
- "say": plain text string under 100 chars (empty string "" allowed; never put JSON inside)
- "target": optional string when required by the action (omit or "" otherwise)`
}

function stripThinkingAndFences(text) {
  let s = String(text || '')
  s = s.replace(/<think>[\s\S]*?<\/think>/gi, '')
  s = s.replace(/```(?:json)?\s*([\s\S]*?)```/gi, '$1')
  return s.trim()
}

// Balanced-brace extractor that ignores braces inside quoted JSON strings.
function extractFirstJsonObject(text) {
  let start = -1
  let depth = 0
  let inString = false
  let escaped = false

  for (let i = 0; i < text.length; i++) {
    const ch = text[i]
    if (inString) {
      if (escaped) {
        escaped = false
      } else if (ch === '\\') {
        escaped = true
      } else if (ch === '"') {
        inString = false
      }
      continue
    }

    if (ch === '"') {
      inString = true
    } else if (ch === '{') {
      if (depth === 0) start = i
      depth++
    } else if (ch === '}') {
      if (depth > 0) {
        depth--
        if (depth === 0 && start !== -1) {
          return text.slice(start, i + 1)
        }
      }
    }
  }
  return null
}

function parseJSON(text) {
  if (!text || typeof text !== 'string') return null
  const cleaned = stripThinkingAndFences(text)
  if (!cleaned) return null

  try {
    const parsed = JSON.parse(cleaned)
    if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed
  } catch {}

  const candidate = extractFirstJsonObject(cleaned)
  if (candidate) {
    try {
      const parsed = JSON.parse(candidate)
      if (parsed && typeof parsed === 'object' && !Array.isArray(parsed)) return parsed
    } catch {}
  }

  return null
}

async function fetchCompletion(provider, messages, { includeResponseFormat = true, includeReasoningEffort = true, maxTokens = 300 } = {}) {
  if (!provider.local && !provider.apiKey) {
    throw Object.assign(new Error(`Missing API key for ${provider.url}`), { code: 'NO_API_KEY', status: 401 })
  }

  const body = {
    model: provider.model,
    messages,
    stream: false,
    max_tokens: maxTokens,
    temperature: 0.35,
  }

  if (includeResponseFormat) {
    body.response_format = { type: 'json_object' }
  }

  // Only pass reasoning_effort: 'none' for local Qwen models to avoid thinking-mode stalls.
  if (includeReasoningEffort && provider.local && isQwenModel(provider.model)) {
    body.reasoning_effort = 'none'
  }

  const headers = {
    'Content-Type': 'application/json',
    'User-Agent': USER_AGENT,
  }
  if (provider.apiKey) {
    headers['Authorization'] = `Bearer ${provider.apiKey}`
  }

  const controller = new AbortController()
  const timeoutMs = getTimeoutMs(provider)
  const timer = setTimeout(() => controller.abort(), timeoutMs)

  try {
    const res = await fetch(provider.url, {
      method: 'POST',
      headers,
      body: JSON.stringify(body),
      signal: controller.signal,
    })

    if (!res.ok) {
      const errText = await res.text().catch(() => '')
      const retryAfterMs = parseRetryAfterMs(res.headers?.get?.('retry-after'))
      const err = new Error(`HTTP ${res.status} (${provider.model}): ${errText.slice(0, 140)}`)
      err.status = res.status
      err.retryAfterMs = retryAfterMs
      err.body = errText
      throw err
    }

    const data = await res.json()
    return data?.choices?.[0]?.message?.content ?? ''
  } finally {
    clearTimeout(timer)
  }
}

async function callProviderWithCompatibility(provider, messages, maxTokens) {
  try {
    return await fetchCompletion(provider, messages, {
      includeResponseFormat: true,
      includeReasoningEffort: true,
      maxTokens,
    })
  } catch (err) {
    // Some OpenAI-compatible endpoints reject response_format or reasoning_effort with HTTP 400.
    if (err.status === 400) {
      const lower = String(err.body || err.message || '').toLowerCase()
      const dropFormat = lower.includes('response_format') || lower.includes('json_object') || lower.includes('unsupported')
      const dropEffort = lower.includes('reasoning_effort') || lower.includes('reasoning') || lower.includes('unknown')
      if (dropFormat || dropEffort || (provider.local && isQwenModel(provider.model))) {
        return fetchCompletion(provider, messages, {
          includeResponseFormat: false, // safest fallback drops optional format flags
          includeReasoningEffort: false,
          maxTokens,
        })
      }
    }
    throw err
  }
}

async function queryLLM(groundedState, situationType, incomingMessage, botName = 'Ember') {
  const providers = getProviders()
  if (providers.length === 0) {
    throw new Error('No LLM providers configured')
  }

  const systemPrompt = buildPrompt(groundedState, situationType, incomingMessage, botName)
  const userContent  = String(incomingMessage || `Situation: ${situationType}`).slice(0, 500)
  const baseMessages = [
    { role: 'system', content: systemPrompt },
    { role: 'user',   content: userContent },
  ]

  const ordered = orderCandidates(providers)
  const errors = []

  for (const { provider, idx } of ordered) {
    if (!provider.local && !provider.apiKey) {
      errors.push(`${provider.url} (${provider.model}): missing API key`)
      setCooldown(provider.id, COOLDOWN_AUTH_MS)
      continue
    }

    try {
      let content = await callProviderWithCompatibility(provider, baseMessages, 300)
      let parsed  = parseJSON(content)
      let valid   = validateLLMOutput(parsed)

      // One focused retry on the same healthy provider if JSON/schema was malformed.
      if (!valid) {
        const retryMessages = [
          ...baseMessages,
          { role: 'assistant', content: String(content || '').slice(0, 300) || '{}' },
          {
            role: 'user',
            content: 'Invalid output. Reply with ONLY one valid JSON object containing keys: decision, reason, action, say, and optional target.',
          },
        ]
        content = await callProviderWithCompatibility(provider, retryMessages, 320)
        parsed  = parseJSON(content)
        valid   = validateLLMOutput(parsed)
      }

      if (!valid) {
        errors.push(`${provider.model}: invalid JSON/schema after retry`)
        console.warn(`[llm] invalid output from ${provider.url} (${provider.model}):`, String(content || '').slice(0, 180))
        continue
      }

      clearCooldown(provider.id)
      activeIndex = idx
      lastModelUsed = provider.model
      return valid
    } catch (err) {
      const status = err.status || 0
      if (status === 429) {
        setCooldown(provider.id, err.retryAfterMs || COOLDOWN_RATE_LIMIT_MS)
      } else if (status === 502 || status === 503 || status === 504) {
        setCooldown(provider.id, err.retryAfterMs || COOLDOWN_OVERLOAD_MS)
      } else if (status === 401 || status === 403 || status === 404) {
        setCooldown(provider.id, COOLDOWN_AUTH_MS)
      } else {
        setCooldown(provider.id, COOLDOWN_NETWORK_MS)
      }
      errors.push(`${provider.url} (${provider.model}): ${err.name === 'AbortError' ? 'timeout' : err.message}`)
      console.warn(`[llm] failover from ${provider.url} (${provider.model}): ${err.name === 'AbortError' ? 'timeout' : err.message}`)
    }
  }

  throw new Error(`All LLM providers failed (${errors.length}): ${errors[0] || 'unknown error'}`)
}

// Health check across configured providers. Returns true if at least one responds.
// Name kept as `checkOllama` for compatibility with bot.js.
async function checkOllama() {
  const providers = getProviders()
  if (providers.length === 0) {
    console.error('[llm] No LLM providers configured — check .env')
    return false
  }

  for (let i = 0; i < providers.length; i++) {
    const provider = providers[i]
    if (!provider.local && !provider.apiKey) continue

    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), 5000)
    try {
      const headers = { 'User-Agent': USER_AGENT }
      if (provider.apiKey) headers['Authorization'] = `Bearer ${provider.apiKey}`
      const res = await fetch(toModelsUrl(provider.url), { headers, signal: controller.signal })
      if (res.ok) {
        activeIndex = i
        lastModelUsed = provider.model
        return true
      }
      // Some OpenAI-compatible proxies do not expose /models (404/405); keep checking others
      console.warn(`[llm] health check ${provider.url}: HTTP ${res.status}`)
    } catch (e) {
      console.warn(`[llm] health check error (${provider.url}): ${e.name === 'AbortError' ? 'timeout' : e.message}`)
    } finally {
      clearTimeout(timer)
    }
  }
  return false
}

function getModelName() {
  if (lastModelUsed) return lastModelUsed
  const providers = getProviders()
  return providers[activeIndex % Math.max(providers.length, 1)]?.model || DEFAULT_MODEL
}

function resetProviderState() {
  activeIndex = 0
  lastModelUsed = null
  cooldowns.clear()
}

module.exports = {
  queryLLM,
  checkOllama,
  getModelName,
  buildPrompt,
  parseJSON,
  getProviders,
  resetProviderState,
}
