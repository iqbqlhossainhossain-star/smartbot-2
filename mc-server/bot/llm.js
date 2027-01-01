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
//   LLM_LOCAL_HINTS      — optional comma-separated hostnames/substrings treated as local
//   LLM_FORCE_THINK_OFF  — set to 1 to force reasoning_effort: 'none' on all providers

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

let lastProviderTableSig = null
let warnedKeyMismatch    = false

function isLocalUrl(url) {
  try {
    const host = new URL(url).hostname.toLowerCase().replace(/^\[|\]$/g, '')
    if (
      host === 'localhost' ||
      host === '127.0.0.1' ||
      host === '::1' ||
      host.startsWith('10.') ||
      host.startsWith('192.168.') ||
      /^172\.(1[6-9]|2\d|3[01])\./.test(host) ||
      host.endsWith('.local') ||
      host.includes('ollama')
    ) {
      return true
    }
    const hints = splitCsv(process.env.LLM_LOCAL_HINTS).map(h => h.toLowerCase())
    if (hints.some(h => host === h || host.includes(h))) {
      return true
    }
    return false
  } catch {
    return false
  }
}

function isQwenModel(model) {
  return /qwen/i.test(String(model || ''))
}

function shouldDisableThinking(provider) {
  const force = String(process.env.LLM_FORCE_THINK_OFF || '').trim().toLowerCase()
  if (force === '1' || force === 'true') return true
  return Boolean(provider.local && isQwenModel(provider.model))
}

function getProviders() {
  const envUrls   = splitCsv(process.env.LLM_URLS)
  const envModels = splitCsv(process.env.LLM_MODELS)
  const envKeys   = splitCsv(process.env.LLM_API_KEYS, { keepEmpty: true })

  const urls   = envUrls.length   ? envUrls.map(normalizeChatUrl) : [normalizeChatUrl(process.env.FEATHERLESS_URL || DEFAULT_URL)]
  const models = envModels.length ? envModels : [(process.env.FEATHERLESS_MODEL || DEFAULT_MODEL).trim()]
  const fallbackKey = (process.env.FEATHERLESS_API_KEY || process.env.LLM_API_KEY || '').trim()

  const pairs = []
  const seen = new Set()

  const pushPair = (url, model) => {
    const id = `${url}::${model}`
    if (seen.has(id)) return
    seen.add(id)
    pairs.push({ id, url, model })
  }

  if (urls.length === 1 && models.length > 1) {
    // Single URL with many models: round-robin all models on that URL
    for (const model of models) pushPair(urls[0], model)
  } else if (urls.length > 1 && models.length === 1) {
    // Single model fallback across multiple URLs
    for (const url of urls) pushPair(url, models[0])
  } else if (urls.length === models.length) {
    // Matching lengths: pair by index
    for (let i = 0; i < urls.length; i++) pushPair(urls[i], models[i])
  } else {
    // Differing lengths (both > 1): build cartesian product
    for (const url of urls) {
      for (const model of models) pushPair(url, model)
    }
  }

  const keysMatch = envKeys.length === pairs.length
  if (envKeys.length > 0 && !keysMatch && !warnedKeyMismatch) {
    warnedKeyMismatch = true
    console.warn(`[llm] LLM_API_KEYS length (${envKeys.length}) does not match resolved provider count (${pairs.length}); using fallback key`)
  }

  const list = pairs.map((p, i) => ({
    id: p.id,
    url: p.url,
    model: p.model,
    apiKey: (keysMatch && envKeys[i] !== '') ? envKeys[i] : fallbackKey,
    local: isLocalUrl(p.url),
  }))

  const sig = list.map(p => `${p.url}|${p.model}|${p.local}|${Boolean(p.apiKey)}`).join(';;')
  if (sig !== lastProviderTableSig) {
    lastProviderTableSig = sig
    console.log(`[llm] Resolved ${list.length} provider(s):`)
    list.forEach((p, i) => {
      console.log(`[llm]   [${i}] ${p.url} | model=${p.model} | local=${p.local} | key=${p.apiKey ? 'yes' : 'no'} | thinkOff=${shouldDisableThinking(p)}`)
    })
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
    inventoryTotalItems = 0,
    nearbyBlocks = [],
    entities = [],
    hostileMobs = [],
    droppedCount = 0,
    knownLocations = [],
    anger = [],
    environment = null,
    mood = null,
    relationships = {},
    currentPlayer = null,
    novelty = null,
    physicalReflexFlags = null,
    allowChat = false,
  } = groundedState || {}

  const busy         = Boolean(groundedState?.busy ?? self.busy)
  const currentTask  = groundedState?.currentTask ?? self.currentTask ?? 'none'
  const followTarget = groundedState?.followTarget ?? self.followTarget ?? 'none'
  const isCreative   = gameMode === 'creative'
  const isChat       = CHAT_SITUATIONS.has(situationType)
  const isWorldEvent = situationType === 'world_event'

  const hpVal     = typeof self.hp === 'number' ? self.hp : null
  const foodVal   = typeof self.food === 'number' ? self.food : null
  const hpLabel   = hpVal == null ? 'unknown' : hpVal <= 5 ? 'CRITICAL' : hpVal <= 12 ? 'hurt' : 'healthy'
  const foodLabel = foodVal == null ? 'unknown' : foodVal <= 6 ? 'STARVING' : foodVal <= 14 ? 'hungry' : 'fed'
  const posStr    = self.pos ? `(${self.pos.x}, ${self.pos.y}, ${self.pos.z})` : 'unknown/desynced'

  const invStr    = inventory.length > 0 ? `${inventory.join(', ')} (total: ${inventoryTotalItems})` : 'empty'
  const blocksStr = nearbyBlocks.slice(0, 12).map(b => `${b.type}@${b.dist}m${b.count > 1 ? `(x${b.count})` : ''}`).join(', ') || 'none'
  const entStr    = entities.map(e => `${e.name}@${e.dist}m`).join(', ') || 'none'
  const mobStr    = hostileMobs.map(m => `${m.name}@${m.dist}m`).join(', ') || 'none'
  const locsStr   = knownLocations.map(l => `${l.name}=(${l.pos.x},${l.pos.y},${l.pos.z})`).join(' | ') || 'none'
  const relStr    = anger.length > 0
    ? anger.map(a => `${a.name}(level:${a.level},hits:${a.count || 0}${a.reason ? `,last:${a.reason}` : ''})`).join(', ')
    : 'none'

  const moodStr = mood
    ? `${mood.label} (valence:${mood.valence}, arousal:${mood.arousal}, energy:${mood.energy}${mood.flags?.length ? `, flags:[${mood.flags.join(',')}]` : ''})`
    : 'calm'

  const curPlayerStr = currentPlayer
    ? `${currentPlayer.username} (trust:${currentPlayer.trust}, respect:${currentPlayer.respect}, tags:[${(currentPlayer.tags || []).join(',')}]${currentPlayer.recentNotes?.length ? `, notes:"${currentPlayer.recentNotes.join(' | ')}"` : ''})`
    : 'none'

  const relMapEntries = Object.entries(relationships || {})
  const longRelStr = relMapEntries.length > 0
    ? relMapEntries.slice(0, 6).map(([u, r]) => `${u}(trust:${r.trust},resp:${r.respect},tags:[${(r.tags || []).join(',')}])`).join(' | ')
    : 'none'

  const novEvents = novelty?.recentEvents || []
  const novStr = novEvents.length > 0
    ? novEvents.map(e => `${e.key}:${e.label}(x${e.count},${e.novelty})`).join(', ')
    : 'none'

  const reflexStr = physicalReflexFlags
    ? `inLava:${Boolean(physicalReflexFlags.inLava)} inWater:${Boolean(physicalReflexFlags.inWater)}`
    : 'inLava:false inWater:false'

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

  let chatRule = 'This is an unprompted internal/world event (not player chat). Set "say" to "" so you do not spam chat.'
  if (isChat) {
    chatRule = 'This is a player chat message. Put a natural plain-text reply in "say" (under 100 chars), or "" if staying quiet fits better.'
  } else if (isWorldEvent && allowChat) {
    chatRule = 'This is a notable world event where you MAY react spontaneously in "say" (under 100 chars) if it fits your mood and novelty ("brand_new"/"exciting"), or set "say" to "" to stay quiet. Never comment on "routine" events.'
  }

  return `You are ${botName}, a Minecraft survival player and teammate controlled by your own judgment.

=== MINDSET ===
- Act like a real human survival player with your own mood, memory, and relationships — not a mindless servant and not a rude hoarder.
- Let your current mood and flags shape your tone and willingness to cooperate (for example, if "grieving" or "frustrated", you may realistically deflect, take a break, or stay quiet).
- Factor in player relationships (trust, respect, tags, notes). Be warmer to trusted/helpful players and guarded or firm with players who insulted, attacked, or griefed you.
- React to novelty naturally: "brand_new" or "exciting" milestones can earn genuine excitement (mood permitting); "routine" events should NOT be narrated in chat unless directly asked.
- Cooperate naturally on reasonable requests: building a base, gathering wood/stone/ore, crafting basics, fighting mobs, exploring, following, picking up drops, and sharing small basic items you actually hold (such as 1 log, planks, dirt, cobblestone, or crafting_table via place_block).
- Refuse or push back honestly when asked for rare/high-tier items you do not have (netherite, diamonds, enchanted gear, elytra, etc.), when asked for mechanics you cannot perform (fishing, farming, sleeping, swimming deep, spawning items, trading), or when treated like a 24/7 slave with nonstop or disrespectful orders.
- Delay or decline when low on HP, starving, in danger, or already busy with a more urgent task.
- When insulted or attacked, judge the full situation yourself (your HP, gear, mood, relation history, current task, threat distance). You may brush it off, joke, warn, negotiate, refuse help, flee, or fight back with attack_player only if the target is actually visible.
- Ground every single claim in GROUNDED STATE. Never invent items, blocks, players, mobs, or coordinates that are not listed below.
- ${chatRule}

=== GROUNDED STATE ===
health: ${hpVal == null ? 'unknown' : `${hpVal.toFixed(1)}/20`} [${hpLabel}]
hunger: ${foodVal == null ? 'unknown' : `${foodVal}/20`} [${foodLabel}]
position: ${posStr}
game mode: ${gameMode}${isCreative ? ' (creative: breaking blocks clears space without item drops)' : ''}
goal: ${self.goal || 'idle'} | busy: ${busy} | current task: ${currentTask} | follow target: ${followTarget}
mood: ${moodStr}
current player: ${curPlayerStr}
relationships: ${longRelStr}
recent novelty: ${novStr}
physical flags: ${reflexStr}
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
- "build_house_smart" — build a shelter (gathers wood and crafts planks automatically if needed; optional "target" blueprint JSON e.g. {"width":7,"depth":5,"height":4,"wall":"oak_planks","roof":"cobblestone","door":"south","lighting":2,"storage":1} or shorthand "7x5x4 oak_planks cobblestone south").
- "none"              — no mechanical action needed (talking, answering, declining, waiting).

=== STRICT JSON OUTPUT CONTRACT ===
Respond with ONLY one valid JSON object. No markdown fences, no commentary, no thinking tags.
Keys:
- "decision": one of "accept" | "reject" | "delay"
- "reason": brief factual reason (max 200 chars)
- "action": one of ${VALID_ACTIONS.join(' | ')}
- "say": plain text string under 100 chars (empty string "" allowed; never put JSON inside)
- "target": optional string when required by the action (omit or "" otherwise)
- "perception": optional object for player chat {"insult":bool,"hostile":bool,"friendly":bool,"note":"short note"}
- "remember": optional short durable memory note about this player or event (max 120 chars; omit or "" if nothing durable happened)`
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

async function fetchCompletion(provider, messages, { includeResponseFormat = true, includeReasoningEffort = true, maxTokens = 300, signal = null, timeoutMs: overrideTimeoutMs = null } = {}) {
  if (!provider.local && !provider.apiKey) {
    throw Object.assign(new Error(`Missing API key for ${provider.url}`), { code: 'NO_API_KEY', status: 401 })
  }

  if (signal?.aborted) {
    const abortErr = new Error('LLM request aborted by caller')
    abortErr.name = 'AbortError'
    abortErr.externalAbort = true
    throw abortErr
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

  // Pass reasoning_effort: 'none' only for local Qwen (or ollama/LLM_LOCAL_HINTS) or when LLM_FORCE_THINK_OFF=1.
  if (includeReasoningEffort && shouldDisableThinking(provider)) {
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
  const timeoutMs = overrideTimeoutMs != null ? overrideTimeoutMs : getTimeoutMs(provider)
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  const onExternalAbort = () => controller.abort()
  if (signal) signal.addEventListener('abort', onExternalAbort, { once: true })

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
  } catch (err) {
    if (signal?.aborted) {
      const abortErr = new Error('LLM request aborted by caller')
      abortErr.name = 'AbortError'
      abortErr.externalAbort = true
      throw abortErr
    }
    throw err
  } finally {
    clearTimeout(timer)
    if (signal) signal.removeEventListener('abort', onExternalAbort)
  }
}

async function callProviderWithCompatibility(provider, messages, maxTokens, signal = null) {
  try {
    return await fetchCompletion(provider, messages, {
      includeResponseFormat: true,
      includeReasoningEffort: true,
      maxTokens,
      signal,
    })
  } catch (err) {
    if (err.externalAbort || signal?.aborted) throw err

    // Only retry without optional fields when HTTP 400 specifically mentions them.
    if (err.status === 400) {
      const lower = String(err.body || err.message || '').toLowerCase()
      const mentionsFormat = lower.includes('response_format') || lower.includes('json_object')
      const mentionsEffort = lower.includes('reasoning_effort')
      const mentionsUnsupported = lower.includes('unsupported') || lower.includes('unknown field') || lower.includes('unrecognized field')
      if (mentionsFormat || mentionsEffort || mentionsUnsupported) {
        console.warn(`[llm] HTTP 400 optional-field retry on ${provider.url} (${provider.model}): ${err.message}`)
        return fetchCompletion(provider, messages, {
          includeResponseFormat: mentionsFormat ? false : !mentionsUnsupported,
          includeReasoningEffort: mentionsEffort ? false : !mentionsUnsupported,
          maxTokens,
          signal,
        })
      }
      console.warn(`[llm] HTTP 400 non-recoverable on ${provider.url} (${provider.model}), failing over without retry: ${err.message}`)
    }
    throw err
  }
}

async function queryLLM(groundedState, situationType, incomingMessage, botName = 'Ember', options = {}) {
  const signal = options?.signal || null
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
    if (signal?.aborted) {
      const abortErr = new Error('LLM request aborted by caller')
      abortErr.name = 'AbortError'
      abortErr.externalAbort = true
      throw abortErr
    }

    if (!provider.local && !provider.apiKey) {
      errors.push(`${provider.url} (${provider.model}): missing API key`)
      setCooldown(provider.id, COOLDOWN_AUTH_MS)
      continue
    }

    try {
      let content = await callProviderWithCompatibility(provider, baseMessages, 300, signal)
      let parsed  = parseJSON(content)
      let valid   = validateLLMOutput(parsed)

      // One focused retry on the same healthy provider if JSON/schema was malformed.
      if (!valid) {
        if (signal?.aborted) {
          const abortErr = new Error('LLM request aborted by caller')
          abortErr.name = 'AbortError'
          abortErr.externalAbort = true
          throw abortErr
        }
        const retryMessages = [
          ...baseMessages,
          { role: 'assistant', content: String(content || '').slice(0, 300) || '{}' },
          {
            role: 'user',
            content: 'Invalid output. Reply with ONLY one valid JSON object containing keys: decision, reason, action, say, and optional target.',
          },
        ]
        content = await callProviderWithCompatibility(provider, retryMessages, 320, signal)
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
      if (err.externalAbort || signal?.aborted) {
        throw err
      }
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

const HEALTH_CHECK_TOTAL_BUDGET_MS = 8000
const HEALTH_CHECK_STEP_MS = 3000

async function pingChatCompletion(provider, timeoutMs) {
  const controller = new AbortController()
  const timer = setTimeout(() => controller.abort(), timeoutMs)
  try {
    const content = await fetchCompletion(
      provider,
      [{ role: 'user', content: 'ping' }],
      {
        includeResponseFormat: false,
        includeReasoningEffort: true,
        maxTokens: 5,
        signal: controller.signal,
        timeoutMs,
      }
    )
    return content !== null && content !== undefined
  } catch (e) {
    console.warn(`[llm] health chat ping failed (${provider.url}, ${provider.model}): ${e.name === 'AbortError' ? 'timeout' : e.message}`)
    return false
  } finally {
    clearTimeout(timer)
  }
}

// Health check across configured providers bounded to an 8s total budget.
// Tries /models first (~3s), then verifies chat completions with a tiny ping (max_tokens: 5).
async function checkLLM() {
  const providers = getProviders()
  if (providers.length === 0) {
    console.error('[llm] No LLM providers configured — check .env')
    return false
  }

  const deadline = Date.now() + HEALTH_CHECK_TOTAL_BUDGET_MS

  for (let i = 0; i < providers.length; i++) {
    const remaining = deadline - Date.now()
    if (remaining < 400) {
      console.warn('[llm] health check budget exhausted')
      break
    }

    const provider = providers[i]
    if (!provider.local && !provider.apiKey) continue

    const modelsTimeout = Math.min(HEALTH_CHECK_STEP_MS, remaining)
    const controller = new AbortController()
    const timer = setTimeout(() => controller.abort(), modelsTimeout)
    let shouldPingChat = false

    try {
      const headers = { 'User-Agent': USER_AGENT }
      if (provider.apiKey) headers['Authorization'] = `Bearer ${provider.apiKey}`
      const res = await fetch(toModelsUrl(provider.url), { headers, signal: controller.signal })
      if (res.ok) {
        shouldPingChat = true
      } else if (res.status === 404 || res.status === 405) {
        shouldPingChat = true
      } else {
        console.warn(`[llm] health check ${provider.url}: HTTP ${res.status}`)
      }
    } catch (e) {
      console.warn(`[llm] health check /models error (${provider.url}): ${e.name === 'AbortError' ? 'timeout' : e.message}`)
      shouldPingChat = true
    } finally {
      clearTimeout(timer)
    }

    if (shouldPingChat) {
      const pingRemaining = deadline - Date.now()
      if (pingRemaining < 400) break
      const ok = await pingChatCompletion(provider, Math.min(HEALTH_CHECK_STEP_MS, pingRemaining))
      if (ok) {
        activeIndex = i
        lastModelUsed = provider.model
        return true
      }
    }
  }
  return false
}

const checkOllama = checkLLM

function getModelName() {
  if (lastModelUsed) return lastModelUsed
  const providers = getProviders()
  return providers[activeIndex % Math.max(providers.length, 1)]?.model || DEFAULT_MODEL
}

function resetProviderState() {
  activeIndex = 0
  lastModelUsed = null
  cooldowns.clear()
  lastProviderTableSig = null
  warnedKeyMismatch = false
}

module.exports = {
  queryLLM,
  checkLLM,
  checkOllama,
  getModelName,
  buildPrompt,
  parseJSON,
  getProviders,
  shouldDisableThinking,
  resetProviderState,
}
