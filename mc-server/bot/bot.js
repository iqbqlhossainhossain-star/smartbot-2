// Load .env from project root before anything else (LLM URLs/models/keys)
require('./env').loadEnv()

const fs   = require('fs')
const path = require('path')

const mineflayer = require('mineflayer')
const { pathfinder, Movements, goals } = require('mineflayer-pathfinder')
const { plugin: pvp } = require('mineflayer-pvp')

const { loadMemory, rememberLocation, rememberEvent, rememberKnowledge, recallLocation } = require('./memory')
const { buildGroundedState, HOSTILE_MOB_NAMES } = require('./state')
const { validateLLMOutput } = require('./engine')
const { queryLLM, checkLLM, checkOllama, getModelName } = require('./llm')
const log = require('./logger')
const { safeDig, safeCraft, safeEquip, safeConsume, safePlaceBlock, safeAttack } = require('./safeMineflayer')
const createEntityLivenessMonitor    = require('./entityLiveness')
const createHealthIntegrityWatchdog  = require('./healthIntegrityWatchdog')
const createFatalDesyncRecovery      = require('./fatalDesyncRecovery')
const createMovementController       = require('./movementController')
const createGoalRegistry             = require('./goalRegistry')
const createRecoveryEngine           = require('./recoveryEngine')
const createEnvironmentPerception    = require('./environmentPerception')
const createLocomotionRecovery       = require('./locomotionRecovery')
const createDamagePipeline           = require('./damagePipeline')
const createTasks                    = require('./tasks')
const createPositionGuard            = require('./positionGuard')
const { createMoodStore }            = require('./mood')
const { createRelationshipStore }    = require('./relationships')
const { createNoveltyStore }         = require('./novelty')

// ── Configuration via env ─────────────────────────────────────────────────────
const BOT_NAME    = process.env.BOT_NAME    || 'goodkid'
const SERVER_HOST = process.env.SERVER_HOST || 'thevoid.joinmc.world'
const SERVER_PORT = parseInt(process.env.SERVER_PORT || '26242', 10)
const MC_VERSION  = process.env.MC_VERSION  || '1.20.1'
const MC_AUTH     = process.env.MC_AUTH     || 'offline'

const bot = mineflayer.createBot({
  host:     SERVER_HOST,
  port:     SERVER_PORT,
  username: BOT_NAME,
  version:  MC_VERSION,
  auth:     MC_AUTH,
})

bot.loadPlugin(pathfinder)
bot.loadPlugin(pvp)

const liveness = createEntityLivenessMonitor(bot, log)
const movement = createMovementController(bot, goals, makeMovements, log)

// ── Internal State ─────────────────────────────────────────────────────────────
const state = {
  energy: 100,
  hunger: 100,
  goal: 'idle',
  idleTicks: 0,
  followTarget: null,          // username being followed (specific, not "nearest")
  lastActivityAt: Date.now(),  // for global activity watchdog
}

const memory = loadMemory()
const anger  = new Map()  // factual relation/hit history: username → { level, count, lastAt, reason }
let taskBusy = false
let currentPlayerAttackTarget = null

// ─────────────────────────────────────────────────────────────────────────────
// TASK OWNERSHIP — token-discipline lifecycle
// ─────────────────────────────────────────────────────────────────────────────

let currentTaskToken   = null
let currentTaskContext = null   // { token, goalName, startedAt, silent, watchdog }

const { setGoal } = createGoalRegistry(
  state,
  () => ({ taskBusy, currentTaskToken }),
  log
)

const isOwner = (token) => currentTaskToken === token

// ─────────────────────────────────────────────────────────────────────────────
// VECTOR SAFETY LAYER
// ─────────────────────────────────────────────────────────────────────────────

const VEC_EPSILON = 1e-6

const isFiniteNum = (n) => typeof n === 'number' && Number.isFinite(n)

function isValidVec(v) {
  return v != null && isFiniteNum(v.x) && isFiniteNum(v.y) && isFiniteNum(v.z)
}

function safeFloor(v) {
  if (!isValidVec(v)) return null
  return { x: Math.floor(v.x), y: Math.floor(v.y), z: Math.floor(v.z) }
}

function safeNormalize2D(dx, dz) {
  if (!isFiniteNum(dx) || !isFiniteNum(dz)) {
    const a = Math.random() * Math.PI * 2
    return { dx: Math.sin(a), dz: Math.cos(a), fallback: 'invalid_input' }
  }
  const len = Math.sqrt(dx * dx + dz * dz)
  if (len < VEC_EPSILON) {
    const a = Math.random() * Math.PI * 2
    return { dx: Math.sin(a), dz: Math.cos(a), fallback: 'zero_length' }
  }
  return { dx: dx / len, dz: dz / len, fallback: null }
}

async function awaitValidPosition(timeoutMs = 2000) {
  const start = Date.now()
  if (isValidVec(bot.entity?.position)) return bot.entity.position
  while (Date.now() - start < timeoutMs) {
    await new Promise(r => setTimeout(r, 80))
    if (isValidVec(bot.entity?.position)) return bot.entity.position
  }
  throw new Error(`bot position invalid for ${timeoutMs}ms (post-teleport / pre-spawn race)`)
}

// ── Utility: rate-limited chat queue (used ONLY for LLM replies) ─────────────
const chatQueue = []
let   chatBusy  = false

function safeChat(msg) {
  if (typeof msg !== 'string') return
  const str = msg.replace(/[\r\n\t]+/g, ' ').trim().slice(0, 100)
  if (!str) return
  if (chatQueue.length >= 5) {
    console.log(`[${BOT_NAME}] [chat-dropped] ${str}`)
    return
  }
  if (chatQueue.length > 0 && chatQueue[chatQueue.length - 1] === str) return  // dedup
  chatQueue.push(str)
  pumpChat()
}

function pumpChat() {
  if (chatBusy || chatQueue.length === 0) return
  chatBusy = true
  const msg = chatQueue.shift()
  try { bot.chat(msg) } catch (e) { console.error('[chat error]', e.message) }
  setTimeout(() => { chatBusy = false; pumpChat() }, 1500)  // 1 msg per 1.5s
}

// ── Serialized LLM Queue (withLLMLock) ────────────────────────────────────────
const LLM_PRIORITY = Object.freeze({
  BACKGROUND:    0,
  AUTONOMOUS:    1,
  LOW_HUNGER:    1,
  CHAT:          2,
  URGENT:        3,
  THREAT:        3,
  LOW_HEALTH:    3,
  SILENT_DAMAGE: 3,
  CRITICAL:      4,
  DAMAGE:        4,
  DANGER:        4,
})
const MAX_LLM_QUEUE       = 6
const LLM_LOCK_TIMEOUT_MS = 45_000

const llmQueue = []
let llmRunning = false

// Degraded-mode state (when all LLM providers fail consecutively)
const LLM_DEGRADED_THRESHOLD   = 3
const LLM_DEGRADED_LOG_MS      = 30_000
const LLM_DEGRADED_PROBE_MS    = 60_000
let llmConsecutiveFailures     = 0
let llmDegradedMode            = false
let lastDegradedLogAt          = 0
let lastLLMAction              = null

function recordLLMSuccess(action) {
  if (llmDegradedMode) {
    log.info('llm_degraded_exit', { previousFailures: llmConsecutiveFailures, model: getModelName() })
    llmDegradedMode = false
  }
  llmConsecutiveFailures = 0
  if (action && action !== 'none') lastLLMAction = action
}

function recordLLMFailure(situation, message) {
  llmConsecutiveFailures++
  const now = Date.now()
  if (!llmDegradedMode) {
    log.error('llm_error', { situation, message, consecutiveFailures: llmConsecutiveFailures })
    if (llmConsecutiveFailures >= LLM_DEGRADED_THRESHOLD) {
      llmDegradedMode = true
      lastDegradedLogAt = now
      log.warn('llm_degraded_enter', { consecutiveFailures: llmConsecutiveFailures, reason: message })
    }
  } else if (now - lastDegradedLogAt >= LLM_DEGRADED_LOG_MS) {
    lastDegradedLogAt = now
    log.warn('llm_degraded_still_failing', { situation, message, consecutiveFailures: llmConsecutiveFailures })
  }
}

function withLLMLock(fn, { priority = LLM_PRIORITY.BACKGROUND, situation = 'unknown', dedupeKey = null } = {}) {
  return new Promise((resolve, reject) => {
    // Deduplicate pending background/world jobs with the same key so they never pile up
    if (dedupeKey) {
      const existingIdx = llmQueue.findIndex(j => j.dedupeKey === dedupeKey)
      if (existingIdx !== -1) {
        const prev = llmQueue.splice(existingIdx, 1)[0]
        prev.resolve({ skipped: 'deduped', situation: prev.situation })
      }
    }

    if (llmQueue.length >= MAX_LLM_QUEUE) {
      // Find lowest-priority queued item (from tail) to evict if incoming matters more or equal
      let lowestIdx = -1
      let lowestPri = Infinity
      for (let i = llmQueue.length - 1; i >= 0; i--) {
        if (llmQueue[i].priority < lowestPri) {
          lowestPri = llmQueue[i].priority
          lowestIdx = i
        }
      }
      if (lowestIdx === -1 || priority < lowestPri) {
        log.debug('llm_queue_dropped_incoming', { situation, priority, queueLen: llmQueue.length })
        resolve({ skipped: 'queue_full', situation })
        return
      }
      const dropped = llmQueue.splice(lowestIdx, 1)[0]
      log.debug('llm_queue_evicted', { dropped: dropped.situation, for: situation })
      dropped.resolve({ skipped: 'evicted', situation: dropped.situation })
    }

    const job = { fn, priority, situation, dedupeKey, resolve, reject }
    // Insert sorted by descending priority, preserving FIFO within the same priority
    let insertIdx = llmQueue.length
    for (let i = 0; i < llmQueue.length; i++) {
      if (llmQueue[i].priority < priority) {
        insertIdx = i
        break
      }
    }
    llmQueue.splice(insertIdx, 0, job)
    pumpLLMQueue()
  })
}

async function pumpLLMQueue() {
  if (llmRunning || llmQueue.length === 0) return
  llmRunning = true
  const job = llmQueue.shift()
  const controller = new AbortController()
  let timedOut = false

  const timeoutTimer = setTimeout(() => {
    timedOut = true
    controller.abort()
  }, LLM_LOCK_TIMEOUT_MS)

  try {
    // Wait for the aborted job to actually unwind before releasing the lock,
    // guaranteeing no two LLM jobs are ever in flight simultaneously.
    const result = await Promise.resolve().then(() => job.fn(controller.signal))
    if (timedOut) {
      job.reject(new Error(`LLM lock timeout after ${LLM_LOCK_TIMEOUT_MS}ms (${job.situation})`))
    } else {
      job.resolve(result)
    }
  } catch (err) {
    if (timedOut) {
      job.reject(new Error(`LLM lock timeout after ${LLM_LOCK_TIMEOUT_MS}ms (${job.situation})`))
    } else {
      job.reject(err)
    }
  } finally {
    clearTimeout(timeoutTimer)
    llmRunning = false
    if (llmQueue.length > 0) setImmediate(pumpLLMQueue)
  }
}

const moodStore         = createMoodStore(bot, log)
const relationshipStore = createRelationshipStore(log)
const noveltyStore      = createNoveltyStore(log)

function getCurrentGroundedState(currentPlayerName = null, allowChat = false) {
  return buildGroundedState(bot, state, memory, anger, envPerception, {
    taskBusy,
    currentTask: currentTaskContext?.goalName || null,
    moodStore,
    relationshipStore,
    noveltyStore,
    currentPlayerName,
    allowChat,
  })
}

// ── Spontaneous World Events (B3 + B4) ────────────────────────────────────────
const WORLD_EVENT_COOLDOWN_MS = 20_000
let lastWorldEventAt = 0

function emitWorldEvent(eventKey, details, { moodEvent = null, moodMeta = {}, priority = LLM_PRIORITY.BACKGROUND, skipLLM = false } = {}) {
  const nov = noveltyStore.registerEvent(eventKey)
  if (moodEvent) {
    moodStore.recordEvent(moodEvent, { ...moodMeta, novelty: nov.novelty })
  }
  const mood = moodStore.getSnapshot()

  if (skipLLM) return

  const strongMood = Math.abs(mood.valence) >= 0.65 || mood.arousal >= 0.75
  // Never send world_event for routine events (novelty <= 0.4) unless mood is strongly elevated/negative.
  if (nov.novelty <= 0.4 && !strongMood) return

  const now = Date.now()
  if (now - lastWorldEventAt < WORLD_EVENT_COOLDOWN_MS) return
  lastWorldEventAt = now

  const allowChat = nov.novelty >= 0.7 || strongMood
  requestLLMDecision({
    situation: 'world_event',
    message: `${details} [event=${eventKey}, novelty=${nov.label} (${nov.novelty}), count=${nov.count}]`,
    allowChat,
    priority: nov.novelty >= 0.7 ? LLM_PRIORITY.AUTONOMOUS : priority,
    dedupeKey: `world_event:${eventKey}`,
    allowPreempt: false,
  }).catch(err => log.error('world_event_llm_error', { eventKey, message: err.message }))
}

// ── Boot ───────────────────────────────────────────────────────────────────────
bot.once('spawn', async () => {
  log.info('spawned', {
    host: SERVER_HOST,
    port: SERVER_PORT,
    version: MC_VERSION,
    pos: safeFloor(bot.entity?.position),
    ...(RECOVERY_CHAIN_ID && { chainId: RECOVERY_CHAIN_ID }),
  })
  if (RECOVERY_CHAIN_ID) {
    log.info('recovery_chain_active', { chainId: RECOVERY_CHAIN_ID })
  }

  recoveryEngine = createRecoveryEngine({
    bot, movement, state, log,
    getTaskContext: () => ({ taskBusy, currentTaskToken }),
    cancelTask:     cancelCurrentTask,
    replaceTask,
    runTask,
    taskBlindSurvival: tasks.taskBlindSurvival,
    taskEscape:        tasks.taskEscape,
    taskExplore:       tasks.taskExplore,
    writeExitReason,
  })

  envPerception      = createEnvironmentPerception(bot, log)
  locomotionRecovery = createLocomotionRecovery(bot, log)

  damagePipeline = createDamagePipeline({
    bot, log, liveness,
    getEnvPerception: () => envPerception,
    getLastEnvScan:   () => lastEnvScan,
    getLastLLMAction: () => lastLLMAction,
    safeFloor, isValidVec,
    HAZARD_BLOCKS, HOSTILE_MOB_NAMES, BOT_NAME,
    onDamageIncident: handleDamageIncident,
  })

  const llmHealthy = await checkLLM()
  log.info('llm_check', { model: getModelName(), connected: llmHealthy })
  console.log(`[${BOT_NAME}] LLM startup check: ${llmHealthy ? 'ok' : 'unreachable (will still retry on demand)'} (${getModelName()})`)

  if (isValidVec(bot.entity?.position)) {
    rememberLocation(memory, 'spawn', bot.entity.position)
  }
  rememberEvent(memory, 'spawned', { model: getModelName() })

  startStateLoop()
  startAgentLoop()
  startThreatLoop()
  startAngerDecay()
  startActivityWatchdog()
  startReconciliationWatchdog()
  startFreezeForensics()
  startHealthBeacon()
  startPerceptionLoop()
  createFatalDesyncRecovery(bot, liveness, log, (ctx) => recoveryEngine.report('DESYNC', ctx))
  createPositionGuard(bot, liveness, log, recoveryEngine)

  // Periodically probe LLM providers when in degraded mode so recovery happens automatically.
  setInterval(async () => {
    if (!llmDegradedMode || llmRunning) return
    try {
      const ok = await checkLLM()
      if (ok) recordLLMSuccess(null)
    } catch {}
  }, LLM_DEGRADED_PROBE_MS)

  const integrityStart = Date.now()
  const integrityCheck = setInterval(() => {
    if (liveness.getState() === 'LIVE_VALID') {
      clearInterval(integrityCheck)
      log.info('spawn_integrity_ok', {
        checkMs: Date.now() - integrityStart,
        ...(RECOVERY_CHAIN_ID && { chainId: RECOVERY_CHAIN_ID }),
      })
    } else if (Date.now() - integrityStart > 30_000) {
      clearInterval(integrityCheck)
      log.warn('spawn_integrity_fail', {
        livenessState: liveness.getState(),
        checkMs: 30_000,
        ...(RECOVERY_CHAIN_ID && { chainId: RECOVERY_CHAIN_ID }),
      })
    }
  }, 1_000)
})

// ── Reconciliation Watchdog ──────────────────────────────────────────────────
let recoveryAttempts   = 0
let recoveryEngine     = null
let envPerception      = null
let locomotionRecovery = null
let damagePipeline     = null

let lastEnvScan = null
const PERCEPTION_INTERVAL_MS = 3000

function startReconciliationWatchdog() {
  setInterval(() => {
    const findings = []

    if (state.goal === 'following' && state.followTarget) {
      if (!movement.isActive()) {
        findings.push('following_no_path')
        const target = getPlayer(state.followTarget)
        if (target) {
          if (!movement.follow(target.entity, 2, movement.PRIORITY.LOW, 'reconcile')) {
            log.error('reconcile_follow_blocked', { blockedBy: movement.getOwner()?.source })
          } else {
            recoveryAttempts++
          }
        }
      }
    }

    if (taskBusy && !currentTaskContext) {
      findings.push('orphaned_taskBusy')
      taskBusy = false
      setGoal(state.followTarget ? 'following' : 'idle', { source: 'reconciliation', reason: 'orphan_reset' })
      recoveryAttempts++
    }

    if (findings.length > 0) {
      log.warn('reconcile_corrected', { findings, recoveryAttempts })
    }
  }, 5000)
}

// ─────────────────────────────────────────────────────────────────────────────
// FREEZE FORENSICS
// ─────────────────────────────────────────────────────────────────────────────

const FREEZE_SNAPSHOT_TASK_AGE_MS    = 30000
const FREEZE_SNAPSHOT_POS_INVALID_MS = 3000

function classifyFreeze(s) {
  if (s.livenessState === 'LIVE_FATAL' || s.livenessState === 'LIVE_RECOVERING') return 'entity_desync'
  if (s.taskBusy && !s.currentTaskGoal) return 'runtime_corruption'
  if (s.activeGotoCount > 0 && s.oldestGotoAgeMs > 15000 && !s.isMoving) return 'movement_deadlock'
  if (s.activeGotoCount > 0 && s.oldestGotoAgeMs > 15000) return 'async_timeout'
  if (s.posInvalidMs > 3000) return 'validator_dead_end'
  if (s.taskBusy && s.taskAgeMs > FREEZE_SNAPSHOT_TASK_AGE_MS) return 'planner_stall'
  return 'unknown'
}

let lastFreezeSnapshotAt = 0
const FREEZE_SNAPSHOT_INTERVAL_MS = 5000

function buildFreezeSnapshot(reason) {
  const now = Date.now()
  const ctx = currentTaskContext
  const livePos = bot.entity?.position
  const oldestGoto = activeGotos.size > 0
    ? Math.min(...[...activeGotos.values()].map(g => g.startedAt))
    : null

  const snapshot = {
    reason,
    currentTaskGoal:  ctx?.goalName || null,
    taskAgeMs:        ctx ? now - ctx.startedAt : null,
    taskTokenStr:     ctx?.token ? String(ctx.token).slice(0, 80) : null,
    taskBusy,
    watchdogActive:   !!ctx?.watchdog,
    goal:             state.goal,
    followTarget:     state.followTarget,
    damageState:         damagePipeline?.getDamageState() ?? 'safe',
    damageWindowSize:    damagePipeline?.getDamageWindowSize() ?? 0,
    msSinceLastReaction: damagePipeline ? now - damagePipeline.getLastReactionAt() : null,
    pathActive:       !!bot.pathfinder?.goal,
    isMoving:         !!bot.pathfinder?.isMoving?.(),
    activeGotoCount:  activeGotos.size,
    oldestGotoAgeMs:  oldestGoto ? now - oldestGoto : null,
    livePosValid:     isValidVec(livePos),
    livePosRaw:       livePos ? { x: livePos.x, y: livePos.y, z: livePos.z } : null,
    cachedPos:        liveness.getCachedPos(),
    posInvalidMs:     liveness.getInvalidMs() || null,
    livenessState:    liveness.getState(),
    onGround:         !!bot.entity?.onGround,
    inWater:          !!bot.entity?.isInWater,
    inLava:           !!bot.entity?.isInLava,
    velocity:         isValidVec(bot.entity?.velocity)
      ? { x: bot.entity.velocity.x, y: bot.entity.velocity.y, z: bot.entity.velocity.z }
      : null,
    dimension:        bot.game?.dimension || null,
    hp:               bot.health,
    food:             bot.food,
    recoveryState:    recoveryEngine?.getState() || null,
    movementOwner:    movement.getOwner(),
    envRisk:          lastEnvScan?.locomotionRisk ?? null,
    envStuckClass:    lastEnvScan?.stuckClass     ?? null,
    envHazards:       lastEnvScan?.hazardSummary  ?? null,
    envIsEnclosed:    lastEnvScan?.isEnclosed     ?? null,
    llmQueueLen:      llmQueue.length,
    llmRunning,
    cid: ctx?.correlationId || null,
  }
  snapshot.freezeClass = classifyFreeze(snapshot)
  return snapshot
}

function startFreezeForensics() {
  setInterval(() => {
    const now = Date.now()
    const ctx = currentTaskContext

    const taskTooOld = ctx && (now - ctx.startedAt) > FREEZE_SNAPSHOT_TASK_AGE_MS
    const posInvalidMs = liveness.getInvalidMs()
    const posInvalidLong = posInvalidMs > FREEZE_SNAPSHOT_POS_INVALID_MS

    if ((taskTooOld || posInvalidLong) && (now - lastFreezeSnapshotAt) > FREEZE_SNAPSHOT_INTERVAL_MS) {
      const reason = taskTooOld && posInvalidLong ? 'task_old_and_pos_invalid'
                   : taskTooOld                   ? 'task_old'
                                                  : 'pos_invalid_long'
      log.warn('freeze_snapshot', buildFreezeSnapshot(reason))
      lastFreezeSnapshotAt = now
    }
  }, 1000)
}

// ── Environmental Hazards ────────────────────────────────────────────────────
const HAZARD_BLOCKS = new Set([
  'cactus', 'fire', 'soul_fire', 'lava', 'magma_block',
  'sweet_berry_bush', 'wither_rose', 'powder_snow',
  'campfire', 'soul_campfire',
])

// ── Factual Relation / Hit History (passed to LLM, never forces attacks) ─────
const RELATION_DECAY_PER_S = 0.05

function recordRelationEvent(username, amount, reason) {
  if (!username) return
  const rec = anger.get(username) || { level: 0, count: 0, lastAt: 0, reason: '' }
  rec.level  = Math.min(20, rec.level + amount)
  rec.count += 1
  rec.lastAt = Date.now()
  rec.reason = reason
  anger.set(username, rec)
  log.info('relation_recorded', { username, level: Number(rec.level.toFixed(1)), count: rec.count, reason })
}

function startAngerDecay() {
  setInterval(() => {
    for (const [name, rec] of anger.entries()) {
      rec.level = Math.max(0, rec.level - RELATION_DECAY_PER_S)
      if (rec.level <= 0.1) anger.delete(name)
    }
  }, 1000)
}

// ─────────────────────────────────────────────────────────────────────────────
// LIFE EVENTS
// ─────────────────────────────────────────────────────────────────────────────

bot.on('death', () => {
  log.warn('died', { lastGoal: state.goal })
  const hadGear = (bot.inventory?.items?.() || []).some(i =>
    i.count >= 64 || /(sword|pickaxe|axe|helmet|chestplate|leggings|boots)/.test(i.name || '')
  )
  cancelCurrentTask()
  state.followTarget = null
  if (hadGear) moodStore.recordEvent('lost_gear')
  emitWorldEvent('died', `You died (previous goal: ${state.goal}).`, { moodEvent: 'died' })
})

bot.on('respawn', () => {
  log.info('respawned', { pos: safeFloor(bot.entity?.position) })
  damagePipeline?.flushDamageState()
  emitWorldEvent('respawned', 'You respawned.', { moodEvent: null })
})

bot.on('forcedMove', () => {
  log.info('teleported', {
    newPos: safeFloor(bot.entity?.position),
    valid: isValidVec(bot.entity?.position),
  })
  damagePipeline?.flushDamageState()
  cancelCurrentTask()
})

// ─────────────────────────────────────────────────────────────────────────────
// Task Runner — token-discipline lifecycle
// ─────────────────────────────────────────────────────────────────────────────

function cancelCurrentTask() {
  const oldCtx = currentTaskContext
  currentTaskToken          = null
  currentTaskContext        = null
  currentPlayerAttackTarget = null
  if (oldCtx?.watchdog) clearTimeout(oldCtx.watchdog)
  if (oldCtx && state.goal === oldCtx.goalName) setGoal('idle', { source: 'cancel_task', token: oldCtx.token })
  movement.forceStop('cancel')
  try { bot.pvp.stop() } catch {}
  bot.clearControlStates()
  taskBusy = false
}

function replaceTask(goalName, fn, opts) {
  cancelCurrentTask()
  return runTask(goalName, fn, opts)
}

function interruptFollow() {
  if (!state.followTarget) return
  movement.stop('follow')
  state.followTarget = null
  if (state.goal === 'following') {
    setGoal('idle', { source: 'interrupt_follow', reason: 'new_task' })
  }
  log.info('follow_interrupted_by_task')
}

const taskFailureCounts = new Map()
const EXPLORE_FAIL_THRESHOLD = 3

function runTask(goalName, fn, { silent = false } = {}) {
  if (taskBusy) return false

  const myToken = Symbol(goalName)
  const myCtx = {
    token: myToken,
    goalName,
    startedAt: Date.now(),
    silent,
    watchdog: null,
    correlationId: ++correlationCounter,
  }

  taskBusy             = true
  setGoal(goalName, { source: 'task_start', token: myToken })
  state.idleTicks      = 0
  state.lastActivityAt = Date.now()
  currentTaskToken     = myToken
  currentTaskContext   = myCtx

  log.info('task_start', { goal: goalName, silent, cid: myCtx.correlationId })

  myCtx.watchdog = setTimeout(() => {
    if (!isOwner(myToken)) return
    log.warn('task_watchdog_kill', { goal: goalName, durationMs: Date.now() - myCtx.startedAt, cid: myCtx.correlationId })
    recoveryEngine.report('TASK_HUNG', { source: 'watchdog', goalName, cid: myCtx.correlationId })
  }, 90000)

  Promise.resolve().then(fn).then(() => {
    if (!isOwner(myToken)) {
      log.debug('task_complete_stale', { goal: goalName })
      return
    }
    log.info('task_complete', { goal: goalName, durationMs: Date.now() - myCtx.startedAt, cid: myCtx.correlationId })
    taskFailureCounts.set(goalName, 0)
    recoveryEngine.reset('TASK')
  }).catch(err => {
    if (!isOwner(myToken)) {
      log.debug('task_error_stale', { goal: goalName, message: err.message })
      return
    }
    log.error('task_error', { goal: goalName, message: err.message, durationMs: Date.now() - myCtx.startedAt, cid: myCtx.correlationId })

    movement.forceStop('task_error')
    try { bot.pvp.stop() } catch {}
    bot.clearControlStates()

    const isTimeout = /timeout|Took to long|stopped before/i.test(err.message || '')
    if (isTimeout) {
      const n = (taskFailureCounts.get(goalName) || 0) + 1
      taskFailureCounts.set(goalName, n)
      if (['exploring', 'mining', 'gathering'].includes(goalName) && n >= EXPLORE_FAIL_THRESHOLD) {
        log.warn('stuck_detected_scheduling_escape', { goal: goalName, consecutive: n })
        taskFailureCounts.set(goalName, 0)
        recoveryEngine.report('MOVEMENT_TIMEOUT_STREAK', { source: 'timeout_streak', goalName, consecutive: n, cid: myCtx.correlationId })
      }
    } else {
      taskFailureCounts.set(goalName, 0)
    }
  }).finally(() => {
    if (!isOwner(myToken)) {
      log.debug('task_finally_stale', { goal: goalName })
      return
    }
    if (myCtx.watchdog) { clearTimeout(myCtx.watchdog); myCtx.watchdog = null }
    currentTaskToken          = null
    currentTaskContext        = null
    currentPlayerAttackTarget = null
    taskBusy                  = false
    state.lastActivityAt      = Date.now()
    bot.clearControlStates()
    if (state.goal === goalName) setGoal('idle', { source: 'task_complete', token: myToken })
  })

  return true
}

// ── Helpers ───────────────────────────────────────────────────────────────────

function makeMovements() {
  const m = new Movements(bot)
  m.canDig = true
  m.canOpenDoors = true
  m.allowParkour = false
  m.allowSprinting = true
  m.allow1by1towers = true
  m.maxDropDown = 4
  m.infiniteLiquidDropdownDistance = false

  const protect = ['crafting_table', 'chest', 'furnace', 'bed',
                   'oak_door', 'spruce_door', 'birch_door', 'jungle_door', 'acacia_door', 'dark_oak_door',
                   'oak_trapdoor', 'spruce_trapdoor']
  for (const name of protect) {
    const id = bot.registry.blocksByName[name]?.id
    if (id != null) m.blocksCantBreak.add(id)
  }

  for (const name of HAZARD_BLOCKS) {
    const id = bot.registry.blocksByName[name]?.id
    if (id == null) continue
    if (m.blocksToAvoid)   m.blocksToAvoid.add(id)
    if (m.blocksCantBreak) m.blocksCantBreak.add(id)
  }

  const scaffoldNames = [
    'dirt', 'cobblestone', 'cobbled_deepslate', 'sand', 'gravel', 'netherrack',
    'oak_planks', 'spruce_planks', 'birch_planks', 'jungle_planks', 'acacia_planks',
    'dark_oak_planks', 'mangrove_planks', 'cherry_planks', 'crimson_planks', 'warped_planks',
  ]
  const scaffoldIds = scaffoldNames
    .map(n => bot.registry.itemsByName[n]?.id)
    .filter(id => id != null)
  if (scaffoldIds.length > 0) {
    m.scafoldingBlocks = scaffoldIds
    m.scaffoldingBlocks = scaffoldIds
  }

  return m
}

let nextGotoId = 0
let correlationCounter = 0
const activeGotos = new Map()

async function navNear(x, y, z, range = 3, priority = movement.PRIORITY.NORMAL) {
  if (isNaN(x) || isNaN(y) || isNaN(z)) throw new Error(`invalid position (${x},${y},${z}) — bot not ready`)

  const gotoId = ++nextGotoId
  const startedAt = Date.now()
  const ownerToken = currentTaskToken
  const ownerGoal = currentTaskContext?.goalName || null
  const cid = currentTaskContext?.correlationId || null
  const target = { x, y, z, range }
  activeGotos.set(gotoId, { id: gotoId, startedAt, token: ownerToken, taskGoal: ownerGoal, target })
  log.debug('goto_start', { id: gotoId, taskGoal: ownerGoal, target, ...(cid != null && { cid }) })

  try {
    await movement.navigate(x, y, z, range, priority, `goto_${gotoId}`)
    log.debug('goto_resolve', {
      id: gotoId,
      durationMs: Date.now() - startedAt,
      stale: ownerToken !== currentTaskToken,
      ...(cid != null && { cid }),
    })
  } catch (e) {
    log.debug('goto_reject', {
      id: gotoId,
      durationMs: Date.now() - startedAt,
      stale: ownerToken !== currentTaskToken,
      message: e.message,
      ...(cid != null && { cid }),
    })
    throw e
  } finally {
    activeGotos.delete(gotoId)
  }
}

const tasks = createTasks({
  bot, log, state, memory, movement, liveness,
  safeDig, safeCraft, safeEquip, safeConsume, safePlaceBlock, safeAttack,
  navNear, awaitValidPosition,
  isValidVec, isFiniteNum, safeFloor, safeNormalize2D,
  rememberEvent, rememberLocation, recallLocation,
  anger,
  BOT_NAME,
  getLastEnvScan:        () => lastEnvScan,
  getEnvPerception:      () => envPerception,
  getLocomotionRecovery: () => locomotionRecovery,
  onWorldEvent:          emitWorldEvent,
})

// ── Cooldowns for Unprompted LLM Situation Routing ───────────────────────────
const IDLE_THRESHOLD                = 18
const AUTONOMOUS_LLM_COOLDOWN_MS    = 25_000
const THREAT_LLM_COOLDOWN_MS        = 10_000
const LOW_HUNGER_LLM_COOLDOWN_MS    = 30_000
const NO_FOOD_LLM_COOLDOWN_MS       = 60_000
const LOW_HEALTH_LLM_COOLDOWN_MS    = 15_000
const SILENT_DAMAGE_LLM_COOLDOWN_MS = 10_000
const WATER_LLM_COOLDOWN_MS         = 15_000
const FOLLOW_RESUME_LLM_COOLDOWN_MS = 12_000
const FOLLOW_STUCK_LLM_COOLDOWN_MS  = 15_000

let lastAutonomousAskAt   = 0
let lastThreatAskAt       = 0
let lastLowHungerAskAt    = 0
let lastLowHealthAskAt    = 0
let lastSilentDamageAskAt = 0
let lastWaterAskAt        = 0
let lastFollowResumeAskAt = 0
let lastFollowStuckAskAt  = 0

function tryAutonomous() {
  if (taskBusy || state.goal !== 'idle') return

  state.idleTicks++
  if (state.idleTicks < IDLE_THRESHOLD) return
  const now = Date.now()
  if (now - lastAutonomousAskAt < AUTONOMOUS_LLM_COOLDOWN_MS) return

  state.idleTicks = 0
  lastAutonomousAskAt = now

  const pos = safeFloor(bot.entity?.position)
  const msg = pos
    ? `You have been idle at (${pos.x}, ${pos.y}, ${pos.z}). Decide what you want to do next based on your state.`
    : 'You have been idle. Decide what you want to do next based on your state.'

  requestLLMDecision({
    situation: 'autonomous_idle',
    message: msg,
    allowChat: false,
    priority: LLM_PRIORITY.AUTONOMOUS,
    dedupeKey: 'autonomous_idle',
    shouldRun: () => !taskBusy && state.goal === 'idle',
  }).catch(err => log.error('autonomous_llm_error', { message: err.message }))
}

// ── Health Beacon (10s) ───────────────────────────────────────────────────────

function startHealthBeacon() {
  setInterval(() => {
    const ctx = currentTaskContext
    const now = Date.now()
    log.info('runtime_health_snapshot', {
      livenessState:      liveness.getState(),
      livenessInvalidMs:  liveness.getInvalidMs() || 0,
      movementOwner:      movement.getOwner(),
      taskGoal:           ctx?.goalName || null,
      taskAgeMs:          ctx ? now - ctx.startedAt : null,
      taskBusy,
      watchdogActive:     !!ctx?.watchdog,
      recoveryLevels:     recoveryEngine ? Object.fromEntries(
        Object.entries(recoveryEngine.getState()).map(([k, v]) => [k, v.level])
      ) : null,
      hp:   bot.health,
      food: bot.food,
      goal: state.goal,
      envRisk:      lastEnvScan?.locomotionRisk ?? null,
      envStuck:     lastEnvScan?.stuckClass     ?? null,
      envHazards:   lastEnvScan?.hazardSummary  ?? null,
      llmQueueLen:  llmQueue.length,
      llmRunning,
      llmDegraded:  llmDegradedMode,
      cid:  ctx?.correlationId || null,
    })
  }, 10_000)
}

// ── Perception Loop (adaptive 3s idle/moving/danger, 6s busy & stationary) ────

const LAVA_ESCAPE_COOLDOWN_MS = 8000
const PERCEPTION_BUSY_INTERVAL_MS = 6000
let lastLavaEscapeAt = 0

function startPerceptionLoop() {
  let lastScanAt = 0
  let lastScanPos = null

  setInterval(() => {
    if (!envPerception) return
    const now = Date.now()
    const pos = bot.entity?.position
    const posValid = isValidVec(pos)
    const moved = posValid && lastScanPos
      ? Math.hypot(pos.x - lastScanPos.x, pos.y - lastScanPos.y, pos.z - lastScanPos.z) > 0.3
      : true
    const inDanger = Boolean(
      bot.entity?.isInLava ||
      bot.entity?.isInWater ||
      (lastEnvScan?.valid && lastEnvScan.locomotionRisk >= 5)
    )
    const minInterval = (taskBusy && !moved && !inDanger)
      ? PERCEPTION_BUSY_INTERVAL_MS
      : PERCEPTION_INTERVAL_MS

    if (now - lastScanAt < minInterval) return
    lastScanAt = now
    if (posValid) lastScanPos = { x: pos.x, y: pos.y, z: pos.z }

    try {
      lastEnvScan = envPerception.scan()
    } catch (e) {
      log.debug('perception_scan_error', { message: e.message })
      return
    }

    if (!lastEnvScan.valid) return

    // Lava contact: route to LLM with DANGER priority.
    // Keep only a minimal physical reflex when HP is critical or bot is idle; never preempt an active task unless HP is critical.
    if (lastEnvScan.feetBlock === 'lava' || lastEnvScan.headBlock === 'lava') {
      if (now - lastLavaEscapeAt > LAVA_ESCAPE_COOLDOWN_MS) {
        lastLavaEscapeAt = now
        const criticalHp = typeof bot.health === 'number' && bot.health <= 8
        log.warn('lava_contact_detected', { feetBlock: lastEnvScan.feetBlock, headBlock: lastEnvScan.headBlock, hp: bot.health, criticalHp })

        requestLLMDecision({
          situation: 'lava_contact',
          message: `Currently in lava (feet=${lastEnvScan.feetBlock}, head=${lastEnvScan.headBlock}, hp=${bot.health ?? 'unknown'}/20). Decide how to escape immediately.`,
          allowChat: false,
          priority: LLM_PRIORITY.DANGER,
          dedupeKey: 'lava_contact',
          allowPreempt: criticalHp || !taskBusy,
        }).catch(err => log.error('lava_llm_error', { message: err.message }))

        if (!taskBusy || criticalHp) {
          log.warn('physical_reflex', { type: 'lava', feetBlock: lastEnvScan.feetBlock, hp: bot.health, criticalHp })
          locomotionRecovery.runHazardEscape('lava_immobilization', lastEnvScan, 'physical_reflex_lava').catch(() => {})
        }
      }
    }

    if (lastEnvScan.locomotionRisk >= 8) {
      log.warn('hazard_detected', {
        risk: lastEnvScan.locomotionRisk,
        stuckClass: lastEnvScan.stuckClass,
        hazardSummary: lastEnvScan.hazardSummary,
        isEnclosed: lastEnvScan.isEnclosed,
      })
    }
  }, 1000)
}

const ACTIVITY_TIMEOUT_MS = 5 * 60 * 1000
const ACTIVITY_CHECK_INTERVAL_MS = 30 * 1000

function startActivityWatchdog() {
  setInterval(() => {
    const elapsed = Date.now() - state.lastActivityAt
    if (elapsed < ACTIVITY_TIMEOUT_MS) return
    if (taskBusy || state.goal === 'following') {
      state.lastActivityAt = Date.now()
      return
    }
    log.warn('activity_watchdog_reset', { idleMs: elapsed, goal: state.goal })
    recoveryEngine.report('IDLE', { source: 'activity_watchdog', idleMs: elapsed })
    state.lastActivityAt = Date.now()
  }, ACTIVITY_CHECK_INTERVAL_MS)
}

// ── Threat Detection Loop (routed to LLM) ────────────────────────────────────

function startThreatLoop() {
  setInterval(() => {
    if (taskBusy || !['idle', 'exploring'].includes(state.goal)) return
    if (!bot.entity || !isValidVec(bot.entity.position)) return

    const now = Date.now()
    if (now - lastThreatAskAt < THREAT_LLM_COOLDOWN_MS) return

    const mob = bot.nearestEntity(e =>
      e.name && HOSTILE_MOB_NAMES.has(e.name) &&
      isValidVec(e.position) &&
      e.position.distanceTo(bot.entity.position) < 10
    )
    if (!mob) return

    lastThreatAskAt = now
    const dist = Math.round(mob.position.distanceTo(bot.entity.position))
    const threatLowHp = typeof bot.health === 'number' && bot.health <= 8
    requestLLMDecision({
      situation: 'threat_detected',
      message: `Hostile mob detected: ${mob.name} at ${dist}m. HP ${bot.health}/20, food ${bot.food}/20. Decide how to respond.`,
      allowChat: false,
      priority: threatLowHp ? LLM_PRIORITY.CRITICAL : LLM_PRIORITY.THREAT,
      dedupeKey: 'threat_detected',
      allowPreempt: true,
      shouldRun: () => !taskBusy && ['idle', 'exploring'].includes(state.goal),
    }).catch(err => log.error('threat_llm_error', { message: err.message }))
  }, 2500)
}

// ── State Loop (1s) ───────────────────────────────────────────────────────────

function startStateLoop() {
  const hpWatchdog = createHealthIntegrityWatchdog(
    bot, log,
    () => {
      // Invalid position = entity desync: reconnect only.
      if (!isValidVec(bot.entity?.position)) {
        recoveryEngine.report('DESYNC', { source: 'silent_damage', hp: bot.health })
        return
      }
      // Valid position = route to LLM only (do NOT also call recoveryEngine.report('CRITICAL_HP')).
      const now = Date.now()
      if (now - lastSilentDamageAskAt >= SILENT_DAMAGE_LLM_COOLDOWN_MS) {
        lastSilentDamageAskAt = now
        requestLLMDecision({
          situation: 'silent_damage',
          message: `HP dropped unexpectedly without a matched damage event (now ${bot.health}/20). Decide how to respond.`,
          allowChat: false,
          priority: LLM_PRIORITY.SILENT_DAMAGE,
          dedupeKey: 'silent_damage',
          allowPreempt: true,
        }).catch(err => log.error('silent_damage_llm_error', { message: err.message }))
      }
    },
    () => damagePipeline?.getLastReactionAt() ?? 0
  )

  setInterval(() => {
    hpWatchdog.tick()

    if (typeof bot.health === 'number' && Number.isFinite(bot.health)) {
      state.energy = Math.round((bot.health / 20) * 100)
    }
    if (typeof bot.food === 'number' && Number.isFinite(bot.food)) {
      state.hunger = Math.round((bot.food / 20) * 100)
    }

    const now = Date.now()

    // Route low health to LLM instead of hardcoding resting/cancelling
    if (typeof bot.health === 'number' && bot.health <= 8 && bot.health > 0) {
      if (now - lastLowHealthAskAt >= LOW_HEALTH_LLM_COOLDOWN_MS) {
        lastLowHealthAskAt = now
        moodStore.recordEvent('low_hp_food')
        requestLLMDecision({
          situation: 'low_health',
          message: `Health is low (${bot.health.toFixed(1)}/20, food ${bot.food}/20). Decide whether to flee, eat, escape, stop, or keep going.`,
          allowChat: false,
          priority: bot.health <= 4 ? LLM_PRIORITY.CRITICAL : LLM_PRIORITY.LOW_HEALTH,
          dedupeKey: 'low_health',
          allowPreempt: true,
          shouldRun: () => typeof bot.health === 'number' && bot.health <= 8 && bot.health > 0,
        }).catch(err => log.error('low_health_llm_error', { message: err.message }))
      }
    }

    // Route low hunger to LLM instead of hardcoding eat_food
    if (typeof bot.food === 'number' && bot.food <= 14 && !taskBusy) {
      const hasFood = tasks.FOOD_PRIORITY.some(f => bot.inventory.items().some(i => i.name === f))
      const criticalHunger = bot.food <= 6
      const cooldown = hasFood ? LOW_HUNGER_LLM_COOLDOWN_MS : NO_FOOD_LLM_COOLDOWN_MS
      if (now - lastLowHungerAskAt >= cooldown) {
        lastLowHungerAskAt = now
        if (criticalHunger) moodStore.recordEvent('low_hp_food')
        requestLLMDecision({
          situation: 'low_hunger',
          message: `Hunger is low (${bot.food}/20). Food in inventory: ${hasFood ? 'yes' : 'no'}. Decide what to do.`,
          allowChat: false,
          priority: criticalHunger ? LLM_PRIORITY.URGENT : LLM_PRIORITY.LOW_HUNGER,
          dedupeKey: 'low_hunger',
          shouldRun: () => !taskBusy && typeof bot.food === 'number' && bot.food <= 14,
        }).catch(err => log.error('low_hunger_llm_error', { message: err.message }))
      }
    }

    tryAutonomous()

    if (!startStateLoop._tickCounter) startStateLoop._tickCounter = 0
    startStateLoop._tickCounter++
    if (startStateLoop._tickCounter % 2 === 0) {
      const pos = bot.entity?.position
      if (isValidVec(pos)) {
        startStateLoop._lastValidPos = { x: Math.floor(pos.x), y: Math.floor(pos.y), z: Math.floor(pos.z) }
      }

      let topAnger = null
      for (const [name, rec] of anger.entries()) {
        if (!topAnger || rec.level > topAnger.level) topAnger = { name, level: rec.level }
      }

      log.trace('state', {
        goal: state.goal,
        hp: typeof bot.health === 'number' ? Number(bot.health.toFixed(1)) : null,
        food: bot.food,
        pos: startStateLoop._lastValidPos || null,
        inventory: bot.inventory.items().slice(0, 16).map(i => `${i.name}x${i.count}`),
        busy: taskBusy,
        watchdogActive: !!(currentTaskContext?.watchdog),
        currentTaskGoal: currentTaskContext?.goalName || null,
        anger: anger.size,
        topAngerLevel: topAnger ? Number(topAnger.level.toFixed(1)) : 0,
        topAngerWith: topAnger?.name || null,
        followTarget: state.followTarget,
        combatMode: state.goal === 'attacking',
        pathActive: !!(bot.pathfinder?.goal),
        isMoving: !!bot.pathfinder?.isMoving?.(),
        damageState:         damagePipeline?.getDamageState() ?? 'safe',
        recentDamageHits:    damagePipeline?.getDamageWindowSize() ?? 0,
        msSinceLastReaction: damagePipeline ? Date.now() - damagePipeline.getLastReactionAt() : null,
        knownHazardZones:    damagePipeline?.getHazardZonesCount() ?? 0,
        recoveryAttempts,
        llmQueueLen: llmQueue.length,
        llmRunning,
        cooldowns: damagePipeline?.getCooldowns() ?? { hitChat: 0, counterPunch: 0, reaction: 0 },
      })
    }
  }, 1000)
}

// ── Agent Loop (250 ms) ────────────────────────────────────────────────────────

const FOLLOW_BLOCK_GOALS = new Set(['evading', 'fleeing', 'attacking'])
const JUMP_TASK_GOALS    = new Set(['escaping', 'blind_survival', 'fleeing'])

function startAgentLoop() {
  let prevGoal = 'idle'
  let lostTicks = 0
  let prevFollowTarget = null
  let lookTick = 0
  let followRefreshTicks = 0
  let stuckCheckTicks = 0
  let lastBotPos = null
  let stuckTicks = 0
  let wasInWater = false

  setInterval(() => {
    liveness.tick()
    const now = Date.now()

    if (state.followTarget && state.goal === 'idle' && !taskBusy && !FOLLOW_BLOCK_GOALS.has(state.goal)) {
      if (now - lastFollowResumeAskAt >= FOLLOW_RESUME_LLM_COOLDOWN_MS) {
        lastFollowResumeAskAt = now
        const tgt = state.followTarget
        requestLLMDecision({
          situation: 'follow_resume',
          message: `You are currently idle while previously following ${tgt}. Decide whether to resume following or do something else.`,
          allowChat: false,
          priority: LLM_PRIORITY.AUTONOMOUS,
          dedupeKey: 'follow_resume',
          shouldRun: () => Boolean(state.followTarget) && state.goal === 'idle' && !taskBusy,
        }).catch(err => log.error('follow_resume_llm_error', { message: err.message }))
      }
    }

    lookTick++
    if (!taskBusy) {
      let lookTarget = null
      if (state.goal === 'following' && lookTick % 12 === 0) {
        lookTarget = getPlayer(state.followTarget)
      } else if (state.goal === 'idle' && lookTick % 20 === 0) {
        lookTarget = getNearestPlayer()
      }
      if (lookTarget && isValidVec(lookTarget.entity?.position)) {
        try { bot.lookAt(lookTarget.entity.position.offset(0, lookTarget.entity.height, 0)) } catch {}
      }
    }

    const inWater = Boolean(bot.entity?.isInWater)
    if (inWater && !taskBusy) {
      // Minimal drowning safety reflex only when oxygen is low; otherwise let LLM decide.
      if (typeof bot.oxygenLevel === 'number' && bot.oxygenLevel < 10) {
        log.warn('physical_reflex', { type: 'water_drowning', oxygenLevel: bot.oxygenLevel })
        bot.setControlState('jump', true)
      }
      if (now - lastWaterAskAt >= WATER_LLM_COOLDOWN_MS) {
        lastWaterAskAt = now
        requestLLMDecision({
          situation: 'in_water',
          message: `You are in water (oxygen=${bot.oxygenLevel ?? 'unknown'}, hp=${bot.health ?? 'unknown'}/20). Decide whether to escape, move, or wait.`,
          allowChat: false,
          priority: (typeof bot.oxygenLevel === 'number' && bot.oxygenLevel < 10)
            ? LLM_PRIORITY.DANGER
            : LLM_PRIORITY.AUTONOMOUS,
          dedupeKey: 'in_water',
          shouldRun: () => Boolean(bot.entity?.isInWater) && !taskBusy,
        }).catch(err => log.error('water_llm_error', { message: err.message }))
      }
    } else if (wasInWater && !inWater && !taskBusy && !JUMP_TASK_GOALS.has(state.goal)) {
      bot.setControlState('jump', false)
    }
    wasInWater = inWater

    if (state.goal === 'following') {
      const target = getPlayer(state.followTarget)
      if (!target) {
        lostTicks++
        if (lostTicks >= 20) {
          movement.stop('follow')
          bot.clearControlStates()
          setGoal('idle', { source: 'agent_loop', reason: 'follow_lost' })
          state.followTarget = null
          log.info('follow_lost', { target: prevFollowTarget })
          lostTicks = 0
        }
      } else {
        lostTicks = 0
        followRefreshTicks++

        const shouldReissue =
          prevGoal !== 'following' ||
          prevFollowTarget !== state.followTarget ||
          followRefreshTicks >= 40

        if (shouldReissue) {
          followRefreshTicks = 0
          movement.follow(target.entity, 2, movement.PRIORITY.LOW, 'follow')
        }

        stuckCheckTicks++
        if (stuckCheckTicks >= 4) {
          stuckCheckTicks = 0
          const pos = bot.entity?.position
          if (isValidVec(pos) && lastBotPos) {
            const moved = Math.hypot(pos.x - lastBotPos.x, pos.z - lastBotPos.z)
            const targetDist = pos.distanceTo(target.entity.position)
            if (targetDist > 3 && moved < 0.3) {
              stuckTicks++
              if (stuckTicks >= 4) {
                stuckTicks = 0
                if (now - lastFollowStuckAskAt >= FOLLOW_STUCK_LLM_COOLDOWN_MS) {
                  lastFollowStuckAskAt = now
                  const tgt = state.followTarget
                  log.warn('follow_stuck_detected', { targetDist, moved, target: tgt })
                  requestLLMDecision({
                    situation: 'follow_stuck',
                    message: `You appear stuck while following ${tgt} (${targetDist.toFixed(1)}m away, moved ${moved.toFixed(2)}m). Decide whether to escape, stop, or keep following.`,
                    allowChat: false,
                    priority: LLM_PRIORITY.AUTONOMOUS,
                    dedupeKey: 'follow_stuck',
                    shouldRun: () => state.goal === 'following' && !taskBusy,
                  }).catch(err => log.error('follow_stuck_llm_error', { message: err.message }))
                }
              }
            } else {
              stuckTicks = 0
            }
          }
          lastBotPos = isValidVec(pos) ? { x: pos.x, z: pos.z } : lastBotPos
        }
      }
    } else {
      lostTicks = 0
      followRefreshTicks = 0
      stuckTicks = 0
      stuckCheckTicks = 0
    }

    if (prevGoal === 'following' && state.goal !== 'following') {
      movement.stop('follow')
      bot.clearControlStates()
    }

    prevGoal = state.goal
    prevFollowTarget = state.followTarget
  }, 250)
}

function getNearestPlayer() {
  if (!isValidVec(bot.entity?.position)) return null
  let nearest = null, minDist = Infinity
  for (const name in bot.players) {
    if (name === BOT_NAME) continue
    const p = bot.players[name]
    if (!p?.entity || !isValidVec(p.entity.position)) continue
    const d = bot.entity.position.distanceTo(p.entity.position)
    if (d < minDist) { minDist = d; nearest = { name, entity: p.entity, dist: d } }
  }
  return nearest
}

function findPlayerCaseInsensitive(username) {
  if (!username) return null
  if (bot.players[username]?.entity) {
    return { name: username, entity: bot.players[username].entity }
  }
  const lower = String(username).trim().toLowerCase()
  for (const name in bot.players) {
    if (name.toLowerCase() === lower && bot.players[name]?.entity) {
      return { name, entity: bot.players[name].entity }
    }
  }
  return null
}

function getPlayer(username) {
  if (!username || !isValidVec(bot.entity?.position)) return null
  const found = findPlayerCaseInsensitive(username)
  if (!found || !isValidVec(found.entity.position)) return null
  return { name: found.name, entity: found.entity, dist: bot.entity.position.distanceTo(found.entity.position) }
}

// ── Damage Incident Handler (routed from damagePipeline → LLM) ──────────────

function formatDamageIncident(inc) {
  const parts = [`Damage incident: type=${inc.type}`, `hits=${inc.hits}`, `hp=${inc.hp ?? 'unknown'}/20`]
  if (inc.attackerName) parts.push(`player=${inc.attackerName}@${inc.attackerDist ?? '?'}m`)
  if (inc.mobName) parts.push(`mob=${inc.mobName}@${inc.mobDist ?? '?'}m`)
  if (inc.hazardName) parts.push(`hazard=${inc.hazardName}`)
  if (inc.inLava) parts.push('inLava=true')
  if (inc.inWater) parts.push('inWater=true')
  if (inc.critical) parts.push('criticalDrop=true')
  if (inc.pos) parts.push(`pos=(${inc.pos.x},${inc.pos.y},${inc.pos.z})`)
  parts.push('Decide how to respond.')
  return parts.join(', ')
}

function handleDamageIncident(incident) {
  if (!incident) return
  const moodLabel = moodStore.getSnapshot().label
  if (incident.type === 'player' && incident.attackerName) {
    // Record factual hit history and relationship attack tally (no forced attack)
    recordRelationEvent(incident.attackerName, 1, 'hit me')
    relationshipStore.recordAttack(incident.attackerName, { moodLabel })
    moodStore.recordEvent('player_damage')
  } else if (incident.type === 'mob') {
    moodStore.recordEvent('mob_damage')
  } else {
    moodStore.recordEvent('env_damage')
  }
  return requestLLMDecision({
    situation: 'damage_incident',
    message: formatDamageIncident(incident),
    sender: incident.attackerName || null,
    allowChat: false,
    priority: LLM_PRIORITY.CRITICAL,
    dedupeKey: 'damage_incident',
    allowPreempt: true,
  }).catch(err => log.error('damage_llm_error', { cid: incident.cid, message: err.message }))
}

// ── Unified LLM Decision Pipeline ─────────────────────────────────────────────

async function requestLLMDecision({
  situation,
  message,
  sender = null,
  allowChat = false,
  priority = LLM_PRIORITY.BACKGROUND,
  dedupeKey = null,
  shouldRun = null,
  allowPreempt = false,
}) {
  return withLLMLock(async (signal) => {
    if (shouldRun && !shouldRun()) {
      log.debug('llm_job_skipped_stale', { situation })
      return { skipped: 'stale', situation }
    }

    if (signal?.aborted) {
      return { skipped: 'aborted', situation }
    }

    const groundedState = getCurrentGroundedState(sender, allowChat)
    let result = null

    try {
      const raw = await queryLLM(groundedState, situation, message, BOT_NAME, { signal })
      result = validateLLMOutput(raw)
      if (!result) {
        recordLLMFailure(situation, 'invalid LLM output schema')
        return { skipped: 'invalid', situation }
      }
      recordLLMSuccess(result.action)
    } catch (err) {
      if (err.externalAbort || signal?.aborted) {
        log.debug('llm_job_aborted', { situation })
        return { skipped: 'aborted', situation }
      }
      recordLLMFailure(situation, err.message)
      return { skipped: 'error', situation }
    }

    log.info('llm_decision', {
      situation,
      sender,
      decision: result.decision,
      action: result.action,
      target: result.target || null,
      reason: result.reason,
      hasSay: Boolean(result.say),
      ...(result.perception && { perception: result.perception }),
      ...(result.remember && { remember: result.remember }),
    })

    const acted = executeAction(result, sender, groundedState, { allowPreempt })

    // B1/B2/B2b: Record LLM-side social perception, durable notes, and mood shifts
    const moodLabel = moodStore.getSnapshot().label
    if (sender && situation === 'player_chat') {
      const p = result.perception
      const helped = result.decision === 'accept' && result.action !== 'none' && acted
      const ignored = !result.say && result.action === 'none'
      relationshipStore.recordInteraction(sender, {
        moodLabel,
        perception: p,
        remember: result.remember,
        helped,
        ignored,
      })
      if (p?.insult) moodStore.recordEvent('player_insult')
      else if (p?.hostile) moodStore.recordEvent('player_hostile')
      else if (p?.friendly) moodStore.recordEvent('player_friendly')
    } else if (result.remember) {
      relationshipStore.recordGlobalNote(result.remember)
    }

    // A4: Send `say` only when allowChat && result.say AND:
    //  - decision is reject/delay (refusal/delay message is allowed), OR
    //  - action is 'none', OR
    //  - accepted action actually executed (acted === true).
    const canSay = allowChat && Boolean(result.say) && (
      result.decision !== 'accept' || result.action === 'none' || acted
    )
    if (canSay) {
      safeChat(result.say)
    }

    if (acted && result.action !== 'none') {
      rememberEvent(memory, 'acted', {
        situation,
        action: result.action,
        decision: result.decision,
        ...(result.target && { target: result.target }),
      })
    }

    return result
  }, { priority, situation, dedupeKey })
}

async function handleMessage(username, message) {
  if (llmDegradedMode) {
    const now = Date.now()
    if (now - lastDegradedLogAt >= LLM_DEGRADED_LOG_MS) {
      lastDegradedLogAt = now
      log.warn('llm_degraded_chat_ignored', { username, consecutiveFailures: llmConsecutiveFailures })
    }
    return
  }
  try {
    await requestLLMDecision({
      situation: 'player_chat',
      message: `${username}: ${message}`,
      sender: username,
      allowChat: true,
      priority: LLM_PRIORITY.CHAT,
      allowPreempt: false,
    })
  } catch (err) {
    log.error('handle_message_fatal', { username, message: err.message })
  }
}

// ── Mechanical Action Executor (no hardcoded dialogue or policy overrides) ───

function parseMineTarget(rawTarget) {
  const cleaned = String(rawTarget || '').trim()
  if (!cleaned) return null
  // Supports "iron_ore 5", "iron_ore x5", or "5 iron_ore"
  let m = cleaned.match(/^(.+?)\s+x?(\d+)$/i)
  if (m) return { name: m[1].trim().replace(/ /g, '_').toLowerCase(), count: Math.min(Math.max(parseInt(m[2], 10), 1), 16) }
  m = cleaned.match(/^(\d+)\s+x?(.+)$/i)
  if (m) return { name: m[2].trim().replace(/ /g, '_').toLowerCase(), count: Math.min(Math.max(parseInt(m[1], 10), 1), 16) }
  return { name: cleaned.replace(/ /g, '_').toLowerCase(), count: 1 }
}

function executeAction(result, sender, _groundedState, { allowPreempt = false } = {}) {
  if (!result || result.decision !== 'accept') return false

  function launchTask(goalName, fn, { urgent = false, silent = false } = {}) {
    if (!taskBusy) {
      interruptFollow()
      return runTask(goalName, fn, { silent })
    }
    if (allowPreempt || urgent) {
      interruptFollow()
      return replaceTask(goalName, fn, { silent })
    }
    log.info('action_skipped_busy', { requestedGoal: goalName, currentGoal: state.goal })
    return false
  }

  switch (result.action) {
    case 'follow': {
      const requested = result.target || sender
      const targetPlayer = requested ? getPlayer(requested) : null
      const followName = targetPlayer?.name || (sender ? sender : null)
      if (!followName) {
        log.warn('action_follow_no_target', { target: result.target || null, sender })
        return false
      }
      if (taskBusy) cancelCurrentTask()
      state.followTarget = followName
      setGoal('following', { source: 'llm', reason: 'action=follow' })
      state.idleTicks = 0
      rememberKnowledge(memory, 'following_player', followName)
      return true
    }

    case 'stop':
      cancelCurrentTask()
      state.followTarget = null
      setGoal('idle', { source: 'llm', reason: 'action=stop' })
      return true

    case 'explore':
      return launchTask('exploring', tasks.taskExplore)

    case 'craft_planks':
      return launchTask('crafting', tasks.taskCraftPlanks)

    case 'gather_wood':
      return launchTask('gathering', tasks.taskGatherWood)

    case 'go_to':
      if (!result.target) {
        log.warn('action_missing_target', { action: 'go_to' })
        return false
      }
      return launchTask('going_to', () => tasks.taskGoTo(result.target))

    case 'remember_here': {
      if (!isValidVec(bot.entity?.position)) {
        log.warn('action_remember_invalid_pos')
        return false
      }
      const label = (result.target || `${sender || 'bot'}_mark`).replace(/[^a-zA-Z0-9_-]/g, '_').slice(0, 40)
      rememberLocation(memory, label, bot.entity.position)
      return true
    }

    case 'attack_mobs':
      if (taskBusy && state.goal === 'attacking' && !currentPlayerAttackTarget) return true
      return launchTask('attacking', tasks.taskAttackMobs, { urgent: allowPreempt })

    case 'attack_player': {
      const tgt = result.target || sender
      const player = findPlayerCaseInsensitive(tgt)
      if (!player?.entity) {
        log.warn('action_attack_player_missing', { target: tgt || null })
        return false
      }
      if (taskBusy && state.goal === 'attacking' && currentPlayerAttackTarget === player.name) {
        return true
      }
      const ok = launchTask('attacking', () => tasks.taskAttackPlayer(player.entity, player.name), { urgent: allowPreempt })
      if (ok) currentPlayerAttackTarget = player.name
      return ok
    }

    case 'collect_items':
      return launchTask('collecting', tasks.taskCollectNearby)

    case 'craft':
      if (!result.target) {
        log.warn('action_missing_target', { action: 'craft' })
        return false
      }
      return launchTask('crafting', () => tasks.taskCraftItem(result.target))

    case 'place_block':
      if (!result.target) {
        log.warn('action_missing_target', { action: 'place_block' })
        return false
      }
      return launchTask('placing', () => tasks.taskPlaceBlock(result.target))

    case 'mine_block': {
      const parsed = parseMineTarget(result.target)
      if (!parsed) {
        log.warn('action_missing_target', { action: 'mine_block' })
        return false
      }
      return launchTask('mining', () => tasks.taskMineBlock(parsed.name, parsed.count))
    }

    case 'eat_food':
      return launchTask('eating', tasks.taskEatFood, { urgent: allowPreempt })

    case 'flee':
      return launchTask('fleeing', tasks.taskFlee, { urgent: true })

    case 'escape':
      return launchTask('escaping', tasks.taskEscape, { urgent: true })

    case 'build_house_smart':
      return launchTask('building', () => tasks.taskBuildHouseSmart(result.target))

    case 'none':
    default:
      return false
  }
}

// ── Chat Entry (straight to LLM) ──────────────────────────────────────────────

bot.on('chat', (username, message) => {
  if (username === BOT_NAME) return
  if (!message || !message.trim()) return
  try {
    handleMessage(username, message)
  } catch (err) {
    log.error('chat_handler_error', { username, message: err.message })
  }
})

// ── Exit reason persistence ───────────────────────────────────────────────────

const EXIT_REASON_PATH  = path.join(__dirname, 'exit_reason.json')
const RECOVERY_CHAIN_ID = process.env.RECOVERY_CHAIN_ID || null

function writeExitReason(reason) {
  try {
    fs.writeFileSync(EXIT_REASON_PATH, JSON.stringify({
      reason,
      exitAt:        Date.now(),
      livenessState: liveness?.getState() || null,
      chainId:       RECOVERY_CHAIN_ID,
    }))
  } catch {}
}

// ── Errors / shutdown ─────────────────────────────────────────────────────────

function flushPersistentStores() {
  try { moodStore?.flush?.() } catch {}
  try { relationshipStore?.flush?.() } catch {}
  try { noveltyStore?.flush?.() } catch {}
}

bot.on('error', err => {
  log.error('socket_error', { message: err.message })
})
bot.on('kicked', reason => {
  const r = typeof reason === 'string' ? reason : JSON.stringify(reason)
  log.fatal('kicked', { reason: r })
  flushPersistentStores()
  writeExitReason('kicked')
  setTimeout(() => process.exit(0), 200)
})
bot.on('end', reason => {
  const r = String(reason)
  log.warn('disconnected', { reason: r })
  flushPersistentStores()
  const livenessState = liveness?.getState()
  const exitClass = (livenessState === 'LIVE_FATAL' || r === 'disconnect.quitting')
    ? 'entity_desync'
    : 'server_disconnect'
  writeExitReason(exitClass)
  setTimeout(() => process.exit(0), 200)
})

process.on('uncaughtException', err => {
  log.fatal('uncaught_exception', { message: err.message, stack: err.stack })
  flushPersistentStores()
  writeExitReason('crash')
  setTimeout(() => process.exit(1), 500)
})
process.on('unhandledRejection', err => {
  log.error('unhandled_rejection', { message: String(err) })
})
