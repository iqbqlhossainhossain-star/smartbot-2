// damagePipeline.js — Decoupled capture / classify / forward for incoming damage.
//
// Architecture:
//
//   raw entityHurt event ──► captureDamageEvent() ──► damageWindow[]
//                                                         │
//                                              every 500ms, processDamageWindow():
//                                                         │
//                                                  trim window to last 1.5s
//                                                  enter REACTING / HURT / SAFE
//                                                  classifyIncident(window)
//                                                  if reactionCooldown elapsed
//                                                    (or a critical-HP flag is set):
//                                                       record hazard memory (if env)
//                                                       forward incident ONCE to LLM callback
//
// No hardcoded combat reactions, counter-punches, forced anger, or canned chat live here.
// The reaction cooldown (3s) prevents LLM spam during sustained damage (cactus/lava/mob swarms),
// while the critical-HP flag (set by the 'health' listener) bypasses the cooldown once for sharp drops.

'use strict'

const DAMAGE_WINDOW_MS          = 1500   // damage events within this window are one incident
const REACTION_COOLDOWN_MS      = 3000   // cooldown for repeated events of the same incident type
const SUSTAINED_DAMAGE_COOLDOWN = 8000   // allow follow-up LLM request if HP keeps dropping after a defensive action
const HAZARD_MEMORY_MS          = 60000  // hazard zones remembered for 1 min
const DEFENSIVE_ACTIONS         = new Set(['flee', 'escape', 'eat_food', 'attack_mobs', 'attack_player'])

module.exports = function createDamagePipeline(deps) {
  const {
    bot, log, liveness,
    getEnvPerception,
    getLastEnvScan,
    getLastLLMAction,
    safeFloor, isValidVec,
    HAZARD_BLOCKS, HOSTILE_MOB_NAMES, BOT_NAME,
    onDamageIncident,                    // (incidentPayload) => void | Promise<void>
  } = deps

  // ── State ────────────────────────────────────────────────────────────────────
  const damageWindow        = []         // recent raw damage event captures
  const hazardZones         = []         // { x, y, z, type, ts } — places we took env damage
  const lastForwardAtByType = new Map()  // incident.type -> timestamp
  let damageState              = 'safe'  // safe | hurt | reacting
  let lastReactionAt           = 0
  let lastReactionHp           = null
  let damageCorrelationCounter = 0
  // Single damage-staging flag: 'health' handler sets this instead of reacting directly.
  let criticalHpFlag           = null    // { at: number, hp: number } | null
  let prevHp                   = null    // last seen HP for sharp-drop detection

  function safeHp() {
    return typeof bot.health === 'number' && Number.isFinite(bot.health)
      ? Number(bot.health.toFixed(1))
      : null
  }

  // ── Hazard scan ──────────────────────────────────────────────────────────────

  // Scan a 7×4×7 box around the bot for hazardous blocks. Returns the closest or null.
  function findNearbyHazard(radius = 3) {
    if (!bot.entity || !isValidVec(bot.entity.position)) return null
    const pos = bot.entity.position
    let nearest = null, minDist = Infinity
    for (let dx = -radius; dx <= radius; dx++) {
      for (let dy = -1; dy <= 2; dy++) {
        for (let dz = -radius; dz <= radius; dz++) {
          const block = bot.blockAt(pos.offset(dx, dy, dz))
          if (!block || !HAZARD_BLOCKS.has(block.name)) continue
          const d = block.position.distanceTo(pos)
          if (d < minDist) { minDist = d; nearest = { block, dist: d, name: block.name } }
        }
      }
    }
    return nearest
  }

  // ── Context-capture helpers ──────────────────────────────────────────────────

  function getNearestNonBotPlayerWithin(maxDist) {
    if (!bot.entity || !isValidVec(bot.entity.position)) return null
    let nearest = null, minDist = maxDist
    for (const name in bot.players) {
      if (name === BOT_NAME) continue
      const p = bot.players[name]
      if (!p?.entity || !isValidVec(p.entity.position)) continue
      const d = p.entity.position.distanceTo(bot.entity.position)
      if (d < minDist) { minDist = d; nearest = { name, entity: p.entity, dist: d } }
    }
    return nearest
  }

  function getNearestHostileMobWithin(maxDist) {
    if (!bot.entity || !isValidVec(bot.entity.position)) return null
    return bot.nearestEntity(e =>
      e !== bot.entity && e.name && HOSTILE_MOB_NAMES.has(e.name) &&
      isValidVec(e.position) &&
      e.position.distanceTo(bot.entity.position) < maxDist
    )
  }

  function captureDamageEvent() {
    const rawPos = bot.entity?.position
    let usingCached = false
    let pos = rawPos

    if (!isValidVec(rawPos)) {
      const best = liveness.getBestPosition()
      if (!best) {
        log.warn('damage_capture_skipped', {
          reason: 'no_position_available',
          livenessState: liveness.getState(),
          invalidMs: liveness.getInvalidMs(),
        })
        return null
      }
      pos = best.pos
      usingCached = best.source !== 'live'
      if (best.source === 'unknown') {
        usingCached = true
        pos = best.pos || { x: 0, y: 0, z: 0 }
        log.debug('damage_capture_blind', { livenessState: liveness.getState(), cacheAgeMs: liveness.getCachedAge() })
      }
    }

    const event = {
      at: Date.now(),
      hp: safeHp(),
      hurtTime: bot.entity?.hurtTime ?? null,
      pos: safeFloor(pos),
      posSource: usingCached ? 'cached' : 'live',
      velocity: isValidVec(bot.entity?.velocity) ? {
        x: Number(bot.entity.velocity.x.toFixed(2)),
        y: Number(bot.entity.velocity.y.toFixed(2)),
        z: Number(bot.entity.velocity.z.toFixed(2)),
      } : null,
      nearestPlayer: getNearestNonBotPlayerWithin(5),
      nearestHostileMob: getNearestHostileMobWithin(6),
      hazard: findNearbyHazard(2),
      inWater: !!bot.entity?.isInWater,
      inLava: !!bot.entity?.isInLava,
    }
    if (usingCached) log.debug('damage_capture_using_cached_pos', { cachedAgeMs: liveness.getCachedAge(), livenessState: liveness.getState() })
    return event
  }

  // ── Periodic classifier ──────────────────────────────────────────────────────

  function processDamageWindow() {
    const now = Date.now()

    // Trim window to last DAMAGE_WINDOW_MS
    const cutoff = now - DAMAGE_WINDOW_MS
    while (damageWindow.length > 0 && damageWindow[0].at < cutoff) damageWindow.shift()

    // Trim hazard memory
    const hzCutoff = now - HAZARD_MEMORY_MS
    while (hazardZones.length > 0 && hazardZones[0].ts < hzCutoff) hazardZones.shift()

    if (damageWindow.length === 0) {
      if (damageState !== 'safe') {
        log.info('damage_state_change', { from: damageState, to: 'safe' })
        damageState = 'safe'
      }
      return
    }

    if (damageState === 'safe') {
      log.info('damage_state_change', { from: 'safe', to: 'hurt' })
      damageState = 'hurt'
    }

    const incident = classifyIncident(damageWindow)
    const currentHp = safeHp()
    const sinceSameType = now - (lastForwardAtByType.get(incident.type) || 0)
    const sinceReaction = now - lastReactionAt
    const lastAction = typeof getLastLLMAction === 'function' ? getLastLLMAction() : null
    const hpStillDropping = currentHp != null && lastReactionHp != null && currentHp < lastReactionHp
    const inDefensiveAction = Boolean(lastAction && DEFENSIVE_ACTIONS.has(lastAction))

    // Cooldown prevents spamming the LLM for repeated events of the same incident type.
    // Exceptions:
    //  1. Critical/sharp HP drop bypasses cooldown once.
    //  2. Sustained damage where HP keeps falling after a defensive LLM action allows a follow-up at 8s.
    let criticalBypass = false
    let sustainedFollowUp = false
    if (criticalHpFlag && criticalHpFlag.at > lastReactionAt) {
      log.warn('critical_hp_bypass', { hp: criticalHpFlag.hp, sinceReaction })
      criticalHpFlag = null
      criticalBypass = true
    } else if (sinceSameType < REACTION_COOLDOWN_MS) {
      return
    } else if (hpStillDropping && inDefensiveAction) {
      if (sinceReaction < SUSTAINED_DAMAGE_COOLDOWN) return
      sustainedFollowUp = true
      log.info('sustained_damage_followup', {
        type: incident.type,
        hp: currentHp,
        prevReactionHp: lastReactionHp,
        lastAction,
        sinceReaction,
      })
    } else if (sinceReaction < REACTION_COOLDOWN_MS) {
      // Different incident type: allow through immediately.
    }

    const incidentCid = ++damageCorrelationCounter
    const lastEvt = damageWindow[damageWindow.length - 1]

    log.info('damage_incident', {
      type: incident.type,
      hits: damageWindow.length,
      hp: currentHp,
      detail: incident.summary,
      cid: incidentCid,
      critical: criticalBypass,
      sustained: sustainedFollowUp,
    })

    // Record environmental hazard position as factual spatial memory
    if (incident.type === 'environmental' && incident.hazard) {
      rememberHazard(incident.hazard)
      const envPerception = getEnvPerception?.()
      if (incident.hazard?.block?.position && envPerception) {
        const hp = incident.hazard.block.position
        envPerception.recordHazardPosition(hp.x, hp.y, hp.z, 'damage')
      }
      log.info('hazard_detected', {
        name: incident.hazard?.name || 'unknown',
        knownZones: hazardZones.length,
        envRisk: getLastEnvScan?.()?.locomotionRisk ?? null,
      })
    }

    lastReactionAt = now
    lastReactionHp = currentHp
    lastForwardAtByType.set(incident.type, now)
    damageState = 'reacting'

    const payload = {
      cid: incidentCid,
      type: incident.type,
      hits: damageWindow.length,
      hp: currentHp,
      food: typeof bot.food === 'number' ? bot.food : null,
      critical: criticalBypass,
      sustained: sustainedFollowUp,
      lastAction: lastAction || null,
      pos: lastEvt.pos,
      posSource: lastEvt.posSource,
      inWater: lastEvt.inWater,
      inLava: lastEvt.inLava,
      attackerName: incident.type === 'player' ? incident.attacker.name : null,
      attackerDist: incident.type === 'player' && Number.isFinite(incident.attacker.dist)
        ? Number(incident.attacker.dist.toFixed(1))
        : null,
      mobName: incident.type === 'mob' ? incident.attacker.name : null,
      mobDist: incident.type === 'mob' && isValidVec(bot.entity?.position) && isValidVec(incident.attacker?.position)
        ? Number(incident.attacker.position.distanceTo(bot.entity.position).toFixed(1))
        : null,
      hazardName: incident.type === 'environmental' ? (incident.hazard?.name || 'unknown') : null,
      summary: incident.summary,
    }

    if (typeof onDamageIncident === 'function') {
      try {
        const maybePromise = onDamageIncident(payload)
        if (maybePromise && typeof maybePromise.catch === 'function') {
          maybePromise.catch(err => {
            log.error('damage_callback_error', { cid: incidentCid, message: err.message })
          })
        }
      } catch (err) {
        log.error('damage_callback_error', { cid: incidentCid, message: err.message })
      }
    }
  }

  function classifyIncident(events) {
    // Player consistency: same player nearby in all events
    const playerNames = events.map(e => e.nearestPlayer?.name).filter(Boolean)
    if (playerNames.length === events.length && new Set(playerNames).size === 1) {
      const attacker = events[events.length - 1].nearestPlayer
      return { type: 'player', attacker, summary: { player: attacker.name } }
    }

    // Mob consistency: same hostile mob nearby in all events
    const mobNames = events.map(e => e.nearestHostileMob?.name).filter(Boolean)
    if (mobNames.length === events.length && new Set(mobNames).size === 1) {
      const mob = events[events.length - 1].nearestHostileMob
      return { type: 'mob', attacker: mob, summary: { mob: mob.name } }
    }

    // Lava detection from entity flags
    if (events.some(e => e.inLava)) {
      return { type: 'environmental', hazard: { name: 'lava', block: bot.entity }, summary: { hazard: 'lava' } }
    }

    // Hazard block detection
    const hazards = events.map(e => e.hazard).filter(Boolean)
    if (hazards.length > 0) {
      const hz = hazards[hazards.length - 1]
      return { type: 'environmental', hazard: hz, summary: { hazard: hz.name } }
    }

    return { type: 'unknown', summary: {} }
  }

  function rememberHazard(hazard) {
    if (!hazard?.block?.position || !isValidVec(hazard.block.position)) return
    const p = hazard.block.position
    hazardZones.push({
      x: Math.floor(p.x), y: Math.floor(p.y), z: Math.floor(p.z),
      type: hazard.name,
      ts: Date.now(),
    })
    while (hazardZones.length > 50) hazardZones.shift()
  }

  // ── Event handlers ───────────────────────────────────────────────────────────

  function onEntityHurt(entity) {
    if (entity !== bot.entity) return
    const evt = captureDamageEvent()
    if (!evt) return
    damageWindow.push(evt)
    log.trace('damage_raw', {
      hp: evt.hp,
      player: evt.nearestPlayer?.name || null,
      mob: evt.nearestHostileMob?.name || null,
      hazard: evt.hazard?.name || null,
      inLava: evt.inLava,
    })
  }

  function onHealthUpdate() {
    const hp = safeHp()
    if (hp == null) return
    const prev = prevHp ?? hp
    prevHp = hp

    const sharpDrop = (prev - hp) >= 2
    const critical  = hp <= 4

    if ((sharpDrop || critical) && (!criticalHpFlag || criticalHpFlag.at < Date.now() - 500)) {
      criticalHpFlag = { at: Date.now(), hp }
      log.warn('critical_hp_queued', { hp, prev, sharpDrop, critical })
    }
  }

  // Discard damage events that refer to a stale world (post-respawn / post-teleport).
  function flushDamageState() {
    damageWindow.length = 0
    damageState = 'safe'
    criticalHpFlag = null
    prevHp = null
    lastReactionHp = null
    lastForwardAtByType.clear()
  }

  // ── Wire up ──────────────────────────────────────────────────────────────────
  bot.on('entityHurt', onEntityHurt)
  bot.on('health', onHealthUpdate)
  const interval = setInterval(processDamageWindow, 500)

  return {
    flushDamageState,
    getDamageState:      () => damageState,
    getDamageWindowSize: () => damageWindow.length,
    getLastReactionAt:   () => lastReactionAt,
    getHazardZonesCount: () => hazardZones.length,
    getCooldowns: () => ({
      hitChat:      0,
      counterPunch: 0,
      reaction:     Math.max(0, REACTION_COOLDOWN_MS - (Date.now() - lastReactionAt)),
    }),
    REACTION_COOLDOWN_MS,
    _interval: interval,
  }
}

module.exports.REACTION_COOLDOWN_MS = REACTION_COOLDOWN_MS
