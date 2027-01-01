// state.js — Grounded State Builder
// ONLY returns facts verifiable from bot APIs. No inference. No assumptions.

const SCAN_TYPES = [
  'oak_log','birch_log','spruce_log','jungle_log','acacia_log','dark_oak_log','mangrove_log','cherry_log',
  'sand','gravel','stone','cobblestone','iron_ore','deepslate_iron_ore','coal_ore','gold_ore','diamond_ore',
  'water','crafting_table','furnace','chest','dirt','grass_block',
]

const HOSTILE_MOB_NAMES = new Set([
  'zombie','skeleton','creeper','spider','cave_spider','witch','phantom','drowned','husk','stray',
  'pillager','evoker','vex','vindicator','slime','magma_cube','silverfish','endermite',
  'guardian','elder_guardian','warden','hoglin','piglin_brute','zoglin','blaze','ghast',
  'ravager','shulker','zombified_piglin','enderman',
])

function isValidVec(v) {
  return v != null &&
    typeof v.x === 'number' && Number.isFinite(v.x) &&
    typeof v.y === 'number' && Number.isFinite(v.y) &&
    typeof v.z === 'number' && Number.isFinite(v.z)
}

function buildGroundedState(bot, state, memory, anger = new Map(), perception = null, runtime = {}) {
  const rawPos = bot.entity?.position
  const posValid = isValidVec(rawPos)
  const pos = posValid ? rawPos : null

  // REAL inventory — aggregated by item name, sorted by count desc, up to 64 unique items
  const itemTotals = new Map()
  let inventoryTotalItems = 0
  const rawItems = bot.inventory?.items ? bot.inventory.items() : []
  for (const item of rawItems) {
    if (!item?.name || !item.count) continue
    itemTotals.set(item.name, (itemTotals.get(item.name) || 0) + item.count)
    inventoryTotalItems += item.count
  }
  const inventory = Array.from(itemTotals.entries())
    .sort((a, b) => b[1] - a[1])
    .slice(0, 64)
    .map(([name, count]) => `${name}x${count}`)

  // REAL nearby blocks — count per type and nearest distance within 20 blocks
  const nearbyBlocks = []
  const nearbyBlockCounts = {}
  if (pos && bot.registry?.blocksByName) {
    const useFindBlocks = typeof bot.findBlocks === 'function'
    const useFindBlock  = typeof bot.findBlock === 'function'
    for (const typeName of SCAN_TYPES) {
      const id = bot.registry.blocksByName[typeName]?.id
      if (!id) continue
      if (useFindBlocks) {
        const positions = bot.findBlocks({ matching: [id], maxDistance: 20, count: 64 })
        if (positions && positions.length > 0) {
          let minDist = Infinity
          for (const bp of positions) {
            if (!isValidVec(bp)) continue
            const d = bp.distanceTo(pos)
            if (d < minDist) minDist = d
          }
          if (Number.isFinite(minDist)) {
            nearbyBlockCounts[typeName] = positions.length
            nearbyBlocks.push({
              type: typeName,
              dist: Math.floor(minDist),
              count: positions.length,
            })
          }
        }
      } else if (useFindBlock) {
        const block = bot.findBlock({ matching: [id], maxDistance: 20 })
        if (block && isValidVec(block.position)) {
          nearbyBlockCounts[typeName] = 1
          nearbyBlocks.push({
            type: typeName,
            dist: Math.floor(block.position.distanceTo(pos)),
            count: 1,
          })
        }
      }
    }
    nearbyBlocks.sort((a, b) => a.dist - b.dist)
  }

  const allEntities = bot.entities ? Object.values(bot.entities) : []

  // REAL visible entities — only from bot.entities (include player usernames)
  const entities = pos
    ? allEntities
        .filter(e => e !== bot.entity && (e.name || e.username) && isValidVec(e.position) && e.position.distanceTo(pos) < 20)
        .sort((a, b) => a.position.distanceTo(pos) - b.position.distanceTo(pos))
        .slice(0, 8)
        .map(e => ({
          name: e.type === 'player' && e.username ? `player:${e.username}` : e.name,
          dist: Math.floor(e.position.distanceTo(pos)),
        }))
    : []

  // REAL hostile mobs — confirmed from bot.entities
  const hostileMobs = pos
    ? allEntities
        .filter(e => e !== bot.entity && e.name && HOSTILE_MOB_NAMES.has(e.name) && isValidVec(e.position) && e.position.distanceTo(pos) < 20)
        .sort((a, b) => a.position.distanceTo(pos) - b.position.distanceTo(pos))
        .slice(0, 5)
        .map(e => ({ name: e.name, dist: Math.floor(e.position.distanceTo(pos)) }))
    : []

  // REAL dropped items on ground — item entities from server
  const droppedItems = pos
    ? allEntities.filter(e =>
        (e.name === 'item' || (e.type === 'object' && e.objectType === 'Item')) &&
        isValidVec(e.position) &&
        e.position.distanceTo(pos) < 20
      )
    : []
  const droppedCount = droppedItems.length

  // Environmental perception — scan on demand; null if unavailable or errors
  let envScan = null
  if (perception) {
    try {
      envScan = perception.scan()
    } catch {
      envScan = null
    }
  }

  const hp = typeof bot.health === 'number' && Number.isFinite(bot.health) ? bot.health : null
  const food = typeof bot.food === 'number' && Number.isFinite(bot.food) ? bot.food : null
  const busy = Boolean(runtime.taskBusy ?? state.taskBusy)
  const currentTask = runtime.currentTask ?? state.currentTask ?? null
  const followTarget = state.followTarget || null

  const mood = runtime.moodStore?.getSnapshot?.() || {
    valence: 0,
    arousal: 0.25,
    energy: Math.min(1, Math.max(0, (hp != null ? hp / 20 : 1))),
    label: 'calm',
    flags: [],
  }
  const relationships = runtime.relationshipStore?.getAllForLLM?.(10) || {}
  const currentPlayer = runtime.currentPlayerName
    ? (runtime.relationshipStore?.getForLLM?.(runtime.currentPlayerName) || {
        username: runtime.currentPlayerName,
        trust: 0,
        respect: 0.5,
        tags: ['new_player'],
        recentNotes: [],
      })
    : null
  const novelty = runtime.noveltyStore?.getSnapshot?.() || { recentEvents: [] }
  const physicalReflexFlags = {
    inLava: Boolean(bot.entity?.isInLava),
    inWater: Boolean(bot.entity?.isInWater),
  }

  return {
    self: {
      hp,
      food,
      energy: Math.floor(state.energy ?? (hp != null ? (hp / 20) * 100 : 0)),
      hunger: Math.floor(state.hunger ?? (food != null ? (food / 20) * 100 : 0)),
      goal: state.goal,
      busy,
      currentTask,
      followTarget,
      posValid,
      pos: pos ? { x: Math.floor(pos.x), y: Math.floor(pos.y), z: Math.floor(pos.z) } : null,
    },
    busy,
    currentTask,
    followTarget,
    gameMode: bot.game?.gameMode ?? 'survival',
    inventory,
    inventoryTotalItems,
    nearbyBlocks,
    nearbyBlockCounts,
    entities,
    hostileMobs,
    droppedCount,
    anger: Array.from(anger.entries()).map(([name, rec]) => ({
      name,
      level: Number((rec.level ?? 0).toFixed(1)),
      count: rec.count || 0,
      reason: rec.reason || '',
    })),
    knownLocations: (memory?.locations || []).slice(-5).map(l => ({ name: l.name, pos: l.pos })),
    environment: envScan,
    mood,
    relationships,
    currentPlayer,
    novelty,
    physicalReflexFlags,
    allowChat: Boolean(runtime.allowChat),
  }
}

// One-line text summary (for logging/diagnostics)
function chatSummary(gs) {
  const parts = []
  if (gs.nearbyBlocks.length) {
    parts.push(gs.nearbyBlocks.slice(0, 3).map(b => `${b.type}@${b.dist}m`).join(', '))
  } else {
    parts.push('nothing notable nearby')
  }
  if (gs.hostileMobs.length) {
    parts.push(`HOSTILE: ${gs.hostileMobs.map(m => `${m.name}@${m.dist}m`).join(', ')}`)
  } else if (gs.entities.length) {
    parts.push(gs.entities.map(e => `${e.name}@${e.dist}m`).join(', '))
  }
  if (gs.droppedCount > 0) parts.push(`${gs.droppedCount} item(s) on ground`)
  return parts.join('; ')
}

module.exports = { buildGroundedState, chatSummary, HOSTILE_MOB_NAMES }
