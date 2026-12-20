// Marking of the active tiles (active_tiles.wgsl) around particle positions,
// shared by mark_active_tiles and g2p_3d_mark. Every particle flags the tiles
// within TILE_MARK_RADIUS cells of its cell as holding particles. A particle
// deposits on the nodes of cells c-1..c+1 and gathers from them, so the radius
// of 2 leaves a cell of margin. The flag is a plain store of 1, no
// read-modify-write, as most particles share their tiles.
// Every ensemble member has its own 2 * number_of_tiles() flags in tile_flags
// ([0, tiles) this step, [tiles, 2 tiles) the last step) and its own tile list
// in active_tiles (active_tile_index.wgsl).
// Pure library module: the importing shader declares tile_flags and
// active_tiles (both array<atomic<u32>>) and the WG_SIZE_1D override, and
// imports constants.wgsl, sim_settings.wgsl, sim_info.wgsl and
// active_tile_index.wgsl.

const TILE_MARK_RADIUS: i32 = 2;
// Neighbouring particles mostly share their tiles, and thousands of threads
// storing to the same few flags serialize. Each workgroup therefore collects
// its tiles in a small hash set first; only the thread that adds a tile
// stores its flag.
const TILE_SET_SIZE: u32 = 128u;
const NO_TILE: u32 = 0xFFFFFFFFu;

var<workgroup> tile_set: array<atomic<u32>, TILE_SET_SIZE>;

// first tile flag of this invocation's member
fn member_tile_flags() -> u32 {
    return member * 2u * number_of_tiles();
}

// Starts the tile lists of the next step, as the indirect dispatches of this
// step have read them: invocation `local` 0 of every member zeroes the
// member's tile count, that of member 0 also the dispatch width x, which
// build_active_tiles raises to the longest list again.
fn restart_tile_lists(local: u32) {
    if local == 0u {
        atomicStore(&active_tiles[active_tile_list()], 0u);
        if member == 0u {
            atomicStore(&active_tiles[0], 0u);
        }
    }
}

// Empties the workgroup's tile set; a workgroupBarrier must follow before
// the first mark_particle_tiles.
fn clear_tile_set(li: u32) {
    for (var slot = li; slot < TILE_SET_SIZE; slot += WG_SIZE_1D) {
        atomicStore(&tile_set[slot], NO_TILE);
    }
}

// Flags the tiles around `position`; NaN positions (terminally stopped
// particles) deposit nothing and flag none.
fn mark_particle_tiles(position: vec2f) {
    if !all(position == position) {
        return;
    }
    let shape = vec2i(sim_settings.grid_shape);
    let cell = vec2i(floor(position / sim_settings.cell_size));
    let low = clamp(cell - vec2i(TILE_MARK_RADIUS), vec2i(0), shape - vec2i(1));
    let high = clamp(cell + vec2i(TILE_MARK_RADIUS), vec2i(0), shape - vec2i(1));
    let first = vec2u(low) / WG_SIZE_2D;
    let last = vec2u(high) / WG_SIZE_2D;
    let per_row = active_tiles_per_row();
    let flags = member_tile_flags();
    for (var y = first.y; y <= last.y; y++) {
        for (var x = first.x; x <= last.x; x++) {
            let tile = y * per_row + x;
            if add_to_tile_set(tile) {
                atomicStore(&tile_flags[flags + tile], 1u);
            }
        }
    }
}

// Adds `tile` to the workgroup's tile set; false if it was there already.
// A full set (more distinct tiles than slots) reports every tile as new.
fn add_to_tile_set(tile: u32) -> bool {
    var slot = (tile * 2654435761u) % TILE_SET_SIZE;
    for (var probe = 0u; probe < 2u * TILE_SET_SIZE; probe++) {
        let current = atomicLoad(&tile_set[slot]);
        if current == tile {
            return false;
        }
        if current == NO_TILE {
            let result = atomicCompareExchangeWeak(&tile_set[slot], NO_TILE, tile);
            if result.exchanged {
                return true;
            }
            if result.old_value == tile {
                return false;
            }
            // a spurious failure retries the slot; another tile moves on
            if result.old_value == NO_TILE {
                continue;
            }
        }
        slot = (slot + 1u) % TILE_SET_SIZE;
    }
    return true;
}
