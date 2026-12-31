// The active tile list of this invocation's member (active_tile_index.wgsl),
// read by the tiled grid passes: one workgroup per entry, the member in the
// workgroup z coordinate. The dispatch covers the longest list of the
// ensemble, so the workgroups beyond the member's count have no tile.
// Pure library module: the importing shader declares
// active_tiles: array<u32> and imports active_tile_index.wgsl.

// number of active tiles of this invocation's member
fn active_tile_count() -> u32 {
    return active_tiles[active_tile_list()];
}

// grid cell of invocation `local` in the workgroup of tile list entry `entry`;
// cells beyond the grid edge belong to partial edge tiles
fn active_tile_cell(entry: u32, local: vec2u) -> vec2u {
    return tile_coordinates(active_tile(entry)) * WG_SIZE_2D + local;
}

// tile index of tile list entry `entry`
fn active_tile(entry: u32) -> u32 {
    return active_tiles[active_tile_list() + 1u + entry];
}
