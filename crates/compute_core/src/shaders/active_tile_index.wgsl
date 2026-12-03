// Active tiles: the grid passes of the DAMPM global model run only on the
// WG_SIZE_2D x WG_SIZE_2D tiles that hold particles
// (or held them in the last step), one workgroup per entry of active_tiles,
// dispatched indirectly with the tile count that active_tiles.wgsl builds.
// Pure library module: the importing shader declares active_tiles and imports
// constants.wgsl and sim_settings.wgsl.

// tiles per grid row
fn active_tiles_per_row() -> u32 {
    return (sim_settings.grid_shape.x + WG_SIZE_2D - 1u) / WG_SIZE_2D;
}

// number of tiles of the grid
fn number_of_tiles() -> u32 {
    let rows = (sim_settings.grid_shape.y + WG_SIZE_2D - 1u) / WG_SIZE_2D;
    return active_tiles_per_row() * rows;
}

// tile coordinates of the tile index `tile`
fn tile_coordinates(tile: u32) -> vec2u {
    let per_row = active_tiles_per_row();
    return vec2u(tile % per_row, tile / per_row);
}

// grid cell of invocation `local` in the workgroup of active tile entry
// `workgroup`; cells beyond the grid edge belong to partial edge tiles
fn active_tile_cell(workgroup: u32, local: vec2u) -> vec2u {
    return tile_coordinates(active_tiles[workgroup]) * WG_SIZE_2D + local;
}
