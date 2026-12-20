# solve_env.sh: source it, then call solve_env_off (no BOLT_ variable: the CPU path) or solve_env_final (the earlier device path's final
# configuration of docs/solve_gpu.md, with the switches its program needs besides those the document names; see the report).
solve_env_off() {
    local v
    for v in $(env | sed -n 's/^\(BOLT_[A-Za-z0-9_]*\)=.*/\1/p'); do unset "$v"; done
}
# The document's table, in its order.
solve_env_doc() {
    export BOLT_KEPT_SWEEP=1 BOLT_KEPT_SWEEP_KINDS=1 BOLT_KEPT_SWEEP_GRAPH=1 BOLT_KEPT_SWEEP_WARP=1 BOLT_KEPT_SWEEP_FRONTIER=1 BOLT_KEPT_LOCATE_GRID=1
    export BOLT_KEPT_ROULETTE=1 BOLT_KEPT_SWEEP_DEVICE_SHARES=1 BOLT_KEPT_PACKED_ROUTE=1 BOLT_KEPT_ENTER_INTERIOR=1
    export BOLT_KEPT_SCENE=1 BOLT_DEPOSIT_WIRE=1 BOLT_KEPT_T1=1
    export BOLT_KEPT_SWEEP_T3=1 BOLT_KEPT_SWEEP_DEVICE_T3=1 BOLT_KEPT_T3_PATCH_DEVICE=1 BOLT_KEPT_T3_PINNED=0 BOLT_KEPT_T3_LATE_PATCH=1 BOLT_KEPT_T3_DIRECT=1
    export BOLT_OPERATOR_WIRE=1 BOLT_MOMENT_LAYOUT=parallel BOLT_LOOP_COLOUR=1 BOLT_CORRECTION_FULL=0 BOLT_CORRECTION_FUSE=1
}
# What scope_replay.cpp itself requires for its resident branch (found by reading its checks), beside the document's table.
solve_env_program() {
    export BOLT_GPU_SOLVE=1 BOLT_GPU_STREAM_UPLOAD=1 BOLT_GPU_SOLVE_EXACT=0 BOLT_SCOPE_FIXED=1 BOLT_SCOPE_FIELD=1 BOLT_FIELD_DEVICE_ONLY=1
    export BOLT_GPU_RAW_CSR=1 BOLT_KEPT4_DEVICE_G=1 BOLT_GPU_CHANNELS=1 BOLT_KEPT4_PROJECT=1 BOLT_FIELD_MOMENTS=1 BOLT_DEVICE_MOMENTS=1
    export BOLT_GPU_STAGE_B=1 BOLT_GPU_STAGE_H=1 BOLT_GPU_DEPOSIT=1 BOLT_GPU_KEPT3=1 BOLT_GPU_KEPT4=1 BOLT_GPU_ROUND_PACK=6 BOLT_ANSWER_LAW=1 BOLT_ANSWER_PIECES=1
}
solve_env_final() { solve_env_doc; solve_env_program; }
# The same without the two switches the colour loop needs (BOLT_LOOP_COLOUR and the packed rounds, which refuse more than 524288 entries): for scenes the final one refuses.
solve_env_nocolour() { solve_env_final; unset BOLT_LOOP_COLOUR BOLT_GPU_ROUND_PACK; }
# "Faithful": what only moves where or how fast stays on; what changes the mathematics is what the CPU does: its cut of a walk (no roulette),
# plain rounds in the CPU's order to its stopping rule (no colour loop, no packed operands, no fixed count), the corrections of its order, each decided
# on the whole field (BOLT_FIELD_STOP is the earlier device path's rule re-made on the device, see solve2 in the report).
solve_env_faithful() { solve_env_final; unset BOLT_LOOP_COLOUR BOLT_GPU_ROUND_PACK; export BOLT_KEPT_ROULETTE=0 BOLT_FIELD_STOP=1 BOLT_CORRECTION_FULL=1; }
# "Middle": the faithful rounds and correction (the CPU's stop rule and order, plain rounds) with the device's own cut of a walk (the roulette on): what the CPU's decision costs without what the CPU's G costs.
solve_env_middle() { solve_env_faithful; export BOLT_KEPT_ROULETTE=1; }
