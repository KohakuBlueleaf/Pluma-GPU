// The registers a thread of a kernel may use, for the kernels whose occupancy the registers hold. A build gives a kernel's cap with -DBCU_REGS_<KERNEL>=N (0: none, the
// compiler's own count). With 65,536 registers an SM and blocks of 128 threads: 168 registers 3 blocks, 128 4, 96 5, 80 6, 72 7, 64 8. The sweep (3090, Ray g = 4 and Flight g = 1,
// reading_room, workshop, arcade): every cap that gives a block more spills (read_kernel at 80, prepare at 80, spawn_event at 168, spawn_lattice at 128, plain_tile and plain_small
// at 128), and the spills cost the kernels time or gain under 2 %: they stay as the compiler has them (0). prepare_kernel at 96 (103 without) has no spill and a block more: kept.
#pragma once

#ifndef BCU_REGS_READ
#define BCU_REGS_READ 0
#endif
#ifndef BCU_REGS_PREPARE
#define BCU_REGS_PREPARE 96
#endif
#ifndef BCU_REGS_SPAWN_EVENT
#define BCU_REGS_SPAWN_EVENT 0
#endif
#ifndef BCU_REGS_SPAWN_LATTICE
#define BCU_REGS_SPAWN_LATTICE 0
#endif
#ifndef BCU_REGS_PLAIN_TILE
#define BCU_REGS_PLAIN_TILE 0
#endif
#ifndef BCU_REGS_PLAIN_SMALL
#define BCU_REGS_PLAIN_SMALL 0
#endif

#if BCU_REGS_READ > 0
#define BCU_CAP_READ __maxnreg__(BCU_REGS_READ)
#else
#define BCU_CAP_READ
#endif
#if BCU_REGS_PREPARE > 0
#define BCU_CAP_PREPARE __maxnreg__(BCU_REGS_PREPARE)
#else
#define BCU_CAP_PREPARE
#endif
#if BCU_REGS_SPAWN_EVENT > 0
#define BCU_CAP_SPAWN_EVENT __maxnreg__(BCU_REGS_SPAWN_EVENT)
#else
#define BCU_CAP_SPAWN_EVENT
#endif
#if BCU_REGS_SPAWN_LATTICE > 0
#define BCU_CAP_SPAWN_LATTICE __maxnreg__(BCU_REGS_SPAWN_LATTICE)
#else
#define BCU_CAP_SPAWN_LATTICE
#endif
// (a kernel has a cap or a launch bound, not both: the tile kernel's launch bound of its block is the cap's block too)
#if BCU_REGS_PLAIN_TILE > 0
#define BCU_CAP_PLAIN_TILE __maxnreg__(BCU_REGS_PLAIN_TILE)
#else
#define BCU_CAP_PLAIN_TILE __launch_bounds__(TILE_BLOCK)
#endif
#if BCU_REGS_PLAIN_SMALL > 0
#define BCU_CAP_PLAIN_SMALL __maxnreg__(BCU_REGS_PLAIN_SMALL)
#else
#define BCU_CAP_PLAIN_SMALL
#endif
