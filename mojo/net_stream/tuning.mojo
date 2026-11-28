# Kernel tuning parameters (written by mojo_torch.autotune).
# autotuned: median_ms 0.5150 ms over 10 candidates
comptime MM_MR = 2  # rows of A per GEMM micro-tile
comptime MM_NV = 4  # SIMD vectors of B/C columns per GEMM micro-tile
comptime MV_NV = 2  # SIMD vectors per tile for single-row (mat-vec) GEMMs
