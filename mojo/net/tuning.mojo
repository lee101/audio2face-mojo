# Kernel tuning parameters (written by mojo_torch.autotune).
# autotuned: median_ms 2.7300 ms over 10 candidates
comptime MM_MR = 6  # rows of A per GEMM micro-tile
comptime MM_NV = 2  # SIMD vectors of B/C columns per GEMM micro-tile
comptime MV_NV = 8  # SIMD vectors per tile for single-row (mat-vec) GEMMs
