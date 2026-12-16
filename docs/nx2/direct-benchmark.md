# Compare Standard and Direct NVN

Use one optimized executable. Record its revision and SHA-256, game version, driver, display
state, present mode, caps, resolution and shader settings. Leave guest speed unchanged.

1. Use separate portable profiles for each title and renderer. Start with empty shader and
   pipeline caches. For a warm repeat, keep only that arm's caches from its cold run. Keep the
   driver disk cache policy the same. Never copy caches from a different machine or build.
2. Start the game with `EDEN_NX2_DEBUG_SERVER=127.0.0.1:6545` and
   `EDEN_NX2_PRESENT_TIMINGS=1`. Set `EDEN_NX2_NVN_DIRECT=0` for Standard or `1` for Direct.
   Alternate launches. Disable asynchronous shader skipping in both test profiles when
   comparing complete draws. Reject fallback: `status` says Vulkan for both. Check the
   selected renderer in the log and require `NVN direct: first replay image` for Direct.
3. Use the same [input sequence](debug-mcp.md) and warm-up in each launch. Check that the
   display is awake. Capture the same gameplay scene outside the timing window. Discard runs
   with different positions, loading screens, missing geometry or a display state change.
4. With the game running, collect one uninterrupted window:

   ```sh
   python3 -I tools/nx2/present_bench.py --seconds 24 --refresh-hz 60
   ```

`presents_per_s` divides the guest counter change by the client clock. `interval_fps` uses
all complete server-side intervals, not just the last 120 returned in `intervals_ms`.
The client includes request overhead and both window edges. A long stall at an edge can
separate the rates. `refresh_hz` labels the histogram; it does not set a cap.

Check `Present timings` over 300 host frames in one swapchain generation. Acquisition includes
the swapchain lock. Image reuse includes scheduler pacing. Queue lock covers the swapchain and
submission locks. Present measures the queue call, not time on screen. If display waits or
the configured cap govern both runs, compare stalls but do not claim a throughput gain.

For pipeline attribution, set `DM_VK_PSO_TIMINGS=1` before launching Direct. Compare compute
module fingerprints as well as program keys: speculative translation has no live bindings.
Zero means no raw module fingerprint. Cache feedback describes the application pipeline cache,
not the driver's private cache. Graphics state hashes exclude shader pointers. Build times can
overlap across workers. Never add their sum to frame times. Use `DM_VK_PROF=1` for a separate
draw breakdown. These are host durations; use GPU timestamps to measure GPU execution.

## Compare GPU work in a separate diagnostic run

Keep the time trial uninstrumented. In the same stationary view, collect several samples:

- Standard: `EDEN_DKB_FRAME_TRACE=1` logs `DKB gpu_frame`, `gpu_passes` and the 16
  most expensive `gpu_pass` intervals. Each interval can include dispatches since the
  previous pass. If the viewport is in doubt, `EDEN_NX2_RENDER_TRACE=1` with
  `Render.Vulkan:Debug` also reports targets, viewport transforms and scissors on sampled
  frames. A framebuffer's allocated size alone does not establish the scene resolution.
- Direct: `DM_VK_GPUPROF=120` samples a replay frame every 120 guest frames when the
  previous sample has completed. `DM_VK_GPUPROF_LIST=1` adds all steps in recording order.
  Check `gpu prof: frame` and its steps. Graphics passes list the render area, attachments,
  queue, first viewport (negative height is normal), scissor and first pre-raster and
  fragment shader keys. Dispatches identify the program and grid; for indirect dispatches
  the recorded arguments are not the GPU-resolved counts. Discard full or unavailable
  samples. The profiler disables the encoder on sampled submissions and timestamps
  barrier intervals. Different queues can overlap; their sum is not frame latency.

Compare scene depth and colour passes, then the final upscale, UI and presentation.
Do not equate shader keys across backends or compare raw pass counts as identical units.
For [Ocarina](../native-dlss-replacement.md#ocarina-of-time), retain the main build ID,
the **Max Resolution** patch application or skip line, console mode, AA and temporal
replacement settings and the observed output pass. A 2560×1440 handheld output can
contain a 1920×1080 scene or a smaller dynamic-resolution scene.
