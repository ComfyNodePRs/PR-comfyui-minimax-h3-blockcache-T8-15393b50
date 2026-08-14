# MiniMax H3 Block Cache r01

This release branch provides `MiniMaxH3BlockCacheT8` with probe-prefix acceptance and finite-safe FL2VA/Ref2VA scoring.

- Upstream: <https://github.com/T8mars/comfyui-minimax-h3-blockcache-T8>
- Pinned base: `3cd968f11a0b717683b6abb0477c43fe175cb608`
- Validated stack: Linux, ComfyUI 0.32.0, comfy-kitchen 0.2.31, RX 7900 XTX/gfx1100
- Ref2VA policy: compare jointly finite probe positions; changed non-finite masks or no jointly finite values force a full model refresh
- Release-kit SHA-256: `855d84f5532484fa2c209c25f593d428cc310700e5d00f88aa0b1d5e9831d78c`

The node is approximate and explicitly opt-in. Other GPUs and ComfyUI versions are unvalidated. The upstream repository does not currently declare a software license; this fork does not add or imply one.
