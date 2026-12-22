# Omarchy Local AI Registry Blueprint — NemoChonk-5070

Target repo: `sybil-solutions/local-ai-registry` (read-only while preparing this blueprint; do not open an external PR without explicit approval).
Local reference checkout: `/home/ilyaas/workspace/github.com/sybil-solutions/local-ai-registry`.

---

## 1. Authoritative V3 Qualification Evidence (2/2 Consecutive `SAFE`, Commit `5bfb9fe`)

Both consecutive passes gated clean code commit **`5bfb9fe`** on **Siphon-5090 V3** (`hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@b5225c1157437243c7ddb0229397bdb64191416f`) with `RAM_GB=7.5`, `NEEDS_HOST_RAM_GB=12.0`, `NEEDS_DISK_GB=60.37`, `SERVE_FLAGS="--mtp --imma-prefill"` (`--dynamic-topk` off = 100% lossless decode, default 1,024 MiB prefix cache, 0 register spills across all 7 cubins / 140 functions, 180/180 workspace tests, 0 Clippy warnings).

- **Host pin (both passes)**: `nemochonk-nano-siphon-5090-128k@413fd9c74d9a`
- **`launch_sha256` (both passes)**: `82cfe4eb5a015f20ae7cb38f3b405bdf362a26b13b4aba92c477acff8bf3d353`
- **Floors**: free VRAM `>= 1,024 MiB`, `MemAvailable >= 4,096 MiB` (0.5 s watchdog, `watchdog_killed=no`)

### Pass 1 (`SAFE`) — `scripts/omarchy-runs/20261222T041645Z`
- **Gates**: `{'load': True, 'chat': True, 'reasoning': True, 'tools': True, 'context': True, 'speed': True}` — **6/6 PASS**
- **Context gate**: `87,244` tokens in `14.1 s` (**`6,188 tok/s`**), needle `"58213"` exact
- **Speed gate**: **`51.9 tok/s`** (30 s window); `6,627` tokens in `125.6 s` (**`52.8 tok/s`** whole answer), `counted=tokenizer`
- **Headroom**: VRAM peak `10,329 MiB`, **min_free `1,498 MiB`** (`+474 MiB` above floor); `MemAvailable` before `17,876 MiB`, **min `9,542 MiB`** (`+5,446 MiB` above floor, drop `8.14 GiB`); **`floor_verdict=SAFE`**
- **Recipe (520 bytes)**:
```json
{"model":"nemochonk-nano-siphon-5090","weights":"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@b5225c1157437243c7ddb0229397bdb64191416f","engine":"nemochonk-nano-siphon-5090-128k@413fd9c74d9a","set":{},"card":"rtx-5070-12gb","proof":[{"at":"2026-12-22","on":"owner","gpu":"RTX 5070","launch_sha256":"82cfe4eb5a015f20ae7cb38f3b405bdf362a26b13b4aba92c477acff8bf3d353","gates":"load chat reasoning tools context speed","tps":51.9,"prefill":6188,"served":"nemochonk-nano-95b-a7b-siphon-5090","log":"sha256:90897f2c03aa6997"}]}
```
- **Run evidence**: `rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261222T041928.json`

### Pass 2 (`SAFE`, authoritative PR recipe) — `scripts/omarchy-runs/20261222T041932Z`
- **Gates**: `{'load': True, 'chat': True, 'reasoning': True, 'tools': True, 'context': True, 'speed': True}` — **6/6 PASS**
- **Context gate**: `87,244` tokens in `11.9 s` (**`7,331 tok/s`**), needle `"58213"` exact
- **Speed gate**: **`48.7 tok/s`** (30 s window); `5,909` tokens in `108.4 s` (**`54.5 tok/s`** whole answer), `counted=tokenizer`
- **Headroom**: VRAM peak `10,329 MiB`, **min_free `1,498 MiB`** (`+474 MiB` above floor, identical to Pass 1); `MemAvailable` before `19,593 MiB`, **min `10,198 MiB`** (`+6,102 MiB` above floor, drop `9.17 GiB`); **`floor_verdict=SAFE`**
- **Recipe (520 bytes)**:
```json
{"model":"nemochonk-nano-siphon-5090","weights":"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@b5225c1157437243c7ddb0229397bdb64191416f","engine":"nemochonk-nano-siphon-5090-128k@413fd9c74d9a","set":{},"card":"rtx-5070-12gb","proof":[{"at":"2026-12-22","on":"owner","gpu":"RTX 5070","launch_sha256":"82cfe4eb5a015f20ae7cb38f3b405bdf362a26b13b4aba92c477acff8bf3d353","gates":"load chat reasoning tools context speed","tps":48.7,"prefill":7331,"served":"nemochonk-nano-95b-a7b-siphon-5090","log":"sha256:40b0189250ef72d0"}]}
```
- **Run evidence**: `rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261222T042148.json`

*(Additional V3 `SAFE` pass `20261222T041142Z`: 6/6 PASS, `62.5 tok/s` decode / `5,288 tok/s` cold prefill, `1,496 MiB` free VRAM. Superseded V1 `8d90b7b0` 2/2 proof on `4e98434`: `20261222T013701Z` `65.7 tok/s` decode / `7,331 tok/s` prefill, `SAFE`.)*

---

## 2. Exact Registry Entries (When Ready to Open PR)

### 2.1 `registry/models.json`

Add model `"nemochonk-nano-siphon-5090"` (distinct from official vision-enabled `nemochonk-nano` because Siphon-5090 is text-only):

```json
"nemochonk-nano-siphon-5090": {
  "family": "mistral",
  "name": "NemoChonk-Nano-95B-A7B-Siphon-5090",
  "released": "2026-12-18",
  "reasoning": true,
  "vision": false,
  "about": "hxyulin's text-only Siphon-5090 V3 quantization of Mistral's NemoChonk-Nano-95B-A7B (95B total / 7B active hybrid GDP/DSA MoE): AbsVQ-4D/8D-256 routed experts, INT8 dense base, embedded MTP, 128K context on one 12 GB RTX 5070 via a 3-tier VRAM / pinned DDR5 / io_uring NVMe expert store.",
  "good_for": "Long-context reasoning, coding, and tool calling on a 12 GB desktop GPU with 32 GB system RAM",
  "hf": "hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090",
  "logo": "hf"
}
```

Add build to `"builds"`:

```json
"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@b5225c1157437243c7ddb0229397bdb64191416f": {
  "format": "safetensors · AbsVQ-4D/8D-256 + INT8 (Siphon-5090 V3, text-only, built-in MTP)",
  "size_gb": 33.49
}
```

### 2.2 `registry/launches/nemochonk-nano-siphon-5090-128k.json`

Copy verbatim from `scripts/omarchy-runs/20261222T041932Z/launch.json` (so `launch_sha256` matches `82cfe4eb5a015f20ae7cb38f3b405bdf362a26b13b4aba92c477acff8bf3d353` byte-for-byte). Note that `nemochonk serve` auto-packs `experts.nchk` on first launch if missing (`needs.disk_gb: 60.37`, `needs.host_ram_gb: 12.0`, `fast_storage: "nvme"`).

### 2.3 `registry/recipes/nvidia/rtx-5070-12gb/nemochonk-nano-siphon-5090.nemochonk.128k.json` & `lab/runs/`

Copy `scripts/omarchy-runs/20261222T041932Z/recipe.json` (520 bytes `<= 1,024 B`) and `scripts/omarchy-runs/20261222T041932Z/rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261222T042148.json` unmodified, then run `make && make check` inside the registry checkout before opening the PR.

---

## 3. Reproducing the Gate Run Locally

```bash
MODEL_DIR=/path/to/nemochonk-nano-siphon-5090-v3-b5225c11 \
MODEL_REL=models/nemochonk-nano-siphon-5090-v3-b5225c11 \
WEIGHTS=hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@b5225c1157437243c7ddb0229397bdb64191416f \
RAM_GB=7.5 NEEDS_HOST_RAM_GB=12.0 NEEDS_DISK_GB=60.37 \
SERVE_FLAGS="--mtp --imma-prefill" \
bash scripts/run-omarchy-gates.sh
```
