# Omarchy Local AI registry contribution blueprint — NemoChonk-5070

Target repo: `sybil-solutions/local-ai-registry` (read-only while preparing this document).
Local reference checkout: `/home/ilyaas/workspace/github.com/sybil-solutions/local-ai-registry`.
I read `~/.agents/skills/local-ai-recipe-tuning/SKILL.md` and `reference/{bounty,registry,engines}.md`, inspected `lab/lab.py`, `lab/catalog.py`, `lab/export_plugin.py`, `lab/image_trust.py`, `Makefile`, `registry/models.json`, `registry/engines/`, `registry/launches/`, `registry/recipes/nvidia/rtx-5070-12gb/`, and checked remote branches/PRs with `gh`.

## 1. Findings: what already exists in the registry

| Subject | Status in `sybil-solutions/local-ai-registry` |
|---|---|
| `mistralai/NemoChonk-Nano-95B-A7B-Preview` | Model key **`nemochonk-nano` already exists** in `registry/models.json` (family `mistral`, released `2026-12-18`, reasoning true, vision true, `hf: mistralai/NemoChonk-Nano-95B-A7B-Preview`). Build `mistralai/NemoChonk-Nano-95B-A7B-Preview@734979ee6f2e51b194a223139ce58b00f7a6dde2` exists (`size_gb: 63.33`, format `safetensors · MXFP8 / MXFP4 experts (built-in MTP)`). |
| Existing Nano recipe | Only `registry/recipes/nvidia/rtx-pro-6000-blackwell-96gb/nemochonk-nano.vllm.1024k.2x.json` (merged PR #735) with launch `registry/launches/vllm-nemochonk-nano-1024k-2x.json` (2× RTX PRO 6000, 1024K, TP=2). No 5070 recipe exists. |
| `hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090` | **Not present** in main `models.json` (`models` or `builds`), `engines/`, `launches/`, or `recipes/`. No branch/PR/code hit for this repo or Siphon-5090 (`gh search code`, `gh pr list`, remote branches). Open NemoChonk PR #737 is NemoChonk-Flash-422B (RTX PRO 6000); open Siphon PR #567 is Inkling-2-Mini on RTX 5090. |
| Local Siphon-5090 weights | `/home/ilyaas/models/nemochonk-nano-siphon-5090-8d90b7b0`, HF revision `8d90b7b0b6c396599487fa00c046d01451cd57bf`. Raw checkpoint files: 33,263,098,204 bytes (33.26 GB); generated `experts.nchk`: 26,549,948,416 bytes (26.55 GB); full directory: 59,813,052,045 bytes (59.82 GB / 55.71 GiB). |
| Engine-served model id | `nemochonk-nano-95b-a7b-siphon-5090` is the actual `/v1/models` id returned by `ServeBackend` in `src/main.rs`. The registry model key can be the shorter `nemochonk-nano-siphon-5090` (as with official `nemochonk-nano` → served `nemochonk-nano`); the lab records the actual served id in `proof.served`. |
| Bounty note | Per `reference/bounty.md`, as of its 2026-10-12 snapshot only the Qwen3.8-Flash-Next lane is open, and qualifying formats are EXL3/NVFP4/TR3/AWQ-W4A16 (GGUF excluded). Siphon AbsVQ/INT8/MXFP4 is a normal registry contribution, not a bounty claim; do not present it as one. |

## 2. How `lab.py try --on endpoint` works (all 6 gates)

`python3 lab/lab.py try <repo>@<40hex> --model <model> --engine <engine-or-launch-id> --card <card> --on endpoint --endpoint http://127.0.0.1:<port> --gpu "<GPU name>"`

`cmd_try` validates the weights pin, loads the engine profile from `registry/engines/<name>.json` or frozen `registry/launches/<name>.json`, renders the launch (including host-pin hash), checks the KV floor (setups over 8 GB need `kv_tokens >= 131072`; for 128K `ctx × seqs + 1024 = 132096`, passes), then `gates(endpoint, launch)`:

1. **load**: `GET /v1/models`, takes `data[0].id` as `served`; must list within the server readiness window.
2. **chat**: POST `/v1/chat/completions`, `"Name three primary colors, comma separated."`, `temperature=0.6`; requires non-empty content and `finish_reason == "stop"`.
3. **reasoning**: POST `"What is 17 * 23? Reply with only the number."`; requires non-empty `message.reasoning_content` (or `reasoning`), an integer **`391`** in `message.content` on a word boundary, and no `<think>` in content.
4. **tools**: sends one `get_weather` function tool and `"What's the weather in Paris right now? Use the tool and repeat the code it gives you."`; requires `tool_calls[0].function.name == "get_weather"` with `arguments` JSON whose `city` contains `paris`. Then sends the assistant `tool_calls` message plus a `role: "tool"` message containing `{"city":"Paris","temp_c":17,"sky":"overcast","code":"<random>"}` and requires that random code in the second reply's `content`.
5. **context**: builds a filler prompt targeting `int(ctx * 0.85)` tokens (128K → ~111K), plants `"The access code for the vault is 58213."`, asks for the code; requires `"58213"` in content and `usage.prompt_tokens >= ctx * 0.6`.
6. **speed**: streams `"Write a detailed 600-word story about a lighthouse keeper."` (no token cap), measures tokens over the first 30 s after the first token using deltas' `reasoning_content`/`reasoning` + `content`; requires **>= 15.0 tok/s** and `counted == "tokenizer"` (not chars/4). `count()` calls `/v1/token/encode` with `{"text":...}` (fallbacks `/tokenize`, `/v1/tokenize`); our server implements `/v1/token/encode`, `/tokenize`, `/v1/tokenize`.

On all six pass, `lab.py try` writes one JSON run under `lab/runs/` (`<card>.<model>.<engine-id>.<ctx>k.<UTC>.json`, containing evidence and `proof.log` hash) and one compact recipe under `registry/recipes/<vendor>/<card>/<model>.<engine kind>.<ctx>k.json` with `proof` (including `at`, `on: "owner"`, `gpu`, `launch_sha256`, `gates: "load chat reasoning tools context speed"`, `tps`, `prefill`, `served`, `log: sha256:<16 hex>`). **Recipe files must be <= 1024 bytes** (`lab.MAX_RECIPE_BYTES`); re-gating appends proofs, so keep only the newest proof if needed.

## 3. How custom engines/host programs are registered

- **`registry/engines/*.json`** (template): pinned `image@sha256:<digest>` (or `build: {repo, commit, dockerfile}`), `entrypoint`, `args`, `env`, `port`, `shm`, `weights_at`, `config_at`, `config`, `defaults` substituted via `--set` (e.g. `tabbyapi-exl3`, `sglang`, `vllm`). Recipes reference `"<profile-id>@<image digest12>"`. Template profiles are for images with substitutable args; they require an image digest or build commit for pinning.
- **`registry/launches/*.json`** (frozen launch): exact image/digest (or `build`), `args`, `weights` (`repo`, `revision`, `at`, `layout`, optional `files`), `config`, `ctx`, `seqs`, `vision`, `cards`, `backend`, `needs`, `setup`, `source`, optional `plugin` block, optional `resources`/`prepare` typed contract. Recipes reference `"<launch-id>@<pin12>"`; for images `pin()` is image digest, for `build` it is commit, for `kind: host` it is sha256 of `{command, install, pip, env, port, weights, ctx, seqs, vision, wired_limit_reserve_mb, cards/machines if !=1, config text}`.
- **`kind: "host"` launches** (Strata, EXLAMAV3 host examples): `command` array, `install`, optional `pip`, `env`, `port`, `ctx`, `seqs`, `vision`, `backend`, `weights`, `setup`, `source`, `needs`. No Docker image. `lab.py check` requires `cards` integer >= 1 and `machines` present only if 1 is explicit or omitted; multi-machine host launches are rejected. Host launches are **excluded from plugin exports** (`export_plugin.exportable` returns false for `kind`, `machines`, `build`, or non-device `flags`), but they remain in `dist/catalog.json` and the SDK commands. `safe-gate.sh` refuses `kind: host`; run the host program manually/under a watchdog and use `--on endpoint`.
- **`needs`** (offload/host): validated by `check_needs` — must contain `host_ram_gb` (>0 number), `disk_gb` (>0 number), optional `fast_storage: "nvme"`, optional `cpus` (>0 int). `host_ram_gb` = measured largest `MemAvailable` drop across passing runs (not weight size; round up with documented headroom); `disk_gb` = weights + generated pack/scratch on disk; `fast_storage: "nvme"` when weights/packs are read at runtime.
- **Recipe path** is derived, never arbitrary: `registry/recipes/<card-vendor>/<card>/<model>.<engine-kind>.<ctx//1024>k[.<n>x].json`; `model` must exist in `models.json` `models` and `weights` must exist in `models.json` `builds` for plugin/SDK export. `engine` in the recipe is the profile/launch id plus pin digest (`<id>@<pin12>`; for host pins `pin()` of launch).
- **Container/image trust**: `lab/image_trust.py` verifies newly added `image@sha256` digests against an allow-list `BUILDERS` (approved repo/workflow/ref) or `OFFICIAL` list; `build` launches are exportable to SDK but excluded from plugin; arbitrary local images without trusted provenance are excluded by `export_plugin.NO_PROVENANCE`/image trust. Add an approved builder entry in the PR if introducing a new `ghcr.io/<owner>/<repo>` image (PR #735 added `vllm-nemochonk-sm12x` to the `sybil-solutions/local-ai-images` list).

## 4. Exact registry entries for NemoChonk-5070

### 4.1 `registry/models.json`

Recommended: add a distinct model key `nemochonk-nano-siphon-5090` because Siphon-5090 is a text-only quantized checkpoint (no vision tower), while the existing `nemochonk-nano` record describes the official vision-enabled Preview and is already tied to the merged vLLM 2×96GB recipe. Maintainers may instead prefer reusing `nemochonk-nano` with a new build (identical family/release/model page); if so, skip the new model record and adjust the recipe filename accordingly, but note the existing record has `"vision": true`.

Add to `"models"`:

```json
"nemochonk-nano-siphon-5090": {
  "family": "mistral",
  "name": "NemoChonk-Nano-95B-A7B-Siphon-5090",
  "released": "2026-12-18",
  "reasoning": true,
  "vision": false,
  "about": "hxyulin's text-only Siphon-5090 quantization of Mistral's NemoChonk-Nano-95B-A7B (95B total / 7B active hybrid GDP/DSA MoE): data-free AbsVQ-4D/8D routed experts (MXFP4 W1 on two MoE blocks), INT8 dense base, embedded MTP, 128K context on one 12 GB RTX 5070 via a 3-tier VRAM / pinned DDR5 / io_uring NVMe expert store.",
  "good_for": "Long-context reasoning, coding, and tool calling on a 12 GB desktop GPU with 32 GB system RAM",
  "hf": "hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090",
  "logo": "hf"
}
```

Add to `"builds"`:

```json
"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf": {
  "format": "safetensors · AbsVQ-4D/8D + INT8 + MXFP4 experts (text-only, built-in MTP)",
  "size_gb": 33.26
}
```

`size_gb` is the raw checkpoint size (33.26 GB). `needs.disk_gb` on the launch is larger because `nemochonk pack` generates `experts.nchk` (26.55 GB): total measured directory 59.82 GB.

### 4.2 `registry/launches/nemochonk-nano-siphon-5090-128k.json`

Use a frozen host launch (not a template engine profile): `nemochonk` is a host binary, and `kind: "host"` pins the launch via `pin()`'s command/install/weights/ctx hash. This exact JSON is what `scripts/run-omarchy-gates.sh` writes into its private shadow registry (with the repo commit filled in from `git rev-parse HEAD`):

```json
{
  "id": "nemochonk-nano-siphon-5090-128k",
  "kind": "host",
  "engine": "nemochonk",
  "about": "NemoChonk-Nano-95B-A7B-Siphon-5090 (text-only AbsVQ-4D/8D + INT8 dense base + MXFP4 W1 on blocks 13/14, embedded MTP) on one RTX 5070 12GB: 3-tier VRAM / pinned DDR5 / io_uring O_DIRECT NVMe expert store with a fixed VRAM slot indirection table, layer-ahead prefetch, Rust Tekken/Mistral-5 server.",
  "command": [
    "target/release/nemochonk",
    "serve",
    "--ctx",
    "131072",
    "--model-dir",
    "models/nemochonk-nano-siphon-5090-8d90b7b0",
    "--ram-gb",
    "7.5",
    "--mtp",
    "--host",
    "127.0.0.1",
    "--port",
    "8080",
    "--profile-path",
    "omarchy-hot_profile.bin"
  ],
  "install": "git clone https://github.com/IlyaasK/nemochonk-5070 nemochonk-repo && git -C nemochonk-repo checkout <FULL_COMMIT_SHA> && cargo build --release --manifest-path nemochonk-repo/Cargo.toml && mkdir -p target/release && ln -sf ../../nemochonk-repo/target/release/nemochonk target/release/nemochonk",
  "env": {},
  "port": 8080,
  "ctx": 131072,
  "seqs": 1,
  "vision": false,
  "backend": "nvidia",
  "weights": [
    {
      "repo": "hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090",
      "revision": "8d90b7b0b6c396599487fa00c046d01451cd57bf",
      "at": "models/nemochonk-nano-siphon-5090-8d90b7b0",
      "layout": "dir"
    }
  ],
  "source": "https://github.com/IlyaasK/nemochonk-5070/tree/<FULL_COMMIT_SHA>",
  "setup": "One RTX 5070 12GB (sm_120a, PCIe 5.0 x16), 32GB system RAM, local NVMe SSD. Weights are the text-only Siphon-5090 checkpoint. After downloading weights, build the expert pack on the host: target/release/nemochonk pack models/nemochonk-nano-siphon-5090-8d90b7b0 models/nemochonk-nano-siphon-5090-8d90b7b0/experts.nchk (~26.55 GB, counted in needs.disk_gb). Safety floors: >=1 GiB free VRAM and >=4 GiB MemAvailable at all times.",
  "needs": {
    "host_ram_gb": 10.0,
    "disk_gb": 59.82,
    "fast_storage": "nvme"
  }
}
```

Notes for reviewers:
- `needs.host_ram_gb` is **10.0** (measured candidates 8.23 / 7.93 GiB plus ~1.7 GiB headroom; matches the exact passing launch). Host `pin()` does **not** include `needs`, but `proof.launch_sha256` hashes the rendered launch including `needs`; keep the launch unchanged after the final gate run as registry rules require.
- The two final passing passes gated repo HEAD `afcb641aaa5afb6dd6151812a1627d9202e60b7d` (`run-info.txt`, `launch.json`) with the uncommitted Round 5 engine/store wiring compiled into the binary, and resolved launch SHA-256 `6f025aef074f52faa5741e89de3a0deff105d564f401b9aee46e53842098bec4` on both passes. When opening the registry PR from the final commit, replace `<FULL_COMMIT_SHA>` in `install`/`source` with the final commit hash (and re-gate if the launch hash must bind that commit).
- `--profile-path omarchy-hot_profile.bin` keeps adaptive hotness persistence out of the shared model directory; it is written in the launch working directory.
- The `install` string above creates a `target/release/nemochonk` symlink so the command is cwd-relative; `scripts/run-omarchy-gates.sh` reproduces this cwd/relative layout privately under `OUT_DIR/run-cwd` without touching the registry checkout.
- If maintainers prefer `--host 0.0.0.0` for host-launch parity with existing examples, that changes the host `pin()` hash: set `HOST=0.0.0.0` before gating and use the same command in the launch file; keep the endpoint `http://127.0.0.1:8080`.
- Generated `experts.nchk` must exist before `serve`; the SDK host steps currently run `install` before `weights` download, so the pack command is documented in `setup` (and must be run by the owner/user). If automation is wanted, either publish `experts.nchk` alongside the weights or add an auto-pack wrapper; do not hand-edit the launch after gating without re-gating.

### 4.3 `registry/recipes/nvidia/rtx-5070-12gb/nemochonk-nano-siphon-5090.nemochonk.128k.json`

**Do not hand-write this file.** `lab.py try --on endpoint` writes it only when all six gates pass, to the exact derived path above (`model` = `nemochonk-nano-siphon-5090`, engine kind = `nemochonk`, ctx = 131072 → `128k`). It will contain exactly the six top-level keys required by `lab.py check`:

```json
{"model":"nemochonk-nano-siphon-5090","weights":"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf","engine":"nemochonk-nano-siphon-5090-128k@<pin12>","set":{},"card":"rtx-5070-12gb","proof":[{"at":"YYYY-MM-DD","on":"owner","gpu":"RTX 5070","launch_sha256":"<64hex>","gates":"load chat reasoning tools context speed","tps":<measured>,"prefill":<measured>,"served":"nemochonk-nano-95b-a7b-siphon-5090","log":"sha256:<16hex>"}]}
```

The file must stay **<= 1024 bytes** (one compact proof entry; delete older proof entries if re-gating appends a second one). `lab.py try` writes the matching run evidence JSON under `lab/runs/`; copy that exact file into the registry as `lab/runs/rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.<UTC-timestamp>.json` so the recipe proof `log` sha256 prefix still matches its contents. `scripts/run-omarchy-gates.sh` keeps the original filename in `$OUT_DIR` (`gates-evidence.json` and `<basename>`), plus `launch.json`, `recipe.json`, `gates.log`, `serve.log`, `memory.csv`, `summary.txt`, and `registry-shadow/`.

### 4.4 Generated files to regenerate (in the PR)

Run in the registry checkout after adding `models.json`, launch, recipe, and run evidence:

```bash
make            # lab/catalog.py, lab/hardware.py, lab/export_plugin.py
make check      # CI-identical checks, see section 6
```

Commit the regenerated `dist/catalog.json`, `plugin/v2/recipes.json`, `plugin/v3/recipes.json` (and `dist/hardware.json` if `make` changed it; normally unchanged). Because the launch is `kind: host`, `dist/catalog.json` lists it for `rtx-5070-12gb`/SDK, while `plugin/v{2,3}/recipes.json` omit it (host programs are not run by the Omarchy plugin). `lab/image_trust.py` only matters for a new Docker image digest (no entry needed for `kind: host`).

## 5. Packaging options: host vs Docker vs template profile

| Option | Registry files | Plugin support | Pros / requirements |
|---|---|---|---|
| **A. Host launch (`kind: "host"`)** — recommended first PR | `registry/models.json` entry + build, `registry/launches/nemochonk-nano-siphon-5090-128k.json`, recipe + `lab/runs/` evidence, generated files | Excluded from plugin exports (`exportable` rejects `kind: host`), present in `dist/catalog.json` + Python/JS SDK commands; requires `needs.host_ram_gb/disk_gb/fast_storage` | No Docker image digest/attestation; directly matches host-side CUDA/io_uring/AVX2 requirements and local NVMe store. Needs a release binary/build step and `nemochonk pack` step documented in `setup`. |
| **B. Docker / container launch** | Image `@sha256:<64hex>` pinned in `registry/launches/<id>.json` (or `build: {repo, commit, dockerfile}`) + recipe; add builder to `lab/image_trust.py` `BUILDERS` if new trusted image repo | Exportable to Omarchy plugin if plain container, trusted image, no `build`/`flags` outside device flags; supports typed `resources`/`prepare` | Fully automatable in plugin/SDK and can include `prepare` op to run `nemochonk pack` and read-only verify in container; needs CUDA 13.x/runtime image, NVIDIA container runtime, `/dev/nvidia*`, weights mounted at `/models/...` with `experts.nchk` generated or pre-shipped, and a reproducible trusted image build. |
| **C. Template engine profile (`registry/engines/nemochonk.json`)** | Pinned image digest + `defaults`/args/config placeholders | Same as B if image trusted | Only worth it if a container image exists and multiple recipes vary `ctx`, `ram_gb`, etc. via `--set`; for the host binary use the frozen host launch because templates cannot pin a host command/install and `profile()` expects an image digest or build commit. |

For option B, the key container launch fields are `image` (pinned `ghcr.io/<owner>/<repo>:tag@sha256:<64hex>`), `backend: "nvidia"`, `port`, `entrypoint`, `args` (e.g. `["serve", "--ctx", "131072", "--model-dir", "/models/nemochonk-nano-siphon-5090-8d90b7b0", "--ram-gb", "10", "--mtp", "--prefetch-ahead", "--host", "0.0.0.0", "--port", "8080"]`), `weights` with `at: "/models/..."`, `needs`, and optionally `resources: {"memoryBytes": ..., "memorySwapBytes": ..., "memlockUnlimited": true, "ipcLock": true}` and `prepare: {"at": "/prepared/..." , "args": [...], "verifyArgs": [...], "gpu": false, "sizeGb": ...}` (typed launches require `proof.launch_sha256 == launch_hash(launch)`). Check `lab/export_plugin.py` `exportable/eligible` and `lab/image_trust.py` before choosing reviewer-facing plugin inclusion; a host path is the least risky path to a passing six-gate PR now.

## 6. Exact `make check` validation checklist

`Makefile`:

```make
all:
	python3 lab/catalog.py
	python3 lab/hardware.py
	python3 lab/export_plugin.py

check:
	python3 -m unittest discover -s lab
	python3 lab/lab.py check
	python3 lab/catalog.py --check
	python3 lab/hardware.py --check
	python3 lab/export_plugin.py --check
	sdk/test.sh
```

Checklist before opening the PR:

1. `registry/models.json` is valid JSON; new model key has required fields (`family` in `families`, `name`, `released`, `reasoning`, `vision`, `about`, `good_for`, `hf`, `logo`); `builds` has the exact `repo@40hex` key with positive `size_gb` and format; no duplicate existing keys.
2. `registry/launches/nemochonk-nano-siphon-5090-128k.json` renders with `python3 lab/lab.py render registry/recipes/nvidia/rtx-5070-12gb/nemochonk-nano-siphon-5090.nemochonk.128k.json`; `kind: host`, `cards` integer >=1, `machines` omitted (or 1), `needs` passes `check_needs` (`host_ram_gb > 0`, `disk_gb > 0`, `fast_storage` absent or `"nvme"`), host pin digest matches recipe `engine` ref (`<id>@<pin12>`).
3. `registry/recipes/nvidia/rtx-5070-12gb/nemochonk-nano-siphon-5090.nemochonk.128k.json` is generated by `lab.py try` (latest proof has all six gates `load chat reasoning tools context speed`, `tps >= 15`, actual `served` id), path matches `recipe_path()`, **file size <= 1024 bytes**, KV floor passes (`132096 >= 131072` for >8 GB setup), no stale extra proof entries.
4. Matching run evidence JSON is copied unmodified from the shadow `lab/runs/` path into `lab/runs/` (same basename and sha256 as proof `log`).
5. Run `make` (generates `dist/catalog.json`, `plugin/v2/recipes.json`, `plugin/v3/recipes.json`, `dist/hardware.json`) then `make check`; all unit tests, recipe check, generator checks, and `sdk/test.sh` must pass.
6. If any image digest was added (Docker option), add the approved builder entry to `lab/image_trust.py` if needed and run image trust verification; for `kind: host` no image trust entry is needed.
7. Open a fork branch and PR against `sybil-solutions/local-ai-registry` with: machine details (RTX 5070, PCIe generation/width, CPU, 32 GB RAM, NVMe, desktop VRAM during runs), recipe/engine/ctx/tps/prefill/VRAM peak/`needs.host_ram_gb` table, measured `summary.txt` peaks, and "what failed" runs with numbers. Confirm `git status` contains only intended registry files + generated outputs + run evidence.

## 7. Local gate run workflow (EXECUTED — two consecutive 6-gate SAFE passes; final evidence below)

`scripts/run-omarchy-gates.sh` was executed twice successfully with final defaults `RAM_GB=7.5`, `NEEDS_HOST_RAM_GB=10.0`, `SERVE_FLAGS="--mtp"`; the earlier "not yet executed" note is superseded by the final evidence section below. It:

- Preflights `nvidia-smi`, `curl`, `python3`, `awk`, `timeout`, `du`, registry checkout, model (`tekken.json`, `experts.nchk`), binary, and baseline floors (**free VRAM >= 1024 MiB, MemAvailable >= 4096 MiB**); refuses to start if floors are already below.
- Builds a private `registry-shadow` under `OUT_DIR` (copies `lab/lab.py` and the card JSON read-only; creates the candidate host launch JSON) and a private `run-cwd` with symlinks `target/release/nemochonk` and `models/nemochonk-nano-siphon-5090-8d90b7b0`, so the canonical launch command/pin matches the registry candidate while the external checkout stays untouched.
- Starts `nemochonk serve --ctx 131072 --model-dir models/nemochonk-nano-siphon-5090-8d90b7b0 --ram-gb 7.5 --mtp --host 127.0.0.1 --port 8080 --profile-path omarchy-hot_profile.bin` with `SERVE_LOG` and a background 0.5 s watchdog that samples `/proc/meminfo` `MemAvailable` + `nvidia-smi` memory; on breach it records the reason and sends SIGTERM (then SIGKILL after 2 s) only to the PID it launched.
- Waits for `GET /v1/models` (`READY_TIMEOUT_S=300`), then runs `python3 lab/lab.py try <weights> --model nemochonk-nano-siphon-5090 --engine nemochonk-nano-siphon-5090-128k --card rtx-5070-12gb --on endpoint --endpoint http://127.0.0.1:8080 --gpu "RTX 5070"` with full output teed to `gates.log` (`GATES_TIMEOUT_S=5400`).
- On any exit (normal, gate failure, Ctrl-C/SIGTERM, watchdog kill), the `EXIT` trap stops the watchdog, sends SIGTERM to `nemochonk serve` for its built-in graceful drain (waits `DRAIN_TIMEOUT_S=25`), then SIGKILLs if needed, and writes `summary.txt`: baseline/peak VRAM used, minimum free VRAM/headroom, MemAvailable drop, `host_ram_gb_candidate`, floor verdict, and watchdog status. It preserves `gates.log`, `serve.log`, `memory.csv`, `run-info.txt`, `launch.json`, `recipe.json` (only if gates passed), `gates-evidence.json` + original run filename.
- Artifacts default to `scripts/omarchy-runs/<UTC timestamp>/`.

After the builder releases the GPU: build release (`cargo build --release`), verify `target/release/nemochonk`, ensure no other server and sufficient free VRAM/RAM, run `scripts/run-omarchy-gates.sh`. The script passed six gates twice consecutively with `NEEDS_HOST_RAM_GB=10.0`; copy the exact recipe/launch/run evidence from the two final run dirs into the registry PR and run `make && make check`.


---

## FINAL QUALIFICATION EVIDENCE — 2/2 Omarchy 6-gate SAFE passes (Round 5 pipeline)

These are the authoritative final numbers for the post-Round-5 binary (Astra 5A/5B/5C kernels + batched MoE/DSA engine wiring, `chunk=512`, RAM-first `resubmits=0` waves, flat-EMA winner A; 104/104 workspace tests, 36/36 `bench_kernels`; memcheck/racecheck clean).

### Final launch defaults

- `RAM_GB=7.5`, `NEEDS_HOST_RAM_GB=10.0`, `CTX=131072`, `SERVE_FLAGS="--mtp"` (no `--prefetch-ahead`, no deprecated flags).
- Canonical command: `target/release/nemochonk serve --ctx 131072 --model-dir models/nemochonk-nano-siphon-5090-8d90b7b0 --ram-gb 7.5 --mtp --host 127.0.0.1 --port 8080 --profile-path omarchy-hot_profile.bin`.
- Exact generated launch JSON: `scripts/omarchy-runs/20261218T232609Z/launch.json` (identical in Pass 2). `needs`: `host_ram_gb: 10.0`, `disk_gb: 59.82`, `fast_storage: "nvme"`. **`launch_sha256` (both passes): `6f025aef074f52faa5741e89de3a0deff105d564f401b9aee46e53842098bec4`**.

### Pass 1 — `scripts/omarchy-runs/20261218T232609Z`

- Gates: `{'load': True, 'chat': True, 'reasoning': True, 'tools': True, 'context': True, 'speed': True}` — **6/6 PASS**.
- Context gate: `prompt_tokens=87244`, `seconds=262.1`, content **`"58213"`**.
- Speed gate: `865 tokens / 30.1s` = **28.8 tok/s**; `tokens_total=7297`, `seconds_total=198.8` (whole-answer 36.7 tok/s); counted=`tokenizer`.
- Prefill: `87244 / 262.1s` = **333 tok/s**.
- Headroom: VRAM peak 10358 MiB, **min_free 1469 MiB** (`free_headroom_above_floor=445`); MemAvailable before 18012 MiB, **min 9588 MiB**, drop 8424 MiB = **8.23 GiB** (`host_ram_gb_candidate=8.23`); samples 910; `watchdog_killed=no`; **`floor_verdict=SAFE`**.
- Chat/reasoning/tools: `"red, yellow, blue"` (stop); thinking 71 chars, content `"391"`; tool `get_weather({"city":"Paris"})` then `Paris is currently **17°C** with **overcast** skies. The code is **c739f322**.`, stop, `calls_again=0`.
- Recipe (519 bytes, exact):
```json
{"model":"nemochonk-nano-siphon-5090","weights":"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf","engine":"nemochonk-nano-siphon-5090-128k@6bdea994d851","set":{},"card":"rtx-5070-12gb","proof":[{"at":"2026-12-18","on":"owner","gpu":"RTX 5070","launch_sha256":"6f025aef074f52faa5741e89de3a0deff105d564f401b9aee46e53842098bec4","gates":"load chat reasoning tools context speed","tps":28.8,"prefill":333,"served":"nemochonk-nano-95b-a7b-siphon-5090","log":"sha256:40d3fa8e80203ac3"}]}
```
- Run evidence file: `rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261218T233411.json` (also `gates-evidence.json`, `gates.log`, `serve.log`, `memory.csv`, `summary.txt`).

### Pass 2 — `scripts/omarchy-runs/20261218T233414Z`

- Gates: all six `True` — **6/6 PASS**, identical launch SHA-256 `6f025aef074f52faa5741e89de3a0deff105d564f401b9aee46e53842098bec4`.
- Context gate: `prompt_tokens=87244`, `seconds=258.7`, content **`"58213"`**.
- Speed gate: `718 tokens / 30.0s` = **23.9 tok/s**; `tokens_total=6844`, `seconds_total=184.9` (whole-answer 37.0 tok/s); counted=`tokenizer`.
- Prefill: `87244 / 258.7s` = **337 tok/s**.
- Headroom: VRAM peak 10358 MiB, **min_free 1469 MiB** (`free_headroom_above_floor=445`); MemAvailable before 17579 MiB, **min 9463 MiB**, drop 8116 MiB = **7.93 GiB** (`host_ram_gb_candidate=7.93`); samples 869; `watchdog_killed=no`; **`floor_verdict=SAFE`**.
- Chat/reasoning/tools: same passing behavior; reasoning `"391"` (94 thinking chars); tool code `5b58b376` echoed in reply, stop, `calls_again=0`.
- Recipe (519 bytes, exact):
```json
{"model":"nemochonk-nano-siphon-5090","weights":"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf","engine":"nemochonk-nano-siphon-5090-128k@6bdea994d851","set":{},"card":"rtx-5070-12gb","proof":[{"at":"2026-12-18","on":"owner","gpu":"RTX 5070","launch_sha256":"6f025aef074f52faa5741e89de3a0deff105d564f401b9aee46e53842098bec4","gates":"load chat reasoning tools context speed","tps":23.9,"prefill":337,"served":"nemochonk-nano-95b-a7b-siphon-5090","log":"sha256:cea7714ebcf16b64"}]}
```
- Run evidence file: `rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261218T234154.json`.

### Hill-climb numbers (separate from lab.py gate numbers)

- 4K prefill (`p4096`, 4090 tok, `--ctx 131072 --ram-gb 10 --mtp --temp 0 --max-tokens 16 --profile`): **560.40 tok/s** (7.298 s), NVMe 30.62 GB, `nvme_wait` 4.56 s, decode 39.79 tok/s.
- 32K prefill (`p32768`, 32,762 tok): **739.61 tok/s** (44.296 s), NVMe 121.62 GB (6.07 GB/s = 94.2% of 6.44 GB/s NVMe wire), `nvme_wait` 20.04 s, decode 34.21 tok/s, `resubmits=0`. Chunk256 = 558.46 tok/s, NVMe 149.49 GB.
- Greedy decode median-of-3 (default 3 prompts): `--ram-gb 10 --mtp` **48.77 tok/s** (runs 48.77/40.54/49.02; accept 56.3%); `--ram-gb auto --mtp` **60.28 tok/s** (runs 60.28/60.41/56.08; accept 56.3%).
- Stochastic story (`story600.txt`, 725 prompt tok, `--ram-gb 7.5 --mtp --temp 0.8 --seed 0 --max-tokens 128`): **26.75 / 29.26 tok/s** (two runs), accept 29.4%, `mtp_draft` 492.0 / 467.7 ms, `mtp_verify` 21.6 / 21.8 ms, `resubmits=0`.
- Cache invariance: `--ram-gb 7.0` vs `8.5` on 4K `--temp 0` output **byte-identical**; VRAM floor at `--ram-gb 7.5 --ctx 131072 --mtp` = **1.436 GiB (1,470 MiB)**.
- Why lab.py speed is 23.9-28.8 vs warm verify 48-60 tok/s: gate runs at `--ram-gb 7.5` immediately after the 87,244-token context gate with cold unique filler, measures client-side tokenizer SSE chunks over the first 30 s, and excludes unaccepted speculative drafts; whole-answer speed on those gate runs is 36.7 / 37.0 tok/s.

### Copy into `sybil-solutions/local-ai-registry`

1. Add `models.json` model `nemochonk-nano-siphon-5090` and build key `hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf` (`size_gb: 33.26`, format above; text-only vision false).
2. Add `registry/launches/nemochonk-nano-siphon-5090-128k.json` from `scripts/omarchy-runs/20261218T232609Z/launch.json` (uses `--ram-gb 7.5 --mtp`, `needs.host_ram_gb: 10.0`, `disk_gb: 59.82`, `fast_storage: "nvme"`). Replace the gated `install`/`source` commit pin `afcb641aaa5afb6dd6151812a1627d9202e60b7d` with the final repo commit hash if publishing from the final commit (keep the launch unchanged after the final registry gating run; if the commit pin changes, re-run `scripts/run-omarchy-gates.sh` so the launch SHA and proof match that commit).
3. Add `registry/recipes/nvidia/rtx-5070-12gb/nemochonk-nano-siphon-5090.nemochonk.128k.json` using the compact 519-byte recipe above (one proof entry; both pass recipes are 519 B and <=1024 B). Copy the matching run evidence JSON from the shadow `lab/runs/` (same basename and `sha256` prefix as `proof.log`) into `lab/runs/`.
4. Run `make && make check` in the registry checkout (regenerate `dist/catalog.json`, `plugin/v{2,3}/recipes.json`, etc.), confirm all unit tests and recipe checks pass; host launch appears in catalog/SDK and is excluded from plugin exports as intended.
