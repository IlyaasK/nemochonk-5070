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
  "about": "NemoChonk-Nano-95B-A7B-Siphon-5090 (text-only AbsVQ-4D/8D + INT8 dense base + MXFP4 W1 on blocks 13/14, embedded MTP) on one RTX 5070 12GB: 3-tier VRAM / pinned DDR5 / io_uring O_DIRECT NVMe expert store with a fixed VRAM slot indirection table, wave-streamed grouped prefill MoE, batched FP8 DSA indexer, split-MQA, embedded MTP, Rust Tekken/Mistral-5 server.",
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
    "--imma-prefill",
    "--host",
    "127.0.0.1",
    "--port",
    "8080",
    "--profile-path",
    "omarchy-hot_profile.bin"
  ],
  "install": "git clone https://github.com/IlyaasK/nemochonk-5070 nemochonk-repo && git -C nemochonk-repo checkout 5ae0346829fcdb5147db831ce4f998ed08c42865 && cargo build --release --manifest-path nemochonk-repo/Cargo.toml && mkdir -p target/release && ln -sf ../../nemochonk-repo/target/release/nemochonk target/release/nemochonk",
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
  "source": "https://github.com/IlyaasK/nemochonk-5070/tree/5ae0346829fcdb5147db831ce4f998ed08c42865",
  "setup": "One RTX 5070 12GB (sm_120a, PCIe 5.0 x16), 32GB system RAM, local NVMe SSD. Weights are the text-only Siphon-5090 checkpoint. After downloading weights, build the expert pack on the host: target/release/nemochonk pack models/nemochonk-nano-siphon-5090-8d90b7b0 models/nemochonk-nano-siphon-5090-8d90b7b0/experts.nchk (~26.55 GB, counted in needs.disk_gb). Safety floors: >=1 GiB free VRAM and >=4 GiB MemAvailable at all times.",
  "needs": {
    "host_ram_gb": 12.0,
    "disk_gb": 59.82,
    "fast_storage": "nvme"
  }
}
```

Notes for reviewers:
- `needs.host_ram_gb` is **12.0** (measured candidates 9.33 / 8.82 GiB on `5ae0346` with the default 1,024 MiB pageable 3-tier prefix cache enabled, leaving >=2.67 GiB headroom; matches the exact passing launch). Host `pin()` does **not** include `needs`, but `proof.launch_sha256` hashes the rendered launch including `needs`; keep the launch unchanged after the final gate run as registry rules require.
- Both final passing runs gated exact clean code commit **`5ae0346829fcdb5147db831ce4f998ed08c42865`** (binary SHA-256 `def1dc9110c779e8bbfbd40cac100d0890c4f30d5a602f50b7e3b356af22559a`), with identical `launch.json`, host pin `nemochonk-nano-siphon-5090-128k@8786f98f8126`, and `launch_sha256` **`218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465`**. Subsequent documentation-only commits do not modify any Rust/CUDA source or the compiled binary; keep `5ae0346829fcdb5147db831ce4f998ed08c42865` in `install`/`source` so the registry PR matches the proved `launch_sha256` verbatim.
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

`scripts/run-omarchy-gates.sh` was executed twice consecutively on final code commit `5ae0346829fcdb5147db831ce4f998ed08c42865` with `RAM_GB=7.5`, `NEEDS_HOST_RAM_GB=12.0`, `SERVE_FLAGS="--mtp --imma-prefill"`; the final evidence section below supersedes earlier A27a (`5f88ea0`), A23 (`4fe2722`), Round 16 (`8f5ce71`), and Round 5 passes. It:

- Preflights `nvidia-smi`, `curl`, `python3`, `awk`, `timeout`, `du`, registry checkout, model (`tekken.json`, `experts.nchk`), binary, and baseline floors (**free VRAM >= 1024 MiB, MemAvailable >= 4096 MiB**); refuses to start if floors are already below.
- Builds a private `registry-shadow` under `OUT_DIR` (copies `lab/lab.py` and the card JSON read-only; creates the candidate host launch JSON) and a private `run-cwd` with symlinks `target/release/nemochonk` and `models/nemochonk-nano-siphon-5090-8d90b7b0`, so the canonical launch command/pin matches the registry candidate while the external checkout stays untouched.
- Starts `nemochonk serve --ctx 131072 --model-dir models/nemochonk-nano-siphon-5090-8d90b7b0 --ram-gb 7.5 --mtp --imma-prefill --host 127.0.0.1 --port 8080 --profile-path omarchy-hot_profile.bin` with `SERVE_LOG` and a background 0.5 s watchdog that samples `/proc/meminfo` `MemAvailable` + `nvidia-smi` memory; on breach it records the reason and sends SIGTERM (then SIGKILL after 2 s) only to the PID it launched.
- Waits for `GET /v1/models` (`READY_TIMEOUT_S=300`), then runs `python3 lab/lab.py try <weights> --model nemochonk-nano-siphon-5090 --engine nemochonk-nano-siphon-5090-128k --card rtx-5070-12gb --on endpoint --endpoint http://127.0.0.1:8080 --gpu "RTX 5070"` with full output teed to `gates.log` (`GATES_TIMEOUT_S=5400`).
- On any exit (normal, gate failure, Ctrl-C/SIGTERM, watchdog kill), the `EXIT` trap stops the watchdog, sends SIGTERM to `nemochonk serve` for its built-in graceful drain (waits `DRAIN_TIMEOUT_S=25`), then SIGKILLs if needed, and writes `summary.txt`: baseline/peak VRAM used, minimum free VRAM/headroom, MemAvailable drop, `host_ram_gb_candidate`, floor verdict, and watchdog status. It preserves `gates.log`, `serve.log`, `memory.csv`, `run-info.txt`, `launch.json`, `recipe.json` (only if gates passed), `gates-evidence.json` + original run filename.
- Artifacts default to `scripts/omarchy-runs/<UTC timestamp>/`.

After the builder releases the GPU: build release (`cargo build --release`), verify `target/release/nemochonk`, ensure no other server and sufficient free VRAM/RAM, run `scripts/run-omarchy-gates.sh`. The script passed six gates twice consecutively with `NEEDS_HOST_RAM_GB=12.0`; copy the exact recipe/launch/run evidence from the two final run dirs into the registry PR and run `make && make check`.


---

## FINAL QUALIFICATION EVIDENCE — 2/2 Omarchy 6-gate SAFE passes (Final Astra A27b binary, `5ae0346`)

These are the authoritative final numbers for clean code commit **`5ae0346829fcdb5147db831ce4f998ed08c42865`** (binary SHA-256 `def1dc9110c779e8bbfbd40cac100d0890c4f30d5a602f50b7e3b356af22559a`), incorporating Rounds A25–A27b on top of Rounds A17–A23 and Rounds 6–16 (calibrated KL/cosine-gated fast prefill `A8/S8` Q39.24 MoE, `FP8 QMMA` DSA indexer, selective 3-stage `128×128` row IMMA + zero-VRAM fused `Q+K+V`, bit-exact 32-tok WY GDP, zero-copy same-layer short-prompt RAM retention, wide S8 `G=64` on REAP, 3-tier Checkpointed Prefix Reuse with Live VRAM / Host RAM LRU / Disk `.nckv` + MTP bridge + OpenAI `cached_tokens`, and opt-in `--kv-ram-active` host NVFP4 K/V with 4-way VRAM decode cache unlocking 1M context on one RTX 5070; **221/221 workspace tests**, **36/36 `bench_kernels`**, **`verify-prefill` KL `1.26e-5` / `3.35e-5` & exact `--no-imma-prefill` `cos=1.0000000000`**, **0 register spills across all cubins**, `memcheck`/`racecheck` clean).

### Final launch configuration

- Command invocation: `RAM_GB=7.5 NEEDS_HOST_RAM_GB=12.0 SERVE_FLAGS="--mtp --imma-prefill" bash scripts/run-omarchy-gates.sh`
- Parameters: `RAM_GB=7.5`, `NEEDS_HOST_RAM_GB=12.0`, `CTX=131072`, `SERVE_FLAGS="--mtp --imma-prefill"` (default 3-tier prefix cache: Live + 1,024 MiB pageable Host RAM LRU, disk off; no deprecated flags).
- Canonical command: `target/release/nemochonk serve --ctx 131072 --model-dir models/nemochonk-nano-siphon-5090-8d90b7b0 --ram-gb 7.5 --mtp --imma-prefill --host 127.0.0.1 --port 8080 --profile-path omarchy-hot_profile.bin`.
- Exact generated launch JSON: `scripts/omarchy-runs/20261221T161455Z/launch.json` (byte-identical in Pass 2). `needs`: `host_ram_gb: 12.0`, `disk_gb: 59.82`, `fast_storage: "nvme"`.
- Host pin (both passes): **`nemochonk-nano-siphon-5090-128k@8786f98f8126`**.
- **`launch_sha256` (both passes): `218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465`**.

### Pass 1 — `scripts/omarchy-runs/20261221T161455Z`

- Gates: `{'load': True, 'chat': True, 'reasoning': True, 'tools': True, 'context': True, 'speed': True}` — **6/6 PASS**.
- Context gate: `prompt_tokens=87244`, **`seconds=13.0`**, content **`"58213"`**.
- Prefill: `87244 / 13.0s` = **6,711 tok/s** (**+19.2%** over A23's `5,629 tok/s`, **4.90×** over Round 16's `1,370 tok/s`, **20.2×** over Round 5's `333 tok/s`, **28.0×** over M6's `240 tok/s`).
- Speed gate: `1,766 tokens / 30.0s` = **58.9 tok/s**; `tokens_total=8361`, `seconds_total=154.1` (whole-answer **54.3 tok/s**); `counted=tokenizer`.
- Headroom: VRAM peak `10,308 MiB`, **min_free `1,519 MiB`** (`free_headroom_above_floor=495`); MemAvailable before `20,216 MiB`, **min `10,663 MiB`**, drop `9,553 MiB` = **9.33 GiB** (`host_ram_gb_candidate=9.33`); `samples=341`; `watchdog_killed=no`; **`floor_verdict=SAFE`**.
- Chat/reasoning/tools: `"red, blue, yellow"` (`stop`); thinking `60` chars, content `"391"`; tool `get_weather({"city": "Paris"})` then `It’s **17°C and overcast** in Paris right now.  \nCode: **903df3c4**`, `stop`, `calls_again=0`.
- Recipe (**520 bytes**, exact):
```json
{"model":"nemochonk-nano-siphon-5090","weights":"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf","engine":"nemochonk-nano-siphon-5090-128k@8786f98f8126","set":{},"card":"rtx-5070-12gb","proof":[{"at":"2026-12-21","on":"owner","gpu":"RTX 5070","launch_sha256":"218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465","gates":"load chat reasoning tools context speed","tps":58.9,"prefill":6711,"served":"nemochonk-nano-95b-a7b-siphon-5090","log":"sha256:993429520d889434"}]}
```
- Run evidence file: `rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261221T161756.json` (also `gates-evidence.json`, `gates.log`, `serve.log`, `memory.csv`, `summary.txt`).

### Pass 2 — `scripts/omarchy-runs/20261221T161757Z`

- Gates: all six `True` — **6/6 PASS**, identical `launch_sha256` `218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465`.
- Context gate: `prompt_tokens=87244`, `seconds=15.0`, content **`"58213"`**.
- Prefill: `87244 / 15.0s` = **5,816 tok/s** (**4.11×** over Round 16's `1,416 tok/s`, **17.3×** over Round 5's `337 tok/s`).
- Speed gate: `1,251 tokens / 30.0s` = **41.7 tok/s** (note Pass 2 started with 1,530 hot slots vs 1,565 in Pass 1 and random `temp=0.8` story variance); `tokens_total=6452`, `seconds_total=116.6` (whole-answer **55.3 tok/s**); `counted=tokenizer`.
- Headroom: VRAM peak `10,246 MiB`, **min_free `1,581 MiB`** (`free_headroom_above_floor=557`); MemAvailable before `19,407 MiB`, **min `10,375 MiB`**, drop `9,032 MiB` = **8.82 GiB** (`host_ram_gb_candidate=8.82`); `samples=283`; `watchdog_killed=no`; **`floor_verdict=SAFE`**.
- Chat/reasoning/tools: `"Red, yellow, blue"` (`stop`); thinking `83` chars, content `"391"`; tool `get_weather({"city": "Paris"})` then ``Paris is currently **17°C** with **overcast** skies. Code: `03e1ecda` ``, `stop`, `calls_again=0`.
- Recipe (**520 bytes**, exact):
```json
{"model":"nemochonk-nano-siphon-5090","weights":"hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf","engine":"nemochonk-nano-siphon-5090-128k@8786f98f8126","set":{},"card":"rtx-5070-12gb","proof":[{"at":"2026-12-21","on":"owner","gpu":"RTX 5070","launch_sha256":"218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465","gates":"load chat reasoning tools context speed","tps":41.7,"prefill":5816,"served":"nemochonk-nano-95b-a7b-siphon-5090","log":"sha256:6f86acc0bde8f6bd"}]}
```
- Run evidence file: `rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261221T162026.json`.

### Additional opt-in `--kv-ram-active` 6-gate HTTP check — `scripts/omarchy-runs/20261221T162050Z`

- Command: `RAM_GB=7.5 NEEDS_HOST_RAM_GB=12.0 SERVE_FLAGS="--mtp --imma-prefill --kv-ram-active" bash scripts/run-omarchy-gates.sh` (`launch_sha256: db50ca85c37b054b7137bcc02cbbae1710140bf9ff152a43d00b601d496d9d0a`).
- Gates: **6/6 PASS**, `KV: RAM active 360.00 MiB host + 179.34 MiB VRAM indexer/stage` (`+189` hot VRAM slots: `1,754` vs `1,565`), `context`: `"58213"` (`3,777 tok/s`), `speed`: `43.2 tok/s` (`50.0 tok/s` whole-answer, `6,309 / 126.2 s`), `VRAM min_free 1,517 MiB`, `MemAvailable min 10,319 MiB` (`drop 9.99 GiB`), **`SAFE`**. Recommended as an opt-in flag for ultra-long contexts (`262K / 524K / 1M` on one RTX 5070) rather than the default 128K registry launch.

### Hill-climb progression summary (separate from `lab.py` gate numbers)

- **Unpruned 512-expert (`--mtp --imma-prefill`, calibrated fast prefill KL `1.26e-5` / `3.35e-5`, bit-exact decode)**:
  - 86K prefill (`u75_87k`, 7.5 GiB RAM): **`7,095–7,301 tok/s`** (`11.8–12.2 s`; Nsight Systems **`97.6%` GPU/copy active**; up from `5,786` in A23, `1,416` in R16 — **`5.1×` faster**, **`29.6×` over M6**).
  - 28.8K prefill (`u10_28k`, 10 GiB RAM): **`7,057–7,261 tok/s`** (`3.96–4.07 s`; up from `5,832` in A23, `2,087` in R16).
  - Stochastic decode (`u75_stoch`, 7.5 GiB RAM, `T=0.8`): **`59.1–61.2 tok/s`** (NVMe cut `17.27 → 15.98 GB` via zero-copy short-prompt RAM retention).
  - Greedy decode (`u10_greedy`, 10 GiB RAM): **`68.6–70.6 tok/s`** (NVMe cut `10.82 → 9.55 GB`).
- **3-Tier Checkpointed Prefix Reuse (87,232-token real needle, `--ram-gb 7.5 --mtp --imma-prefill`, `"58213"`, `0` extra VRAM)**:
  - Cold TTFT `14,458 ms` → Live follow-up **`169.7 ms` (`77.8×`)**, Host RAM swap **`81.1 ms` (`178.4×`)**, Live repeat **`36.4 ms` (`397.7×`)**, Disk restart **`472.2 ms` (`24.8×`)**.
- **Single-RTX-5070 Long Context (`--kv-ram-active --ram-gb 7.5 --mtp --imma-prefill`, `0.432 GiB` scratch, `resubmits=0`)**:
  - `262K` (`217,468` tok): **`4,930 tok/s`** (`44.1 s`), exact `"64183"`, min `1,518 MiB VRAM / 10,454 MiB RAM`.
  - `524K` (`328,768` tok): **`4,339 tok/s`** (`75.8 s`), **`50.16 tok/s`** decode, exact `"75316"`, min `1,518 MiB VRAM / 9,192 MiB RAM`.
  - **`1,048,576` (1M ctx)** (`542,968` tok): **`2,579 tok/s`** (`210.5 s`), **`49.30 tok/s`** decode, exact `"82647"`, min **`1,516 MiB VRAM / 7,882 MiB RAM`**.
- **REAP-384 (`experts_reap384.nchk`, 10 GiB RAM, `--mtp --imma-prefill`)**:
  - 28.8K prefill (`reap_28k`, wide S8 `G=64`): **`7,355–7,396 tok/s`** (`3.89–3.91 s`; NVMe `6.93 → 4.59 GB`, DMA `30.85 → 18.70 GB`, `nvme_wait = 0.02 ms`).
  - Fresh decode (`reap_greedy` / `reap_stoch` / `reap_graphs`): **`80.96`** / **`81.53`** / **`81.59 tok/s`** at 10 GiB RAM (NVMe cut `6.08–6.65 → 5.27–5.75 GB`).
- **Superseded Omarchy 2/2 SAFE references**:
  - Round A27a (`5f88ea0`, `20261221T121030Z` / `20261221T121332Z`): 30s decode **`69.6 / 59.4 tok/s`** (all-time Omarchy speed peak), 87K prefill `6,463 / 5,816 tok/s` (`13.5 / 15.0 s`), VRAM `min_free 1,515 / 1,516 MiB`, `host_ram_gb_candidate 9.24 / 10.96` (`needs.host_ram_gb` bumped `10.0 → 12.0` on `5ae0346`).
  - Round A23 (`4fe2722`, `20261220T171722Z` / `20261220T171923Z`): 30s decode `67.1 / 60.6 tok/s`, 87K prefill `5,629 / 5,288 tok/s` (`15.5 / 16.5 s`), VRAM `min_free 1,520 MiB`.
  - Round 16 (`8f5ce71`, `20261219T164123Z` / `20261219T164645Z`): 30s decode `42.6 / 44.1 tok/s`, 87K prefill `1,370 / 1,416 tok/s` (`63.7 / 61.6 s`), VRAM `min_free 1,540 MiB`.
  - Round 5 (`20261218T232609Z` / `20261218T233414Z`): 30s decode `28.8 / 23.9 tok/s`, 87K prefill `333 / 337 tok/s` (`262.1 / 258.7 s`), VRAM `min_free 1,469 MiB`.

### Copy into `sybil-solutions/local-ai-registry`

1. Add `models.json` model `nemochonk-nano-siphon-5090` and build key `hxyulin/NemoChonk-Nano-95B-A7B-Siphon-5090@8d90b7b0b6c396599487fa00c046d01451cd57bf` (`size_gb: 33.26`, format above; text-only `vision: false`).
2. Add `registry/launches/nemochonk-nano-siphon-5090-128k.json` verbatim from `scripts/omarchy-runs/20261221T161455Z/launch.json` (pins clean code commit `5ae0346829fcdb5147db831ce4f998ed08c42865`, `--ram-gb 7.5 --mtp --imma-prefill`, `needs.host_ram_gb: 12.0`, `disk_gb: 59.82`, `fast_storage: "nvme"`, `launch_sha256: 218f6a1f6ec9d4685f7b2910d326db28b29afc586bad95f99449937a41297465`).
3. Add `registry/recipes/nvidia/rtx-5070-12gb/nemochonk-nano-siphon-5090.nemochonk.128k.json` using the compact 520-byte recipe from Pass 1 (`20261221T161455Z/recipe.json`, or Pass 2 `20261221T161757Z/recipe.json`; both <= 1,024 B). Copy the matching run evidence JSON from the same run directory (`rtx-5070-12gb.nemochonk-nano-siphon-5090.nemochonk-nano-siphon-5090-128k.128k.20261221T161756.json` for Pass 1) unmodified into `lab/runs/` so `proof.log` matches its SHA-256 prefix.
4. Run `make && make check` in the registry checkout (regenerate `dist/catalog.json`, `plugin/v{2,3}/recipes.json`, etc.), confirm all unit tests and recipe checks pass; host launch appears in catalog/SDK and is excluded from plugin exports as intended.
