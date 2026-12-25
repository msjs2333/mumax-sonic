# MuMax-Sonic

English · [简体中文](README.zh-CN.md)

Explore micromagnetic fields through a spatial view and spatial audio. Follow existing MuMax3 outputs read-only, sample MuMax+ on its producer thread, or replay recorded fields. The interface is in Chinese.

## Install and start silently

Use 64-bit Python 3.11+ with Tk. From the repository root run

```powershell
python -m pip install -e ".[test]"
python launch.py --attach --no-audio
```

For headphone listening on Windows, install the pinned OpenAL Soft build into `local/` with SHA256 verification, then launch without `--no-audio`. You can also specify an existing DLL with `--dll PATH`. Install solvers separately.

```powershell
python scripts/install_audio.py
python launch.py --attach
```

## Try the sound without a GPU

Turn down the system volume first. The first command starts silent. Click **试听 5 秒** to switch to two equal synthetic sources with opposite signs, using the existing timbres and mapping with master gain capped at 0.04. Click **停止试听** or **静音** to stop early. The synthetic scene stays selected. Its labels are illustrative, not physical measurements. The second command shows an analytic field with audio disabled.

```powershell
python launch.py
python launch.py --field-demo opposite_pair --no-audio
```

![Analytic pair in the running Linux GUI with audio disabled](docs/gui.png)

Captured on Linux under Xvfb with audio disabled. In small windows the top actions stay visible. Use the scrollbars or Tab to reach the remaining controls.

## Attach to a running simulation

```powershell
python launch.py --attach --recipe activity
```

The picker checks local MuMax3 processes and immediate `.out` directories every five seconds. Select an output, declare the material region and click **接入 / 切换 / 重新连接**. Check the path and data state at the top. Click **开启声音** to listen and **静音** to mute. Reopen the picker with **接入正在运行的仿真** to switch or reconnect. Switching mutes playback. No code is injected and no solver script or running job is modified.

If permissions, relative paths or host boundaries prevent discovery, add a search root or supply an output directly.

```powershell
python launch.py --attach --search-root D:/simulations --recipe activity
python launch.py --attach D:/simulations/run.out --all-material --recipe activity
python launch.py --discover --search-root D:/simulations
```

Discovery reports JSON without GUI or audio. Scans are nonrecursive and warn at 256 directories or 4096 entries per directory. A PID is evidence of a process. Old frames alone cannot establish that a job is running.

- Use `--all-material` only for a fully occupied grid. Otherwise supply a Boolean NPY mask with `--mask material.npy`. Select a layer explicitly for multilayer data, e.g. `--z-index 0`.
- The default is `m[0-9]*.ovf`. Enter a different numeric series such as `relax*.ovf` under **高级 · OVF 匹配模式** or pass `--pattern`. Set `--time-kind static` or `relaxation` for snapshots. Each starts a new segment with its original time, even repeated zero. Activity and band analysis require dynamics.
- Dynamic attachment starts from the last two frames or the selected band window. Temporary manifests stay outside the source. Segments rotate after 4096 dynamic frames and may need to warm up again. Monitoring does not archive the run.
- Partial frames wait for completion. Unavailable directories are retried. Audio mutes when physical frames go stale after `--live-stale-s` (default 2 seconds). Increase this for slow producers. Reconnect after solver restarts, rewrites or time resets. Changing recipe, band or maximum interval starts a muted session.

## Scope and limits

| Input | Requirements |
| --- | --- |
| MuMax3 | Readable numbered OVF files with complete XYZ magnetization, units, physical time, material region and slice |
| WSL, containers or remote hosts | Locally readable output directory. Process discovery stays on the local host |
| MuMax+ | Producer-side `MuMaxPlusSampler` / `FrameStream` or compatible OVF. Private GPU state cannot be extracted from arbitrary Python processes |
| No OVF or sampler | Configure `AutoSave(m, ...)` or sampling before a future run. A process alone cannot supply fields |

The 2D view supports topology, adjacent-frame angular activity and windowed band power. Missing or insufficient samples can cause waiting or invalid states. Screenshots, modification times and indices cannot supply physical observations. Zero vectors do not define a material mask. This research prototype does not guarantee 100 ms latency or universal texture classification.

For an existing manifest use `python launch.py --follow path/to/live.json`. See [usage and development](docs/usage-and-development.md) and [backend integration](docs/p3bc-validation.md) for bridging, sampling and replay.

## Verification

```powershell
python -m pytest -q
python launch.py --backend-info
python launch.py --field-demo activity_rotation --no-audio
```

Numerical checks, device tests and listening evaluations are separate. See [attachment validation](docs/attachment-validation.md), [architecture](docs/concept.md), [observables](docs/observables.md), [plan](docs/implementation-plan.md), [P4 results](docs/p4-closeout.md), [listening materials](examples/p4_listening/README.md) and [contributor guidance](AGENTS.md).

## License

[GNU GPL-3.0-only](LICENSE). MuMax3, MuMax+, OpenAL Soft and other dependencies retain their own copyrights and licenses. See [third-party notices](THIRD_PARTY_NOTICES.md).
