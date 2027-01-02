"""Warm pool & RAII DockerExecSession lifecycle with orphan-proof exec and recovery."""
from __future__ import annotations

import atexit
import os
import signal
import subprocess
import sys
import threading
import uuid
from pathlib import Path
from typing import Any, Self

from ..common import (
    DOCKER_REUSE_DEFAULT,
    DOCKER_TTL_DEFAULT,
    SignalInterrupted,
    get_work_tmp_root,
    named_lock,
    run_cmd,
)
from .images_and_inspect import (
    docker_daemon_ready,
    ensure_docker_image,
    inspect_single_container,
    reap_stale_containers,
    remove_container_force,
)
from .specs_and_mounts import (
    MANAGED_IMAGES,
    MANAGED_LABEL_KEY,
    VALID_REUSE_MODES,
    _warm_lock_name,
    compute_context_sha,
    current_uid_gid,
    dedup_mount_roots,
    docker_namespace,
    find_workspace_root,
    format_bind_mount,
    paths_covered_by_roots,
    resolve_env_exec_container,
    warm_container_name,
)


def _facade(name: str, default: Any) -> Any:
    mod = sys.modules.get("gpu_diag_lib.docker_tool")
    return getattr(mod, name, default) if mod is not None else default


def _facade_remove_container_force(cid_or_name: str) -> bool:
    return bool(_facade("remove_container_force", remove_container_force)(cid_or_name))


def _facade_subprocess_run(*args: Any, **kwargs: Any) -> Any:
    return _facade("subprocess", subprocess).run(*args, **kwargs)


def _start_detached_warm_container(
    *,
    target: str,
    image: str,
    context_sha: str,
    role: str,
    rw_roots: list[Path],
    ro_roots: list[Path],
    ttl_secs: int,
    name: str | None = None,
) -> tuple[str, list[Path]]:
    uid_gid = current_uid_gid()
    all_roots = dedup_mount_roots([*rw_roots, *ro_roots])
    effective_rw = dedup_mount_roots(rw_roots)
    effective_ro = [
        r for r in dedup_mount_roots(ro_roots)
        if not any(r == rw or r.is_relative_to(rw) for rw in effective_rw)
    ]
    mounts_label = "\n".join(str(p) for p in all_roots)
    rw_mounts_label = "\n".join(str(p) for p in effective_rw)

    ns = docker_namespace()
    cmd = [
        "docker", "run",
        "-d", "--rm", "--init",
        "-u", uid_gid,
        "--label", f"{MANAGED_LABEL_KEY}=1",
        "--label", f"gpu_triage.role={role}",
        "--label", f"gpu_triage.target={target}",
        "--label", f"gpu_triage.image={image}",
        "--label", f"gpu_triage.context_sha256={context_sha}",
        "--label", f"gpu_triage.uid_gid={uid_gid}",
        "--label", f"gpu_triage.mounts={mounts_label}",
        "--label", f"gpu_triage.rw_mounts={rw_mounts_label}",
    ]
    if ns:
        cmd.extend(["--label", f"gpu_triage.namespace={ns}"])
    if name:
        cmd.extend(["--name", name])
    for m in effective_rw:
        cmd.extend(["--mount", format_bind_mount(m, readonly=False)])
    for m in effective_ro:
        cmd.extend(["--mount", format_bind_mount(m, readonly=True)])
    # Keep PID 1 alive for at least `ttl_secs`, and never exit mid-command while any
    # `docker exec` tagged with `GPU_TRIAGE_EXEC_ID=` is still running inside the container.
    keepalive_sh = (
        'ttl="$1"; '
        'end=$(( $(date +%s) + ttl )); '
        'while :; do '
        'sleep 5; '
        'now=$(date +%s); '
        'if [ "$now" -ge "$end" ]; then '
        'busy=0; '
        'for f in /proc/[0-9]*/environ; do '
        'p=${f#/proc/}; p=${p%/environ}; '
        '[ "$p" = "$$" ] || [ "$p" = "1" ] && continue; '
        'if tr "\\0" "\\n" < "$f" 2>/dev/null | grep -q "^GPU_TRIAGE_EXEC_ID="; then busy=1; break; fi; '
        'done; '
        '[ "$busy" = "0" ] && exit 0; '
        'fi; '
        'done'
    )
    cmd.extend(["--entrypoint", "/bin/sh", image, "-c", keepalive_sh, "gpu_triage_warm", str(max(30, int(ttl_secs)))])

    res = run_cmd(cmd, timeout=30)
    if res.returncode != 0 or not res.stdout.strip():
        raise RuntimeError(f"Failed to start warm Docker container for `{image}`: {(res.stderr or res.stdout).strip()[:300]}")
    return res.stdout.strip().splitlines()[0].strip(), all_roots


class DockerExecSession:
    """Context manager providing zero-churn `docker exec -i` over a warm pool or RAII session container."""

    def __init__(
        self,
        *,
        target: str,
        image: str,
        reuse_mode: str,
        container_id: str | None,
        container_reused: bool,
        role: str,
        mounted_roots: list[Path],
        rw_roots: list[Path],
        ro_roots: list[Path],
        lock_cm: Any = None,
        owns_container: bool = False,
        is_managed_image: bool | None = None,
    ) -> None:
        self.target = target
        self.image = image
        self.reuse_mode = reuse_mode
        self.container_id = container_id
        self.container_reused = container_reused
        self.role = role
        self.mounted_roots = mounted_roots
        self.rw_roots = rw_roots
        self.ro_roots = ro_roots
        self._lock_cm = lock_cm
        self._owns_container = owns_container
        self.is_managed_image = (
            bool(is_managed_image)
            if is_managed_image is not None
            else (target in MANAGED_IMAGES and image == MANAGED_IMAGES[target].default_tag)
        )
        self._closed = False
        self._recover_lock = threading.Lock()
        self._prev_int: Any = None
        self._prev_term: Any = None
        self._prev_hup: Any = None
        if self._owns_container and self.container_id:
            atexit.register(self.close)

    def __enter__(self) -> Self:
        if self._owns_container and self.container_id:
            try:
                self._prev_int = signal.getsignal(signal.SIGINT)
                self._prev_term = signal.getsignal(signal.SIGTERM)
                if hasattr(signal, "SIGHUP"):
                    self._prev_hup = signal.getsignal(signal.SIGHUP)

                def _sig(signum: int, frame: Any) -> None:
                    # Only raise inside signal context — __exit__ / run_cmd except BaseException handle cleanup safely without _ACTIVE_LOCK deadlocks.
                    raise SignalInterrupted(signum)

                signal.signal(signal.SIGINT, _sig)
                signal.signal(signal.SIGTERM, _sig)
                if hasattr(signal, "SIGHUP"):
                    signal.signal(signal.SIGHUP, _sig)
            except ValueError:
                # Not in main thread
                self._prev_int = None
                self._prev_term = None
                self._prev_hup = None
        return self

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        try:
            atexit.unregister(self.close)
        except Exception:
            pass
        try:
            if self._owns_container and self.container_id:
                _facade_remove_container_force(self.container_id)
                self.container_id = None
        finally:
            if self._lock_cm is not None:
                try:
                    self._lock_cm.__exit__(None, None, None)
                except Exception:
                    pass
                self._lock_cm = None
            if self._prev_int is not None:
                try:
                    signal.signal(signal.SIGINT, self._prev_int)
                except Exception:
                    pass
                self._prev_int = None
            if self._prev_term is not None:
                try:
                    signal.signal(signal.SIGTERM, self._prev_term)
                except Exception:
                    pass
                self._prev_term = None
            if self._prev_hup is not None and hasattr(signal, "SIGHUP"):
                try:
                    signal.signal(signal.SIGHUP, self._prev_hup)
                except Exception:
                    pass
                self._prev_hup = None

    def __exit__(self, exc_type: type[BaseException] | None, exc: BaseException | None, tb: object) -> None:
        self.close()

    def exec_argv(
        self,
        program: str,
        args: list[str],
        *,
        env: dict[str, str] | None = None,
        workdir: Path | None = None,
        container_name: str | None = None,
    ) -> list[str]:
        """Build `docker exec -i` argv (or `docker run --rm --init` in `none` mode)."""
        uid_gid = current_uid_gid()
        if self.container_id:
            cmd = ["docker", "exec", "-i", "-u", uid_gid]
            if workdir is not None:
                cmd.extend(["-w", str(workdir)])
            for k, v in (env or {}).items():
                cmd.extend(["-e", f"{k}={v}"])
            cmd.extend([self.container_id, program, *args])
            return cmd

        effective_rw = dedup_mount_roots(self.rw_roots)
        effective_ro = [
            r for r in dedup_mount_roots(self.ro_roots)
            if not any(r == rw or r.is_relative_to(rw) for rw in effective_rw)
        ]
        cmd = ["docker", "run", "--rm", "--init", "-i", "-u", uid_gid]
        if container_name:
            cmd.extend(["--name", container_name])
        for m in effective_rw:
            cmd.extend(["--mount", format_bind_mount(m, readonly=False)])
        for m in effective_ro:
            cmd.extend(["--mount", format_bind_mount(m, readonly=True)])
        if workdir is not None:
            cmd.extend(["-w", str(workdir)])
        for k, v in (env or {}).items():
            cmd.extend(["-e", f"{k}={v}"])
        cmd.extend(["--entrypoint", program, self.image, *args])
        return cmd

    def _kill_exec_id(self, exec_id: str) -> None:
        """Best-effort fast in-container kill for any process tagged with `GPU_TRIAGE_EXEC_ID=<exec_id>`."""
        if not self.container_id or not exec_id:
            return
        # Pure POSIX sh + /proc environ match (zero ps/pkill dependency, never touches PID 1 or self).
        kill_sh = (
            'id="GPU_TRIAGE_EXEC_ID=$1"; pids=""; '
            'for f in /proc/[0-9]*/environ; do '
            'p=${f#/proc/}; p=${p%/environ}; '
            '[ "$p" = "$$" ] && continue; [ "$p" = "1" ] && continue; '
            'if tr "\\0" "\\n" < "$f" 2>/dev/null | grep -Fxq "$id"; then pids="$pids $p"; fi; '
            'done; '
            'if [ -n "$pids" ]; then '
            'kill -TERM $pids 2>/dev/null || true; '
            'sleep 0.3; '
            'kill -KILL $pids 2>/dev/null || true; '
            'fi'
        )
        try:
            _facade_subprocess_run(
                ["docker", "exec", "-u", current_uid_gid(), self.container_id, "sh", "-c", kill_sh, "gpu_triage_reap", exec_id],
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                timeout=6,
                start_new_session=True,
                check=False,
            )
        except Exception:
            pass

    def run(
        self,
        program: str,
        args: list[str],
        *,
        timeout: int = 300,
        env: dict[str, str] | None = None,
        workdir: Path | None = None,
        cancel_event: threading.Event | None = None,
    ) -> subprocess.CompletedProcess[str]:
        """Run a command inside this session with in-container timeout guard and orphan-proof cancellation."""
        if cancel_event is not None and cancel_event.is_set():
            return subprocess.CompletedProcess([program, *args], -15, "", "CANCELLED")
        eff_env = dict(env or {})
        if self.container_id:
            for attempt in range(2):
                if cancel_event is not None and cancel_event.is_set():
                    return subprocess.CompletedProcess([program, *args], -15, "", "CANCELLED")
                used_cid = self.container_id
                if not used_cid:
                    break
                exec_id = f"gt_{os.getpid()}_{uuid.uuid4().hex[:10]}"
                eff_env["GPU_TRIAGE_EXEC_ID"] = exec_id
                # Bound in-container lifetime even if the host receives SIGKILL (cannot run on_terminate).
                container_timeout = max(1, int(timeout) + 2)
                wrap_sh = (
                    't="$1"; shift; '
                    'if command -v timeout >/dev/null 2>&1; then exec timeout -k 3 "$t" "$@"; '
                    'else exec "$@"; fi'
                )
                cmd = self.exec_argv(
                    "sh",
                    ["-c", wrap_sh, "gpu_triage_exec", str(container_timeout), program, *args],
                    env=eff_env,
                    workdir=workdir,
                )
                res = _facade("run_cmd", run_cmd)(
                    cmd,
                    timeout=timeout,
                    on_terminate=lambda _eid=exec_id: self._kill_exec_id(_eid),
                    cancel_event=cancel_event,
                )
                if cancel_event is not None and cancel_event.is_set():
                    return res
                err_txt = (res.stderr or "").lower()
                container_dead = (
                    ("is not running" in err_txt)
                    or ("no such container" in err_txt)
                    or ("marked for removal" in err_txt)
                    or ("cannot exec in a stopped" in err_txt)
                    or ("removal of container" in err_txt)
                    or (res.returncode == 137 and not (res.stdout or "").strip() and not (res.stderr or "").strip())
                )
                if attempt == 0 and container_dead and self.role in ("pool", "session"):
                    # Recover safely if a warm container died mid-session (e.g. TTL exit/external stop/OOM).
                    # For shared `pool` containers, never force-remove `cname` without LOCK_EX; adopt a healthy
                    # replacement if another worker restarted it, or fall back to a private RAII `session` container.
                    with self._recover_lock:
                        if self.container_id and self.container_id != used_cid:
                            continue
                        ctx_sha = compute_context_sha(self.target) if self.target in MANAGED_IMAGES else "custom"
                        recovered = False
                        if self.role == "pool":
                            if self._lock_cm is not None:
                                try:
                                    self._lock_cm.__exit__(None, None, None)
                                except Exception:
                                    pass
                                self._lock_cm = None
                            cname = warm_container_name(self.target)
                            lock_name = _warm_lock_name(self.target)
                            try:
                                with _facade("named_lock", named_lock)(lock_name, shared=False, nonblocking=True):
                                    cinfo = _facade("inspect_single_container", inspect_single_container)(cname)
                                    cmounts = [Path(m) for m in ((cinfo or {}).get("mounts") or [])]
                                    crw = [Path(m) for m in ((cinfo or {}).get("rw_mounts") if (cinfo or {}).get("rw_mounts") is not None else cmounts)]
                                    can_adopt = bool(
                                        cinfo
                                        and cinfo.get("running")
                                        and cinfo.get("full_id") != used_cid
                                        and cinfo.get("image") == self.image
                                        and paths_covered_by_roots(self.rw_roots, crw)
                                        and paths_covered_by_roots(self.ro_roots, cmounts)
                                    )
                                    if not can_adopt:
                                        if used_cid:
                                            _facade_remove_container_force(used_cid)
                                        _facade_remove_container_force(cname)
                                        new_cid, new_roots = _facade("_start_detached_warm_container", _start_detached_warm_container)(
                                            target=self.target,
                                            image=self.image,
                                            context_sha=ctx_sha,
                                            role="pool",
                                            rw_roots=self.rw_roots,
                                            ro_roots=self.ro_roots,
                                            ttl_secs=DOCKER_TTL_DEFAULT,
                                            name=cname,
                                        )
                                        self.container_id = new_cid
                                        self.mounted_roots = new_roots
                                        self.container_reused = False
                                    else:
                                        assert cinfo is not None
                                        self.container_id = str(cinfo["full_id"])
                                        self.mounted_roots = cmounts
                                        self.container_reused = True
                                sh_lock = _facade("named_lock", named_lock)(lock_name, shared=True)
                                sh_lock.__enter__()
                                self._lock_cm = sh_lock
                                recovered = True
                            except (BlockingIOError, RuntimeError):
                                recovered = False
                        if not recovered:
                            try:
                                if self.role == "session" and used_cid:
                                    _facade_remove_container_force(used_cid)
                                new_cid, new_roots = _facade("_start_detached_warm_container", _start_detached_warm_container)(
                                    target=self.target,
                                    image=self.image,
                                    context_sha=ctx_sha,
                                    role="session",
                                    rw_roots=self.rw_roots,
                                    ro_roots=self.ro_roots,
                                    ttl_secs=DOCKER_TTL_DEFAULT,
                                    name=None,
                                )
                                was_owned = self._owns_container
                                self.role = "session"
                                self.reuse_mode = "session"
                                self._owns_container = True
                                self.container_id = new_cid
                                self.mounted_roots = new_roots
                                self.container_reused = False
                                if not was_owned:
                                    atexit.register(self.close)
                                recovered = True
                            except Exception:
                                recovered = False
                        if recovered:
                            continue
                return res
            return res

        cname = f"gpu-triage-oneshot-{os.getpid()}-{uuid.uuid4().hex[:8]}"
        cmd = self.exec_argv(program, args, env=eff_env, workdir=workdir, container_name=cname)

        def _rm_oneshot() -> None:
            try:
                _facade_subprocess_run(
                    ["docker", "rm", "-f", cname],
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=8,
                    start_new_session=True,
                    check=False,
                )
            except Exception:
                pass

        return _facade("run_cmd", run_cmd)(cmd, timeout=timeout, on_terminate=_rm_oneshot, cancel_event=cancel_event)

    def meta(self) -> dict[str, Any]:
        return {
            "target": self.target,
            "image": self.image,
            "reuse_mode": self.reuse_mode,
            "role": self.role,
            "container_id": self.container_id[:12] if self.container_id else None,
            "container_reused": self.container_reused,
            "is_managed_image": self.is_managed_image,
            "mounted_roots": [str(p) for p in self.mounted_roots],
        }


def acquire_docker_session(
    target: str,
    *,
    image: str | None = None,
    required_paths: list[Path],
    rw_paths: list[Path] | None = None,
    ro_paths: list[Path] | None = None,
    reuse_mode: str | None = None,
    ttl_secs: int | None = None,
    auto_build: bool | None = None,
    docker_dir: Path | None = None,
) -> DockerExecSession:
    """Ensure image, reap dead containers, and acquire a reusable pool/session DockerExecSession."""
    ok, err = _facade("docker_daemon_ready", docker_daemon_ready)()
    if not ok:
        raise RuntimeError(f"Docker is required for `{target}`: {err}")

    ens = _facade("ensure_docker_image", ensure_docker_image)(target, image=image, auto_build=auto_build, docker_dir=docker_dir)
    eff_image = str(ens["image"])
    eff_sha = str(ens.get("context_sha256") or "custom")
    eff_mode = (reuse_mode or DOCKER_REUSE_DEFAULT).strip().lower()
    if eff_mode not in VALID_REUSE_MODES:
        raise RuntimeError(f"Invalid docker reuse mode `{eff_mode}` (expected {', '.join(VALID_REUSE_MODES)}).")
    eff_ttl = int(ttl_secs if ttl_secs is not None else DOCKER_TTL_DEFAULT)

    tmp_root = get_work_tmp_root()
    rw_list = dedup_mount_roots([tmp_root, *(rw_paths or [])])
    ro_candidates: list[Path] = list(ro_paths or [])
    for rp in required_paths:
        ws = find_workspace_root(rp)
        if ws is not None:
            ro_candidates.append(ws)
        ro_candidates.append(rp)
    ro_list = dedup_mount_roots(ro_candidates)
    all_req = [p.resolve() if p.exists() else p for p in required_paths]

    # Opportunistic reap of exited/dead managed containers for this target
    _facade("reap_stale_containers", reap_stale_containers)(include_running=False, target=target, docker_dir=docker_dir)

    _inspect_one = _facade("inspect_single_container", inspect_single_container)
    _start_warm = _facade("_start_detached_warm_container", _start_detached_warm_container)

    # 1. Explicit external warm container override (env var)
    env_cid = resolve_env_exec_container(eff_image)
    if env_cid:
        cinfo = _inspect_one(env_cid)
        if cinfo and cinfo["running"]:
            cmounts = [Path(m) for m in (cinfo.get("mounts") or [])]
            crw = [Path(m) for m in (cinfo.get("rw_mounts") if cinfo.get("rw_mounts") is not None else cmounts)]
            if (not all_req or (bool(cmounts) and paths_covered_by_roots(all_req, cmounts))) and (
                not rw_list or (bool(crw) and paths_covered_by_roots(rw_list, crw))
            ):
                return DockerExecSession(
                    target=target,
                    image=eff_image,
                    reuse_mode="external",
                    container_id=cinfo["full_id"] or env_cid,
                    container_reused=True,
                    role="external",
                    mounted_roots=cmounts,
                    rw_roots=rw_list,
                    ro_roots=ro_list,
                    owns_container=False,
                )

    # 2. Stateless fallback (`none`)
    if eff_mode == "none":
        return DockerExecSession(
            target=target,
            image=eff_image,
            reuse_mode="none",
            container_id=None,
            container_reused=False,
            role="stateless",
            mounted_roots=dedup_mount_roots([*rw_list, *ro_list]),
            rw_roots=rw_list,
            ro_roots=ro_list,
            owns_container=False,
        )

    uid_gid = current_uid_gid()

    def _matches_pool(cinfo: dict[str, Any] | None) -> bool:
        if not cinfo or not cinfo["running"]:
            return False
        if cinfo.get("image") != eff_image:
            return False
        if cinfo.get("uid_gid") and cinfo["uid_gid"] != uid_gid:
            return False
        if eff_sha != "custom" and (not cinfo.get("context_sha256") or cinfo["context_sha256"] != eff_sha):
            return False
        cmounts = [Path(m) for m in (cinfo.get("mounts") or [])]
        if not paths_covered_by_roots(all_req, cmounts):
            return False
        rw_mounts = [Path(m) for m in (cinfo.get("rw_mounts") if cinfo.get("rw_mounts") is not None else (cinfo.get("mounts") or []))]
        if rw_list and not paths_covered_by_roots(rw_list, rw_mounts):
            return False
        pure_ro = [r for r in ro_list if not paths_covered_by_roots([r], rw_list)]
        return not (pure_ro and any(paths_covered_by_roots([pr], rw_mounts) for pr in pure_ro))

    # 3. Shared warm pool (`pool`, default): at most 1 named container per (namespace, target, uid)
    if eff_mode == "pool":
        cname = warm_container_name(target)
        lock_name = _warm_lock_name(target)
        # Fast path: acquire shared lock and check if existing warm container already covers all paths.
        sh_lock = named_lock(lock_name, shared=True)
        sh_lock.__enter__()
        try:
            cinfo = _inspect_one(cname)
            if _matches_pool(cinfo):
                assert cinfo is not None
                return DockerExecSession(
                    target=target,
                    image=eff_image,
                    reuse_mode="pool",
                    container_id=cinfo["full_id"] or cname,
                    container_reused=True,
                    role="pool",
                    mounted_roots=[Path(m) for m in (cinfo.get("mounts") or [])],
                    rw_roots=rw_list,
                    ro_roots=ro_list,
                    lock_cm=sh_lock,
                    owns_container=False,
                )
        except BaseException:
            sh_lock.__exit__(None, None, None)
            raise
        sh_lock.__exit__(None, None, None)

        # Slow path: try exclusive non-blocking lock to create or refresh the named pool container.
        replaced_ok = False
        try:
            with named_lock(lock_name, shared=False, nonblocking=True):
                cinfo2 = _inspect_one(cname)
                if not _matches_pool(cinfo2):
                    if cinfo2 is not None and not _facade_remove_container_force(cname):
                        replaced_ok = False
                    else:
                        try:
                            _start_warm(
                                target=target,
                                image=eff_image,
                                context_sha=eff_sha,
                                role="pool",
                                rw_roots=rw_list,
                                ro_roots=ro_list,
                                ttl_secs=eff_ttl,
                                name=cname,
                            )
                            replaced_ok = True
                        except RuntimeError as exc:
                            if "already in use" in str(exc).lower() or "conflict" in str(exc).lower():
                                # Another process or daemon removal still holds `cname`; fall through to isolated RAII session.
                                replaced_ok = False
                            else:
                                raise
                else:
                    replaced_ok = True
        except BlockingIOError:
            replaced_ok = False

        if replaced_ok:
            sh_lock2 = named_lock(lock_name, shared=True)
            sh_lock2.__enter__()
            try:
                cinfo3 = _inspect_one(cname)
                if _matches_pool(cinfo3):
                    assert cinfo3 is not None
                    return DockerExecSession(
                        target=target,
                        image=eff_image,
                        reuse_mode="pool",
                        container_id=cinfo3["full_id"] or cname,
                        container_reused=False,
                        role="pool",
                        mounted_roots=[Path(m) for m in (cinfo3.get("mounts") or [])],
                        rw_roots=rw_list,
                        ro_roots=ro_list,
                        lock_cm=sh_lock2,
                        owns_container=False,
                    )
            except BaseException:
                sh_lock2.__exit__(None, None, None)
                raise
            sh_lock2.__exit__(None, None, None)

    # 4. Scoped RAII session container (`session` mode or busy-pool fallback; deterministically rm -f on exit)
    cid, roots = _start_warm(
        target=target,
        image=eff_image,
        context_sha=eff_sha,
        role="session",
        rw_roots=rw_list,
        ro_roots=ro_list,
        ttl_secs=eff_ttl,
        name=None,
    )
    return DockerExecSession(
        target=target,
        image=eff_image,
        reuse_mode="session",
        container_id=cid,
        container_reused=False,
        role="session",
        mounted_roots=roots,
        rw_roots=rw_list,
        ro_roots=ro_list,
        owns_container=True,
    )

